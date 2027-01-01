import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from decay_memory import (  # noqa: E402
    DecayMemoryScorer, MemoryItem, main, ngrams, run_demo, similarity, tokenize,
)


class TestDecayMemory(unittest.TestCase):
    def setUp(self):
        self.s = DecayMemoryScorer(freshness_halflife=7200.0, min_retention=0.05)
        self.s._clock = lambda: 1000.0

    def test_chinese_tokenizer(self):
        self.assertEqual(tokenize("Agent 记忆检索"), ["agent", "记", "忆", "检", "索"])
        self.assertGreater(ngrams("记忆检索")["记忆"], 0)

    def test_similarity_symmetric_and_bounds(self):
        a, b = "用户偏好苏州科技大学", "用户偏好苏州"
        self.assertAlmostEqual(similarity(a, b), similarity(b, a))
        self.assertGreater(similarity(a, b), 0.3)
        self.assertLessEqual(similarity(a, b), 1.0)
        self.assertEqual(similarity(a, "完全无关的话题"), 0.0)
        self.assertEqual(similarity("", a), 0.0)

    def test_store_and_recall(self):
        self.s.store("本地模型需要低显存方案", ("硬件",), 1.5)
        self.s.store("明天天气晴", ("天气",))
        hits = self.s.recall("本地模型 低显存", top_k=2)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].text, "本地模型需要低显存方案")
        self.assertGreater(hits[0].score, 0)

    def test_tag_filter(self):
        self.s.store("模型配额用尽时自动降级", ("配额", "路由"))
        self.s.store("模型配额用尽时自动降级", ("安全",))
        hits = self.s.recall("模型配额", tags=("安全",))
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].tags, ("安全",))
        self.assertEqual(self.s.recall("模型配额", tags=("计费",)), [])

    def test_retention_decays_over_time(self):
        m = self.s.store("长期有效的事实", stability=1000)
        r0 = m.retention(1000)
        r1 = m.retention(2000)
        self.assertEqual(r0, 1.0)
        self.assertAlmostEqual(r1, math.exp(-1), places=5)
        self.assertGreater(r0, r1)

    def test_reinforcement_increases_stability(self):
        m = self.s.store("反复被引用的规则", stability=1000)
        self.s.recall("反复被引用", reinforce=True, now=2000)
        self.assertEqual(m.recall_count, 1)
        self.assertEqual(m.stability, 1250.0)
        self.assertEqual(m.last_access, 2000)
        self.assertGreater(m.retention(3000), MemoryItem(
            "x", "x", stability=1000, created_at=1000, last_access=1000
        ).retention(3000))

    def test_recall_without_reinforce(self):
        m = self.s.store("只查不改的事实", stability=1000)
        self.s.recall("只查不改", reinforce=False, now=2000)
        self.assertEqual(m.recall_count, 0)
        self.assertEqual(m.stability, 1000.0)

    def test_importance_scales_score(self):
        self.s.store("同样的内容", importance=1.0, stability=1000)
        self.s.store("同样的内容", importance=2.0, stability=1000)
        hits = self.s.recall("同样的内容", reinforce=False)
        self.assertEqual(len(hits), 2)
        self.assertAlmostEqual(hits[0].score, hits[1].score * 2, places=4)

    def test_supersede_hides_old(self):
        old = self.s.store("旧版本号 v1", ("配置",))
        new = self.s.supersede(old.id, "新版本号 v2", importance=2.0)
        self.assertEqual(old.superseded_by, new.id)
        self.assertEqual(len(self.s.recall("版本号")), 1)
        self.assertEqual(self.s.recall("版本号")[0].id, new.id)

    def test_prune_removes_decayed_and_tombstones(self):
        self.s.store("很快过期", stability=100, importance=0.5)
        old = self.s.store("被覆盖", stability=100000)
        self.s.supersede(old.id, "覆盖后新值")
        dead = self.s.prune(now=1000 + 1000)
        self.assertIn(old.id, dead)
        self.assertEqual(len(self.s.items), 1)

    def test_consolidate_duplicates(self):
        self.s.store("API Key 走环境变量注入", ("安全",), stability=1000)
        self.s.store("API Key 走环境变量注入", ("安全",), stability=2000)
        merged = self.s.consolidate(now=1000)
        self.assertEqual(len(merged), 1)
        self.assertEqual(len(self.s.items), 1)
        self.assertEqual(self.s.stats()["total"], 1)

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            MemoryItem("bad", "x", importance=0)
        with self.assertRaises(ValueError):
            MemoryItem("bad", "x", stability=-1)
        with self.assertRaises(KeyError):
            self.s.supersede("missing", "x")

    def test_save_and_load(self):
        self.s.store("持久化测试记忆", ("测试",))
        self.s.recall("持久化", now=1000)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mem.json"
            count = self.s.save(path)
            loaded = DecayMemoryScorer.load(path)
        self.assertEqual(count, 1)
        self.assertEqual(loaded.items, self.s.items)
        self.assertEqual(loaded.recall_log, self.s.recall_log)

    def test_stats_and_demo(self):
        self.s.store("统计校验", ("标签A", "标签B"))
        st = self.s.stats()
        self.assertEqual(st["active"], 1)
        self.assertEqual(st["tags"]["标签A"], 1)
        demo = run_demo()
        self.assertGreaterEqual(demo.stats()["recalls"], 2)
        self.assertEqual(main([]), 0)


if __name__ == "__main__":
    unittest.main()
