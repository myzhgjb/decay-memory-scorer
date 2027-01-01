"""decay-memory-scorer · 基于遗忘曲线的 Agent 记忆衰减与强化检索评分器

灵感来源：sachitrafa/yourmemory（记忆按艾宾浩斯遗忘曲线衰减，检索排序 =
相似度 × 新鲜度，被反复回想的记忆得到强化）。本项目用纯标准库实现可注入时钟
的确定性记忆评分引擎：相似度 × 保留度 × 新鲜度 × 重要度，支持回想强化、
过时淘汰、近重复合并、事实覆盖与 JSON 持久化。
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

TOKEN_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]")


def tokenize(text: str) -> list[str]:
    """中英文混合分词：连续拉丁/数字串与单个汉字，保证中文可被检索。"""
    return TOKEN_RE.findall(text.lower())


def ngrams(text: str) -> Counter:
    """一元组 + 二元组权重 1.5，兼顾召回与词组精度。"""
    toks = tokenize(text)
    grams: Counter = Counter(toks)
    for a, b in zip(toks, toks[1:]):
        grams[a + b] += 1.5
    return grams


def similarity(a: str, b: str) -> float:
    """加权重叠系数（交集 / 几何平均），取值 [0, 1]。"""
    ga, gb = ngrams(a), ngrams(b)
    if not ga or not gb:
        return 0.0
    common = sum(min(ga[k], gb[k]) for k in ga.keys() & gb.keys())
    denom = math.sqrt(sum(ga.values()) * sum(gb.values()))
    return common / denom if denom else 0.0


@dataclass
class MemoryItem:
    """一条记忆及其衰减参数。"""
    id: str
    text: str
    tags: tuple[str, ...] = ()
    importance: float = 1.0
    stability: float = 3600.0       # 衰减时间常数（秒）
    created_at: float = 0.0
    last_access: float = 0.0
    recall_count: int = 0
    superseded_by: str | None = None

    def __post_init__(self) -> None:
        if not 0 < self.importance <= 3.0:
            raise ValueError("importance 必须在 (0, 3] 内")
        if self.stability <= 0:
            raise ValueError("stability 必须为正")

    def retention(self, now: float) -> float:
        """艾宾浩斯指数衰减；回想次数越多，长期稳定性越高。"""
        elapsed = max(0.0, now - self.last_access)
        half_life = self.stability * (1.0 + 0.35 * self.recall_count)
        return math.exp(-elapsed / half_life) if half_life > 0 else 0.0

    def freshness(self, now: float, halflife: float = 7200.0) -> float:
        age = max(0.0, now - self.created_at)
        return math.exp(-age / halflife)

    def reinforce(self, now: float, boost: float = 1.25) -> None:
        self.recall_count += 1
        self.stability = round(self.stability * boost, 2)
        self.last_access = now

    def to_dict(self) -> dict:
        return {
            "id": self.id, "text": self.text, "tags": list(self.tags),
            "importance": self.importance, "stability": self.stability,
            "created_at": self.created_at, "last_access": self.last_access,
            "recall_count": self.recall_count, "superseded_by": self.superseded_by,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MemoryItem":
        return cls(
            id=data["id"], text=data["text"], tags=tuple(data.get("tags", ())),
            importance=data.get("importance", 1.0), stability=data.get("stability", 3600.0),
            created_at=data.get("created_at", 0.0), last_access=data.get("last_access", 0.0),
            recall_count=data.get("recall_count", 0), superseded_by=data.get("superseded_by"),
        )


@dataclass
class RecallHit:
    id: str
    text: str
    score: float
    similarity: float
    retention: float
    freshness: float
    tags: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "id": self.id, "text": self.text, "score": round(self.score, 4),
            "similarity": round(self.similarity, 4), "retention": round(self.retention, 4),
            "freshness": round(self.freshness, 4), "tags": list(self.tags),
        }


class DecayMemoryScorer:
    """记忆写入、检索评分、强化、淘汰与合并的完整生命周期管理。"""

    def __init__(self, freshness_halflife: float = 7200.0,
                 min_retention: float = 0.05, reinforce_boost: float = 1.25) -> None:
        self.freshness_halflife = freshness_halflife
        self.min_retention = min_retention
        self.reinforce_boost = reinforce_boost
        self.items: dict[str, MemoryItem] = {}
        self._seq = 0
        self.recall_log: list[dict] = []
        self._clock = time.time

    def now(self) -> float:
        return self._clock()

    def store(self, text: str, tags: tuple[str, ...] = (),
              importance: float = 1.0, stability: float = 3600.0,
              at: float | None = None) -> MemoryItem:
        at = self.now() if at is None else at
        self._seq += 1
        item = MemoryItem(f"mem-{self._seq:04d}", text, tuple(tags),
                          importance, stability, at, at)
        self.items[item.id] = item
        return item

    def get(self, mem_id: str) -> MemoryItem | None:
        return self.items.get(mem_id)

    def forget(self, mem_id: str) -> bool:
        return self.items.pop(mem_id, None) is not None

    def supersede(self, old_id: str, text: str, tags: tuple[str, ...] = (),
                  importance: float = 1.0) -> MemoryItem:
        """用新事实覆盖旧记忆，旧记忆保留墓碑引用而不参与检索。"""
        old = self.items.get(old_id)
        if old is None:
            raise KeyError(f"记忆不存在: {old_id}")
        new = self.store(text, tags or old.tags, importance,
                         stability=old.stability * 1.1)
        old.superseded_by = new.id
        return new

    def _eligible(self, now: float, tags: set[str] | None) -> list[MemoryItem]:
        return [m for m in self.items.values()
                if m.superseded_by is None
                and m.retention(now) >= self.min_retention
                and (not tags or tags.intersection(m.tags))]

    def score(self, item: MemoryItem, query: str, now: float) -> RecallHit:
        sim = similarity(query, item.text)
        ret = item.retention(now)
        fre = item.freshness(now, self.freshness_halflife)
        total = sim * (0.35 + 0.45 * ret + 0.20 * fre) * item.importance
        return RecallHit(item.id, item.text, total, sim, ret, fre, item.tags)

    def recall(self, query: str, top_k: int = 5, tags: tuple[str, ...] = (),
               reinforce: bool = True, now: float | None = None) -> list[RecallHit]:
        now = self.now() if now is None else now
        tag_set = set(tags) if tags else None
        hits = [self.score(m, query, now) for m in self._eligible(now, tag_set)]
        hits = [h for h in hits if h.similarity > 0]
        hits.sort(key=lambda h: (-h.score, h.id))
        picked = hits[:top_k]
        for hit in picked:
            if reinforce:
                self.items[hit.id].reinforce(now, self.reinforce_boost)
        if picked:
            self.recall_log.append({
                "query": query, "now": round(now, 1),
                "ids": [h.id for h in picked], "reinforced": reinforce,
            })
        return picked

    def prune(self, now: float | None = None) -> list[str]:
        """淘汰低于保留阈值的记忆（含已被覆盖的墓碑）。"""
        now = self.now() if now is None else now
        dead = [mid for mid, m in self.items.items()
                if m.superseded_by is not None or m.retention(now) < self.min_retention]
        for mid in dead:
            del self.items[mid]
        return sorted(dead)

    def consolidate(self, threshold: float = 0.72, now: float | None = None) -> list[tuple[str, str]]:
        """合并语义高度重复的记忆，保留稳定性更高的一条并强化。"""
        now = self.now() if now is None else now
        active = self._eligible(now, None)
        merged: list[tuple[str, str]] = []
        consumed: set[str] = set()
        for i, a in enumerate(active):
            if a.id in consumed:
                continue
            for b in active[i + 1:]:
                if b.id in consumed or similarity(a.text, b.text) < threshold:
                    continue
                keeper, drop = (a, b) if (a.stability, a.recall_count) >= (b.stability, b.recall_count) else (b, a)
                keeper.tags = tuple(dict.fromkeys(keeper.tags + drop.tags))
                keeper.importance = max(keeper.importance, drop.importance)
                keeper.stability = round(keeper.stability + drop.stability * 0.3, 2)
                keeper.last_access = now
                consumed.add(drop.id)
                del self.items[drop.id]
                merged.append((keeper.id, drop.id))
        return merged

    def stats(self, now: float | None = None) -> dict:
        now = self.now() if now is None else now
        active = [m for m in self.items.values() if m.superseded_by is None]
        rets = [m.retention(now) for m in active]
        return {
            "total": len(self.items),
            "active": len(active),
            "superseded": len(self.items) - len(active),
            "avg_retention": round(sum(rets) / len(rets), 4) if rets else 0.0,
            "decayed": sum(1 for r in rets if r < self.min_retention),
            "recalls": len(self.recall_log),
            "tags": dict(Counter(t for m in active for t in m.tags)),
        }

    def save(self, path: str | Path) -> int:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "freshness_halflife": self.freshness_halflife,
            "min_retention": self.min_retention,
            "reinforce_boost": self.reinforce_boost,
            "seq": self._seq,
            "items": [m.to_dict() for m in self.items.values()],
            "recall_log": self.recall_log,
        }
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return len(self.items)

    @classmethod
    def load(cls, path: str | Path) -> "DecayMemoryScorer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        obj = cls(data["freshness_halflife"], data["min_retention"], data["reinforce_boost"])
        obj._seq = data["seq"]
        obj.items = {d["id"]: MemoryItem.from_dict(d) for d in data["items"]}
        obj.recall_log = data.get("recall_log", [])
        return obj


def run_demo() -> DecayMemoryScorer:
    scorer = DecayMemoryScorer(freshness_halflife=7200.0, min_retention=0.05)
    base = 100000.0
    scorer._clock = lambda: base
    scorer.store("用户偏好苏州科技大学附近的低配电脑模拟器方案", ("偏好", "硬件"), 1.5, 3600)
    scorer.store("项目要求纯标准库零第三方依赖，Windows 可直接运行", ("约束", "工程"), 1.8, 5400)
    scorer.store("API Key 必须通过环境变量注入，禁止写入公开仓库", ("安全", "约束"), 2.0, 4800)
    scorer.store("API Key 必须通过环境变量注入，禁止写入公开仓库", ("安全", "约束"), 2.0, 4800)
    scorer.store("上周临时调试用的测试端口 7897", ("临时",), 0.8, 600)

    q1 = "低配电脑 模拟器 偏好"
    hits = scorer.recall(q1, top_k=3, now=base)
    print("=== 首次检索（相似度 × 保留度 × 新鲜度 × 重要度）===")
    for h in hits:
        print(f"  {h.id} score={h.score:.4f} sim={h.similarity:.3f} ret={h.retention:.3f} | {h.text}")
    print(f"强化后: {hits[0].id} recall_count={scorer.get(hits[0].id).recall_count}, "
          f"stability={scorer.get(hits[0].id).stability}")

    scorer._clock = lambda: base + 4000
    print("=== 4000 秒后：衰减与重复回想对比 ===")
    for h in scorer.recall("API Key 环境变量 安全", top_k=2, now=base + 4000):
        print(f"  {h.id} score={h.score:.4f} ret={h.retention:.3f} | {h.text}")
    old = scorer.get("mem-0005")
    print(f"未强化记忆 mem-0005 保留度: {old.retention(base + 4000):.4f}" if old else "mem-0005 已淘汰")
    merged = scorer.consolidate(now=base + 4000)
    print(f"近重复合并: {merged}")
    dead = scorer.prune(now=base + 4000)
    print(f"淘汰条目: {dead}")
    print(f"统计: {json.dumps(scorer.stats(base + 4000), ensure_ascii=False)}")
    return scorer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="遗忘曲线记忆衰减与强化检索评分器")
    parser.add_argument("--save", default="", help="保存记忆库 JSON 路径")
    args = parser.parse_args(argv)
    print("=== decay-memory-scorer · 真实运行 ===")
    scorer = run_demo()
    if args.save:
        print(f"持久化: {scorer.save(args.save)} 条 -> {args.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
