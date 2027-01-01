# decay-memory-scorer · 遗忘曲线记忆评分器

## 1. 项目介绍

「全部保存 + 语义搜索」的记忆层会随时间被陈旧条目污染：过期偏好、已被推翻的事实、重复写入的同一条记录都会在每次检索中抢占上下文。本项目把艾宾浩斯遗忘曲线引入 Agent 记忆评分：每条记忆的保留度随「距上次回想时间」指数衰减，被反复回想的记忆稳定性提升；最终排序由相似度、保留度、新鲜度与重要度共同决定，并提供淘汰、近重复合并、事实覆盖与 JSON 持久化。纯 Python 标准库实现，零第三方依赖。

## 2. 核心架构

- **tokenize / ngrams / similarity**：中英文混合分词（拉丁数字串 + 单汉字），一元组与二元组加权计算重叠系数，保证中文查询可用。
- **MemoryItem**：`retention(now) = exp(-(now - last_access) / (stability * (1 + 0.35 * recall_count)))`；`reinforce()` 在每次命中后提升稳定性并更新时间戳。
- **DecayMemoryScorer**：`score()` 计算 `similarity × (0.35 + 0.45×retention + 0.20×freshness) × importance`；`recall()` 支持 top_k、标签过滤与可选强化，并写回想日志。
- **生命周期治理**：`supersede()` 用新事实覆盖旧记忆并留墓碑；`prune()` 淘汰低于阈值的条目；`consolidate()` 合并相似度超阈值的近重复记忆；`save()/load()` 完成 JSON 持久化。时钟可注入，便于确定性单测。

## 3. 目录结构

```
decay-memory-scorer/
  src/decay_memory.py          # 核心实现（304 行，零第三方依赖）
  tests/test_decay_memory.py   # 14 项 unittest
  tests/make_screenshots.py    # 微软雅黑中文截图脚本
  screenshots/                 # 2 张真实运行截图
  README.md / .gitignore
```

## 4. 运行过程（真实实测）

```bash
python src/decay_memory.py
python src/decay_memory.py --save .work/memory.json
python -m unittest discover -s tests
```

实测输出节选：

```
=== decay-memory-scorer · 真实运行 ===
=== 首次检索（相似度 × 保留度 × 新鲜度 × 重要度）===
  mem-0001 score=0.8726 sim=0.582 ret=1.000 | 用户偏好苏州科技大学附近的低配电脑模拟器方案
强化后: mem-0001 recall_count=1, stability=4500.0
=== 4000 秒后：衰减与重复回想对比 ===
  mem-0003 score=0.5291 ret=0.435 | API Key 必须通过环境变量注入，禁止写入公开仓库
  mem-0004 score=0.5291 ret=0.435 | API Key 必须通过环境变量注入，禁止写入公开仓库
未强化记忆 mem-0005 保留度: 0.0013
近重复合并: [('mem-0003', 'mem-0004')]
淘汰条目: ['mem-0005']
统计: {"total": 3, "active": 3, "superseded": 0, "avg_retention": 0.6648, "decayed": 0, "recalls": 2, ...}
```

测试：`python -m unittest discover -s tests` → Ran 14 tests, OK。

## 5. 截图说明

- `01-demo-output.png`：首次检索、回想强化、4000 秒后衰减对比、重复合并与淘汰实测输出。
- `02-unittest-result.png`：14 项 unittest 详细结果。

## 6. 与参考项目的差距

参考项目与出处：
- **sachitrafa/yourmemory**（本地记忆层，按艾宾浩斯遗忘曲线衰减，检索得分 = 相似度 × 新鲜度，被反复回想的记忆得到强化，提供 REST API 与 MCP 工具）：https://github.com/sachitrafa/yourmemory
- 社区出处（r/LocalLLaMA 讨论帖）：https://www.reddit.com/r/LocalLLaMA/comments/1rj18h4/built_a_local_memory_layer_for_ai_agents_where/

差距：本项目不依赖 PostgreSQL / pgvector / Ollama / FastAPI，相似度用加权 n-gram 重叠而非向量嵌入，没有 REST/MCP 服务与 Web UI，持久化是单文件 JSON。优势是纯标准库即刻运行、衰减与强化公式透明、所有边界条件可本地单测复现。

## 许可

MIT License.
