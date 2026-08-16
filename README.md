# Argus

多 Agent 深度研究平台：输入一家公司，产出**带引用**的尽调研究报告，附一套 LLM-judge 评测与回归基线。LangGraph 实现。

Python 3.14 · LangGraph · MCP（官方 SDK 2.0，stdio）· Streamlit · 通义 qwen（flash/plus 分档）· uv / ruff / pytest

## 60 秒看懂

```mermaid
flowchart LR
    S["supervisor<br/>拆解研究方面"] -->|"Send × N"| R1["researcher r1<br/>查询 → MCP 检索 → 归纳"]
    S -->|"…并行…"| RN["researcher rN"]
    R1 --> M["merge<br/>跨方面证据去重编号"]
    RN --> M
    M --> W["write<br/>逐句 [n] 引用的报告"]
```

- **supervisor 模式**：往哪些方向查的路由权集中在一个节点；researcher 只执行分到的方面，无路由权。
- **真并行**：条件边返回 `Send` 列表，N 个 researcher 子图同一超步并行执行；`findings` 经 `operator.add` reducer 汇入父图，超步屏障保证 merge 等齐全部分支才跑。
- **MCP 隔离**：图代码只持有一个 `SearchFn`；CLI/demo 把 stdio MCP 会话（`python -m argus.mcp_server`）适配成该函数注入——检索实现可整体替换而图代码不知情。
- **断点续跑（零自研）**：SQLite checkpointer 每超步落盘；并行分支部分失败时，成功分支的写入以 pending writes 入库，重跑同一命令只重执行失败分支。
- **可复现工程**：LLM 调用全录 cassette，回放校验 `request_digest`——缺带、prompt 漂移一律报错，绝不静默转真实调用；真实调用一律过 BudgetGate 预算闸。

## 快速开始

```powershell
uv sync
uv run pytest -q                          # 45 项测试，全部离线（cassette 回放 + 内存 MCP，零网络）
uv run argus 良品铺子                      # CLI：全链 replay，打印报告 + 引用脚注 + 花费
uv run streamlit run argus/webapp.py      # demo 页：流式看 supervisor 拆解与 researcher 并行推进
uv run argus-eval                         # 评测：replay 复现基线数字，末行应报"与基线一致"
```

- 封版语料（3 家公司、23 份文档、1995 chunk）的 `corpus/derived` 不入 git，按
  [reports/m0_corpus_manifest.md](reports/m0_corpus_manifest.md) 复现；一切评测数字钉在 corpus_hash 上。
- dev 默认 replay：良品铺子的带子开箱即放；永辉超市 / 三只松鼠首次需录制一次
  （流程见 `argus/cli.py` docstring，≤¥0.1/家）。
- 断点续跑演示：CLI 运行中 Ctrl+C 中断后重跑同一命令，已完成节点不重跑（`--thread` 隔离运行）。

## 评测与基线（S3）

金标先行出题（3 case × 6 must + 2 trap，要点全部溯源到语料）→ S2 图生成报告 → 双 LLM judge
（要点覆盖 / 引用忠实）→ 机器计分。防作弊四道闸：**金标先行**（禁止从报告反向抄题）、
**输入白名单**（"支持"只能来自被引证据本身）、**quote 在场校验**（judge 判"覆盖"必须逐字摘录
报告原句，程序验证在场，编造引文即降级——机器校验 judge，不盲信）、**陷阱要点**（似真伪事实
被盖章即暴露幻觉或放水）。judge 输出用行协议而非 JSON（录制实测未转义引号炸解析，踩雷后弃用）。

| 基线（2026-08-16，replay 可逐字复现） | 要点覆盖 | 引用率 | 忠实度 | 陷阱泄漏 |
|---|---|---|---|---|
| 3 case 总评 | **0/18** | 76.1% | 88.9% | **0**/6 |

**0/18 的读法**：写作端受控——报告对缺失数据主动声明"证据不足"、陷阱零泄漏、引用忠实度高；
缺口在检索端：关键词计分召回不到金标要点所在的年报数字段落（如"2024 营收约 71.6 亿元"）。
这正是评测的价值：把瓶颈定位到具体环节，而不是笼统的"效果不好"。
设计细节与逐 case 数字见 [reports/s3_eval_baseline.md](reports/s3_eval_baseline.md)。

基线由 `tests/test_eval_replay.py` 强制回归，分数漂移必红；重定基线唯一路径 =
显式重录 → 人工复核明细 → `--promote`，一次提交。

## 已知边界与下一步

- **检索是唯一大头**：BM25 + 向量混合检索（语料 embedding 已冻结、可直接复用）——backlog 首位。
- 语料封版 3 家公司：这是可复现评测的地基，不是通用联网爬虫；扩语料 = 新 corpus_hash + 新基线。
- demo 页的 replay 节奏是刻意放慢的（侧栏可关）；record/live 模式为真实时序。

## 代码地图

| 路径 | 内容 |
|---|---|
| `argus/graph_s2.py` | S2 多 Agent 图：supervisor + Send 并行 researcher 子图 + merge + write |
| `argus/graph.py` | S1 单链（plan→retrieve→write）与 S2 复用的证据编号/解析工具 |
| `argus/mcp_server.py` `mcp_client.py` | 语料检索 MCP 服务器（stdio / 内存直连两用）与 SearchFn 适配 |
| `argus/search.py` | 封版语料关键词检索：内存索引、计分封顶、确定性排序 |
| `argus/eval.py` | S3 评测：题库校验、双 judge、行协议解析、基线对比与 `--promote` |
| `argus/demo.py` `webapp.py` | S4 demo：纯函数事件层（astream updates+debug 翻译）+ Streamlit 渲染壳 |
| `argus/cli.py` | CLI：断点续跑（`--thread`）、cassette 录制流程 docstring |
| `argus/core/` | LLM 薄客户端 + cassette 录放 + BudgetGate（唯一保留的 v1 代码） |
| `eval/` | `cases.jsonl` 金标题库 + `baseline.json` 回归基线 |
| `tests/` | 45 项：纯函数单测 + 全链带回放（respx 断言零 HTTP）+ 基线回归 |
| `reports/` | 语料清单凭证、S3 评测基线报告 |

四步计划与铁律（框架优先、每步讲得清、一页纸）见 [PLAN.md](PLAN.md)。
