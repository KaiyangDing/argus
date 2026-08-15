# Argus

多 Agent 深度研究平台：输入一家公司，产出带引用的尽调研究报告。基于 LangGraph。

重构中——计划见 [PLAN.md](PLAN.md)。

## S1 · 最小闭环

一条 LangGraph 链：`plan`（LLM 出检索词组）→ `retrieve`（封版语料关键词计分，零 LLM）→
`write`（LLM 依据编号证据写报告）。

```powershell
uv run argus 良品铺子        # 封版语料：良品铺子 / 永辉超市 / 三只松鼠
uv run pytest -q
```

- dev 默认 replay：LLM 调用全部回放 `tests/cassettes/`，零网络零费用；缺带即报错，
  首次需按 `argus/cli.py` docstring 录制一次（≤¥0.1）。
- 断点续跑：checkpointer 每节点落盘 `runtime/checkpoints.sqlite`（按 `--thread` 隔离）。
  运行中断/报错后重跑同一命令，CLI 检测到未完成节点即从检查点续跑，已完成节点不重跑。
- 真实调用（record/live）一律过 BudgetGate，`--budget` 可调本次上限。
