"""S1 带子重录（v3，[AI写]）：CLI 已是 S2 图，S1 链的 s1-lpz 带子由本脚本录制。

与 tests/test_graph_s1_replay.py 同构建图（build_graph + CorpusIndex + scenario_id=s1-lpz），
与 argus/cli.py 同款收尾（client.aclose() 落盘 cassette）。录制必须整链一次跑通，
失败重跑整盘覆盖（InMemorySaver 无断点残留）。

用法（一次性，≈¥0.02）：
    $env:ARGUS_ENV="demo"; $env:ARGUS_LLM_MODE="record"
    uv run python scripts/record_s1.py
    $env:ARGUS_ENV="dev";  $env:ARGUS_LLM_MODE="replay"
"""

import asyncio
import sys
from decimal import Decimal

from langgraph.checkpoint.memory import InMemorySaver

from argus.core.cassette import CassetteStore
from argus.core.config import ArgusSettings
from argus.core.llm import BudgetGate, LLMClient
from argus.graph import build_graph
from argus.search import CorpusIndex


async def run() -> int:
    settings = ArgusSettings()
    if settings.llm_mode != "record":
        print("需 ARGUS_ENV=demo、ARGUS_LLM_MODE=record（见本文件 docstring）")
        return 2
    gate = BudgetGate("s1-record", Decimal(1))
    client = LLMClient(settings, gates=[gate], cassette_store=CassetteStore())
    graph = build_graph(client, CorpusIndex.load(), scenario_id="s1-lpz").compile(
        checkpointer=InMemorySaver()
    )
    try:
        state = await graph.ainvoke(
            {"company": "良品铺子"}, {"configurable": {"thread_id": "rec-s1"}}
        )
    finally:
        await client.aclose()  # record 模式在此落盘 cassette
    print(
        f"报告 {len(state['report'])} 字 · 证据 {len(state['evidence'])} 条 · "
        f"花费 ¥{gate.spent_yuan}"
    )
    return 0


def main() -> int:
    return asyncio.run(run())


if __name__ == "__main__":
    sys.exit(main())
