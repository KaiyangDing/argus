"""S2 全链带回放冒烟：LLM 走 cassette、检索走内存 MCP、语料走封版快照——零 HTTP。

m0 同款纪律：缺带即因 CassetteMissingError 失败（绝不静默转真实调用），录制入库后转绿。
录制命令（详见 argus/cli.py 模块 docstring，一次性 ≤¥0.1）：
    $env:ARGUS_ENV="demo"; $env:ARGUS_LLM_MODE="record"
    uv run argus 良品铺子 --thread rec-s2-lpz
    $env:ARGUS_ENV="dev"; $env:ARGUS_LLM_MODE="replay"
"""

from decimal import Decimal
from typing import Any

import pytest
import respx
from langgraph.checkpoint.memory import InMemorySaver

from argus.core.cassette import CassetteStore
from argus.core.config import ArgusSettings
from argus.core.llm import BudgetGate, LLMClient
from argus.search import DEFAULT_CHUNKS_PATH

graph_s2 = pytest.importorskip("argus.graph_s2", reason="S2 源码未应用（argus/graph_s2.py）")
mcp_pkg = pytest.importorskip("mcp", reason="mcp 未安装：uv add mcp")
argus_mcp_server = pytest.importorskip("argus.mcp_server", reason="S2 源码未应用")
argus_mcp_client = pytest.importorskip("argus.mcp_client", reason="S2 源码未应用")

pytestmark = pytest.mark.skipif(
    not DEFAULT_CHUNKS_PATH.exists(),
    reason="封版语料未就位：按 reports/m0_corpus_manifest.md 复现命令恢复 corpus/derived",
)


def _settings(**overrides: Any) -> ArgusSettings:
    # 显式钉死 dev/replay：即使 shell 里残留录制期的 ARGUS_LLM_MODE=record 也不会真实调用
    return ArgusSettings(_env_file=None, env="dev", llm_mode="replay", **overrides)  # type: ignore[call-arg]


@respx.mock  # 不注册任何路由：一旦发出真实 HTTP 立刻报 unmocked（回放必须零网络）
async def test_s2_cassette_replays_full_chain() -> None:
    store = CassetteStore()
    gate = BudgetGate("s2-replay", Decimal(3))
    client = LLMClient(_settings(), gates=[gate], cassette_store=store)
    async with mcp_pkg.Client(argus_mcp_server.mcp) as mcp_conn:
        search_fn = argus_mcp_client.client_search_fn(mcp_conn)
        graph = graph_s2.build_graph_s2(client, search_fn, scenario_id="s2-lpz").compile(
            checkpointer=InMemorySaver()
        )
        state = await graph.ainvoke(
            {"company": "良品铺子"}, {"configurable": {"thread_id": "t-s2-replay"}}
        )
    await client.aclose()

    assert state["report"]
    assert state["evidence"]
    assert len(state["sections"]) >= 2  # supervisor 至少分解出两个方面
    numbers = [f"[{i}]" for i in range(1, len(state["evidence"]) + 1)]
    assert any(n in state["report"] for n in numbers)  # 报告带全局编号引用
    cassette = store.load("s2-lpz")
    assert gate.spent_yuan == sum(Decimal(e.cost_yuan) for e in cassette.entries)
    assert len(respx.calls) == 0  # 回放零 HTTP
