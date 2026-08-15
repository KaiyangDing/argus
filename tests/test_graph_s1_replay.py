"""S1 全链带回放冒烟：plan/write 走 cassette、retrieve 走封版语料，零 HTTP。

m0 同款纪律：缺带即因 CassetteMissingError 失败（绝不静默转真实调用），录制入库后转绿。
录制命令（详见 argus/cli.py 模块 docstring，一次性 ≤¥0.1）：
    $env:ARGUS_ENV="demo"; $env:ARGUS_LLM_MODE="record"
    uv run argus 良品铺子 --thread rec-s1-lpz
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
from argus.graph import build_graph
from argus.search import DEFAULT_CHUNKS_PATH, CorpusIndex

pytestmark = pytest.mark.skipif(
    not DEFAULT_CHUNKS_PATH.exists(),
    reason="封版语料未就位：按 reports/m0_corpus_manifest.md 复现命令恢复 corpus/derived",
)


def _settings(**overrides: Any) -> ArgusSettings:
    # 显式钉死 dev/replay：即使 shell 里残留录制期的 ARGUS_LLM_MODE=record 也不会真实调用
    return ArgusSettings(_env_file=None, env="dev", llm_mode="replay", **overrides)  # type: ignore[call-arg]


@respx.mock  # 不注册任何路由：一旦发出真实 HTTP 立刻报 unmocked（回放必须零网络）
async def test_s1_cassette_replays_full_chain() -> None:
    store = CassetteStore()
    gate = BudgetGate("s1-replay", Decimal(3))
    client = LLMClient(_settings(), gates=[gate], cassette_store=store)
    graph = build_graph(client, CorpusIndex.load(), scenario_id="s1-lpz").compile(
        checkpointer=InMemorySaver()
    )
    state = await graph.ainvoke(
        {"company": "良品铺子"}, {"configurable": {"thread_id": "t-replay"}}
    )
    await client.aclose()

    assert state["report"]
    assert state["evidence"]
    assert state["queries"]
    cassette = store.load("s1-lpz")
    assert gate.spent_yuan == sum(Decimal(e.cost_yuan) for e in cassette.entries)
    assert len(respx.calls) == 0  # 回放零 HTTP
