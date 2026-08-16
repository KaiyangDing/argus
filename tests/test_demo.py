"""S4 demo 事件层测试：合成事件单测 + s2-lpz 带回放全链集成（零 HTTP）。

argus/demo.py 未落盘时 importorskip 整文件跳过（S2 同款纪律）；argus/webapp.py 是
纯渲染壳不进测试——可测逻辑（事件翻译、进度归约）全部住在 argus/demo.py。
合成事件的形状以 replay 实测为准（updates 子图载荷为 None、debug task 输入含
aspect_id），集成测试再用真图流兜底防漂移。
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

demo = pytest.importorskip("argus.demo", reason="S4 源码未应用（argus/demo.py）")
graph_s2 = pytest.importorskip("argus.graph_s2", reason="S2 源码未应用")
mcp_pkg = pytest.importorskip("mcp", reason="mcp 未安装：uv add mcp")
argus_mcp_server = pytest.importorskip("argus.mcp_server", reason="S2 源码未应用")
argus_mcp_client = pytest.importorskip("argus.mcp_client", reason="S2 源码未应用")

Event = tuple[tuple[Any, ...], str, Any]


def _aspect(aspect_id: str, name: str) -> dict[str, str]:
    return {"aspect_id": aspect_id, "aspect": name, "focus": f"{name}要点"}


def _supervisor_event(*aspects: dict[str, str]) -> Event:
    return (), "updates", {"supervisor": {"aspects": list(aspects)}}


def _task_event(aspect_id: str, node: str) -> Event:
    payload = {"type": "task", "payload": {"name": node, "input": {"aspect_id": aspect_id}}}
    return (f"researcher:{aspect_id}-uuid",), "debug", payload


def _finding(aspect_id: str, name: str, n_evidence: int = 2) -> dict[str, Any]:
    evidence = [
        {"source_id": "src", "doc_title": "某文档", "page": 1, "text": "证据文本", "score": 3}
        for _ in range(n_evidence)
    ]
    return {
        "aspect_id": aspect_id,
        "aspect": name,
        "focus": "",
        "queries": ["词甲 词乙", "词丙 词丁"],
        "summary": f"{name}摘要",
        "evidence": evidence,
    }


def _finding_event(finding: dict[str, Any]) -> Event:
    return (), "updates", {"researcher": {"findings": [finding]}}


def _two_aspect_run() -> Any:
    run = demo.new_run("测试公司")
    assert demo.apply_event(run, *_supervisor_event(_aspect("r1", "经营"), _aspect("r2", "合规")))
    return run


def test_supervisor_creates_aspect_views_in_order() -> None:
    run = _two_aspect_run()
    assert [v["aspect_id"] for v in run["aspects"]] == ["r1", "r2"]
    assert all(v["stage"] == "idle" for v in run["aspects"])
    assert demo.run_progress(run) == 0.1  # supervisor 拆解占 10%


def test_debug_task_advances_only_named_aspect() -> None:
    run = _two_aspect_run()
    assert demo.apply_event(run, *_task_event("r1", "gen_queries"))
    assert run["aspects"][0]["stage"] == "gen_queries"
    assert run["aspects"][1]["stage"] == "idle"
    assert demo.apply_event(run, *_task_event("r1", "search"))
    assert demo.apply_event(run, *_task_event("r1", "summarize"))
    assert run["aspects"][0]["stage"] == "summarize"


def test_stage_never_regresses_on_late_events() -> None:
    run = _two_aspect_run()
    assert demo.apply_event(run, *_task_event("r1", "summarize"))
    assert not demo.apply_event(run, *_task_event("r1", "gen_queries"))  # 晚到的低阶段事件
    assert not demo.apply_event(run, *_task_event("r1", "summarize"))  # 重复事件
    assert run["aspects"][0]["stage"] == "summarize"


def test_narrowed_subgraph_update_is_noop() -> None:
    """updates 流里子图 gen_queries/search 载荷是 None（output_schema 收窄），必须静默忽略。"""
    run = _two_aspect_run()
    assert not demo.apply_event(run, ("researcher:x",), "updates", {"gen_queries": None})
    assert not demo.apply_event(run, ("researcher:x",), "updates", {"search": None})


def test_finding_marks_done_and_fills_details() -> None:
    run = _two_aspect_run()
    assert demo.apply_event(run, *_finding_event(_finding("r2", "合规", n_evidence=3)))
    view = run["aspects"][1]
    assert view["stage"] == "done"
    assert view["queries"] == ["词甲 词乙", "词丙 词丁"]
    assert view["evidence_count"] == 3
    assert view["summary"] == "合规摘要"


def test_merge_and_write_complete_run() -> None:
    run = _two_aspect_run()
    for aspect_id, name in (("r1", "经营"), ("r2", "合规")):
        demo.apply_event(run, *_finding_event(_finding(aspect_id, name)))
    evidence = _finding("r1", "经营")["evidence"]
    sections = [{"aspect": "经营", "summary": "s", "refs": [1, 2]}]
    assert demo.apply_event(
        run, (), "updates", {"merge": {"evidence": evidence, "sections": sections}}
    )
    assert demo.run_progress(run) >= 0.9
    assert demo.apply_event(run, (), "updates", {"write": {"report": "报告 [1]"}})
    assert run["report"] == "报告 [1]"
    assert demo.run_progress(run) == 1.0


def test_unknown_shapes_are_noops() -> None:
    run = _two_aspect_run()
    assert not demo.apply_event(run, (), "updates", "非字典载荷")
    assert not demo.apply_event(run, *_task_event("r9", "search"))  # 未知 aspect_id
    assert not demo.apply_event(run, (), "values", {"company": "x"})  # 未消费的流模式
    # 父图层的 researcher 派发 task（ns 为空）不推进阶段：阶段只认子图内节点 task
    payload = {"type": "task", "payload": {"name": "researcher", "input": _aspect("r1", "经营")}}
    assert not demo.apply_event(run, (), "debug", payload)


def test_progress_monotone_over_full_synthetic_sequence() -> None:
    run = demo.new_run("测试公司")
    events: list[Event] = [_supervisor_event(_aspect("r1", "经营"), _aspect("r2", "合规"))]
    for node in ("gen_queries", "search", "summarize"):
        events.extend(_task_event(aspect_id, node) for aspect_id in ("r1", "r2"))
    events.append(_finding_event(_finding("r1", "经营")))
    events.append(_finding_event(_finding("r2", "合规")))
    events.append(
        (
            (),
            "updates",
            {
                "merge": {
                    "evidence": [],
                    "sections": [{"aspect": "经营", "summary": "s", "refs": []}],
                }
            },
        )
    )
    events.append(((), "updates", {"write": {"report": "报告"}}))
    fractions = [demo.run_progress(run)]
    for event in events:
        assert demo.apply_event(run, *event)
        fractions.append(demo.run_progress(run))
    assert fractions == sorted(fractions)
    assert fractions[0] == 0.0
    assert fractions[-1] == 1.0


def _settings(**overrides: Any) -> ArgusSettings:
    # 显式钉死 dev/replay：即使 shell 里残留录制期的 ARGUS_LLM_MODE=record 也不会真实调用
    return ArgusSettings(_env_file=None, env="dev", llm_mode="replay", **overrides)  # type: ignore[call-arg]


@pytest.mark.skipif(
    not DEFAULT_CHUNKS_PATH.exists(),
    reason="封版语料未就位：按 reports/m0_corpus_manifest.md 复现命令恢复 corpus/derived",
)
@respx.mock  # 不注册任何路由：一旦发出真实 HTTP 立刻报 unmocked（回放必须零网络）
async def test_demo_view_replays_s2_lpz_stream() -> None:
    """真图 astream(["updates","debug"], subgraphs=True) 逐事件喂 apply_event：

    合成事件测的是约定，本测钉住约定与框架真实事件形状的一致性（防 langgraph 升级漂移）。
    """
    store = CassetteStore()
    gate = BudgetGate("demo-replay", Decimal(3))
    client = LLMClient(_settings(), gates=[gate], cassette_store=store)
    run = demo.new_run("良品铺子")
    fractions = [demo.run_progress(run)]
    async with mcp_pkg.Client(argus_mcp_server.mcp) as mcp_conn:
        search_fn = argus_mcp_client.client_search_fn(mcp_conn)
        graph = graph_s2.build_graph_s2(client, search_fn, scenario_id="s2-lpz").compile(
            checkpointer=InMemorySaver()
        )
        async for ns, mode, payload in graph.astream(
            {"company": "良品铺子"},
            {"configurable": {"thread_id": "t-demo-replay"}},
            stream_mode=["updates", "debug"],
            subgraphs=True,
        ):
            if demo.apply_event(run, ns, mode, payload):
                fractions.append(demo.run_progress(run))
    await client.aclose()

    assert run["report"]
    assert run["aspects"] and all(v["stage"] == "done" for v in run["aspects"])
    assert all(v["queries"] and v["summary"] for v in run["aspects"])
    assert run["evidence"] and len(run["sections"]) == len(run["aspects"])
    # merge 跨方面去重：全局证据数 ≤ 各分支证据数之和
    assert sum(v["evidence_count"] for v in run["aspects"]) >= len(run["evidence"])
    assert fractions == sorted(fractions)  # 进度单调不回退
    assert fractions[-1] == 1.0
    assert len(respx.calls) == 0  # 回放零 HTTP
