"""S2 多 Agent 链路测试（桩 LLM + 桩检索，零网络零语料零带子）。

覆盖 S2 验收口径的三块可执行版本：
- supervisor 分解 + Send 并行：fan_out 后四个 researcher 子图同超步并发（peak 并行度）；
- 汇总去重：跨方面重复证据共用首个全局编号，sections.refs 与 evidence 位置对齐；
- 并行分支断点续跑：单个 researcher 失败 → 成功分支写入以 pending writes 入库 →
  ainvoke(None) 只重执行失败分支（实测 snapshot.next 会列出该超步全部 researcher
  任务，但已成功分支不重跑——重跑与否看调用计数，不看 next）。
"""

import asyncio
from collections.abc import Sequence
from decimal import Decimal

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from argus.core.llm import CallContext, LLMCallError, LLMResult, LLMUsage, Message
from argus.core.types import ArgusError, ModelTier
from argus.search import Evidence

graph_s2 = pytest.importorskip("argus.graph_s2", reason="S2 源码未应用（argus/graph_s2.py）")

_ASPECTS_RAW = (
    "好的，研究方面如下：\n```json\n"
    '[{"aspect": "经营业绩", "focus": "营收净利"}, {"aspect": "风险合规", "focus": "诉讼处罚"},'
    ' {"aspect": "重大事件", "focus": "舆情"}, {"aspect": "行业竞争", "focus": "市占率"}]'
    "\n```\n希望有帮助。"
)

# r2 与 r1 共享词组 "A B" → 检索结果重叠，验证跨方面全局去重
_QUERIES_RAW = {
    "r1": '["A B", "C D"]',
    "r2": '["A B", "E F"]',
    "r3": '["G H"]',
    "r4": '["I J"]',
}


class StubLLM:
    """鸭子型替身：按 node_id 分流；可注入一次性故障；记录并发峰值验证并行。"""

    def __init__(self, fail_once_node: str | None = None) -> None:
        self.calls: list[tuple[str, str]] = []  # (node_id, user_prompt)
        self.fail_once_node = fail_once_node
        self._failed = False
        self.inflight = 0
        self.peak = 0

    async def complete(
        self,
        *,
        tier: ModelTier,
        messages: Sequence[Message],
        ctx: CallContext,
        max_tokens: int = 1024,
        temperature: float | None = None,
    ) -> LLMResult:
        self.inflight += 1
        self.peak = max(self.peak, self.inflight)
        try:
            await asyncio.sleep(0.01)  # 让出事件循环：并行分支得以真正交错
            self.calls.append((ctx.node_id, messages[-1].content))
            if ctx.node_id == self.fail_once_node and not self._failed:
                self._failed = True
                raise LLMCallError(500, detail="注入的模拟故障")
            if ctx.node_id == "supervisor":
                text = _ASPECTS_RAW
            elif ctx.node_id.endswith("-queries"):
                text = _QUERIES_RAW[ctx.node_id.removesuffix("-queries")]
            elif ctx.node_id.endswith("-summary"):
                text = f"{ctx.node_id} 的方面摘要。"
            else:
                text = "最终报告 [1][2]"
            return LLMResult(
                text=text, model="stub", request_id=None, usage=LLMUsage(0, 0), cost_yuan=Decimal(0)
            )
        finally:
            self.inflight -= 1


async def _fake_search(queries: list[str], company: str, k: int) -> list[Evidence]:
    """确定性桩检索：每个词组返回一条证据，词组相同则证据相同（跨方面可重叠）。"""
    out = [
        Evidence(
            source_id=f"src-{q.split()[0]}",
            doc_title=f"《{company}文档{q.split()[0]}》",
            page=1,
            text=f"关于 {q} 的证据文本",
            score=10,
        )
        for q in queries
    ]
    return out[:k]


async def _empty_search(queries: list[str], company: str, k: int) -> list[Evidence]:
    return []


def _compile(stub: StubLLM, search_fn=_fake_search):
    return graph_s2.build_graph_s2(stub, search_fn, scenario_id="s2-test").compile(  # type: ignore[arg-type]
        checkpointer=InMemorySaver()
    )


def test_parse_aspects_tolerates_fence_prose_and_junk_items() -> None:
    raw = '前言\n```json\n[{"aspect": "经营业绩", "focus": "营收"}, "junk", {"focus": "无名"},\n{"aspect": "风险", "focus": ""}]\n```'
    aspects = graph_s2.parse_aspects(raw)
    assert [(a["aspect_id"], a["aspect"]) for a in aspects] == [("r1", "经营业绩"), ("r2", "风险")]
    assert aspects[0]["focus"] == "营收"


def test_parse_aspects_caps_at_five() -> None:
    raw = "[" + ",".join(f'{{"aspect": "方面{i}", "focus": "f"}}' for i in range(7)) + "]"
    assert [a["aspect_id"] for a in graph_s2.parse_aspects(raw)] == ["r1", "r2", "r3", "r4", "r5"]


def test_parse_aspects_rejects_insufficient() -> None:
    with pytest.raises(ArgusError):
        graph_s2.parse_aspects("我无法完成这个任务")
    with pytest.raises(ArgusError):
        graph_s2.parse_aspects('[{"aspect": "只有一个", "focus": "f"}]')


def test_merge_findings_dedupes_and_orders_by_aspect_id() -> None:
    ev_a = Evidence(source_id="s1", doc_title="《甲》", page=1, text="证据A", score=9)
    ev_b = Evidence(source_id="s2", doc_title="《乙》", page=None, text="证据B", score=8)
    findings = [  # 故意乱序：r2 在前，merge 按 aspect_id 数字序排
        graph_s2.Finding(
            aspect_id="r2",
            aspect="乙面",
            focus="",
            queries=[],
            summary="乙摘要",
            evidence=[ev_a, ev_b],
        ),
        graph_s2.Finding(
            aspect_id="r1",
            aspect="甲面",
            focus="",
            queries=[],
            summary="甲摘要",
            evidence=[ev_a, ev_a],  # 同一证据重复出现：refs 内也应去重
        ),
    ]
    evidence, sections = graph_s2.merge_findings(findings)
    assert evidence == [ev_a, ev_b]  # r1 先并入，ev_a 拿到编号 1
    assert [s["aspect"] for s in sections] == ["甲面", "乙面"]
    assert [s["refs"] for s in sections] == [[1], [1, 2]]


async def test_s2_chain_flow_runs_researchers_in_parallel() -> None:
    stub = StubLLM()
    graph = _compile(stub)
    state = await graph.ainvoke({"company": "华致"}, {"configurable": {"thread_id": "t-flow"}})

    assert [a["aspect_id"] for a in state["aspects"]] == ["r1", "r2", "r3", "r4"]
    assert len(state["findings"]) == 4
    # r1: A/C，r2: A(重复)/E，r3: G，r4: I → 全局去重后 5 条，重叠证据共用编号 1
    assert [ev["source_id"] for ev in state["evidence"]] == [
        "src-A",
        "src-C",
        "src-E",
        "src-G",
        "src-I",
    ]
    assert [s["refs"] for s in state["sections"]] == [[1, 2], [1, 3], [4], [5]]
    assert state["report"] == "最终报告 [1][2]"

    node_ids = [c[0] for c in stub.calls]
    assert node_ids.count("supervisor") == 1
    assert node_ids.count("write") == 1
    for i in range(1, 5):
        assert node_ids.count(f"r{i}-queries") == 1
        assert node_ids.count(f"r{i}-summary") == 1
    assert stub.peak >= 2, f"researcher 未并行执行：并发峰值 {stub.peak}"

    write_prompt = stub.calls[-1][1]
    assert "【经营业绩】" in write_prompt  # 方面摘要进了 write 的 prompt
    assert "[1] 《" in write_prompt  # 全局编号证据进了 write 的 prompt


async def test_s2_resume_after_researcher_failure_reruns_only_failed_branch() -> None:
    stub = StubLLM(fail_once_node="r2-queries")
    graph = _compile(stub)
    cfg = {"configurable": {"thread_id": "t-resume-r"}}
    with pytest.raises(LLMCallError):
        await graph.ainvoke({"company": "华致"}, cfg)
    snapshot = await graph.aget_state(cfg)
    assert set(snapshot.next) == {"researcher"}  # 断在并行超步

    state = await graph.ainvoke(None, cfg)  # None = 不注入新输入，携检查点续跑
    assert state["report"] == "最终报告 [1][2]"
    assert len(state["findings"]) == 4  # 成功分支不重复汇入

    node_ids = [c[0] for c in stub.calls]
    assert node_ids.count("r2-queries") == 2  # 失败分支重跑一次
    for node in ("r1-queries", "r3-queries", "r4-queries", "r1-summary"):
        assert node_ids.count(node) == 1, f"{node} 不应重跑（pending writes）"


async def test_s2_resume_after_write_failure_keeps_findings() -> None:
    stub = StubLLM(fail_once_node="write")
    graph = _compile(stub)
    cfg = {"configurable": {"thread_id": "t-resume-w"}}
    with pytest.raises(LLMCallError):
        await graph.ainvoke({"company": "华致"}, cfg)
    snapshot = await graph.aget_state(cfg)
    assert snapshot.next == ("write",)

    state = await graph.ainvoke(None, cfg)
    assert state["report"] == "最终报告 [1][2]"
    node_ids = [c[0] for c in stub.calls]
    assert node_ids.count("write") == 2
    assert node_ids.count("supervisor") == 1
    assert node_ids.count("r1-queries") == 1


async def test_s2_all_branches_empty_evidence_raises_without_summary_calls() -> None:
    stub = StubLLM()
    graph = _compile(stub, _empty_search)
    with pytest.raises(ArgusError, match="均未检索到"):
        await graph.ainvoke({"company": "华致"}, {"configurable": {"thread_id": "t-empty"}})
    node_ids = [c[0] for c in stub.calls]
    assert not [n for n in node_ids if n.endswith("-summary")]  # 零证据不烧 LLM


async def test_s2_resume_mid_subgraph_resumes_inside_failed_branch() -> None:
    # 子图中段失败（summarize）：续跑既不动兄弟分支（pending writes），也不重跑
    # 失败分支内已完成的节点（子图命名空间检查点）——两级续跑保护的可执行证明
    stub = StubLLM(fail_once_node="r2-summary")
    graph = _compile(stub)
    cfg = {"configurable": {"thread_id": "t-resume-sub"}}
    with pytest.raises(LLMCallError):
        await graph.ainvoke({"company": "华致"}, cfg)

    state = await graph.ainvoke(None, cfg)
    assert state["report"] == "最终报告 [1][2]"
    assert len(state["findings"]) == 4
    node_ids = [c[0] for c in stub.calls]
    assert node_ids.count("r2-summary") == 2  # 断点节点重跑一次
    assert node_ids.count("r2-queries") == 1  # 同分支已完成节点不重跑（子图检查点）
    assert node_ids.count("r1-summary") == 1  # 兄弟分支不重跑（pending writes）
