"""S1 链路测试（桩 LLM，零网络零带子）：图接线、状态流转、断点续跑语义。

断点续跑测试即 S1 验收口径的可执行版本：write 首次失败 → 检查点停在 write 之前 →
ainvoke(None) 续跑只重执行 write，plan 不重跑。
"""

from collections.abc import Sequence
from decimal import Decimal

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from argus.core.llm import CallContext, LLMCallError, LLMResult, LLMUsage, Message
from argus.core.types import ArgusError, ModelTier
from argus.graph import build_graph, parse_queries
from argus.search import DEFAULT_CHUNKS_PATH, CorpusIndex

_needs_corpus = pytest.mark.skipif(
    not DEFAULT_CHUNKS_PATH.exists(),
    reason="封版语料未就位：按 reports/m0_corpus_manifest.md 复现命令恢复 corpus/derived",
)


class StubLLM:
    """鸭子型替身：只实现节点用到的 complete()；按 node_id 分流，可注入 write 一次性故障。"""

    def __init__(self, plan_text: str, report_text: str, *, write_failures: int = 0) -> None:
        self._plan_text = plan_text
        self._report_text = report_text
        self._write_failures = write_failures
        self.calls: list[tuple[str, str]] = []  # (node_id, user_prompt)

    async def complete(
        self,
        *,
        tier: ModelTier,
        messages: Sequence[Message],
        ctx: CallContext,
        max_tokens: int = 1024,
        temperature: float | None = None,
    ) -> LLMResult:
        self.calls.append((ctx.node_id, messages[-1].content))
        if ctx.node_id == "plan":
            text = self._plan_text
        else:
            if self._write_failures > 0:
                self._write_failures -= 1
                raise LLMCallError(500, detail="注入的模拟故障")
            text = self._report_text
        return LLMResult(
            text=text, model="stub", request_id=None, usage=LLMUsage(0, 0), cost_yuan=Decimal(0)
        )


def test_parse_queries_tolerates_fence_and_prose() -> None:
    raw = '好的，以下是查询词组：\n```json\n["良品铺子 营收", "良品铺子 诉讼"]\n```\n希望有帮助。'
    assert parse_queries(raw) == ["良品铺子 营收", "良品铺子 诉讼"]


def test_parse_queries_rejects_non_array() -> None:
    with pytest.raises(ArgusError):
        parse_queries("我无法完成这个任务")


@_needs_corpus
async def test_s1_chain_flow() -> None:
    stub = StubLLM(
        plan_text='["良品铺子 营收 净利润", "良品铺子 配料表 举报"]',
        report_text="测试报告正文 [1][2]",
    )
    graph = build_graph(stub, CorpusIndex.load(), scenario_id="s1-test").compile(  # type: ignore[arg-type]
        checkpointer=InMemorySaver()
    )
    state = await graph.ainvoke({"company": "良品铺子"}, {"configurable": {"thread_id": "t-flow"}})
    assert state["queries"] == ["良品铺子 营收 净利润", "良品铺子 配料表 举报"]
    assert state["evidence"]
    assert len(state["evidence"]) <= 8
    assert state["report"] == "测试报告正文 [1][2]"
    write_prompt = stub.calls[-1][1]
    assert "[1] 《" in write_prompt  # 编号证据进了 write 的 prompt
    assert "良品铺子" in write_prompt


@_needs_corpus
async def test_s1_resume_reruns_only_failed_node() -> None:
    stub = StubLLM(plan_text='["良品铺子 营收"]', report_text="续跑后的报告", write_failures=1)
    graph = build_graph(stub, CorpusIndex.load(), scenario_id="s1-test").compile(  # type: ignore[arg-type]
        checkpointer=InMemorySaver()
    )
    cfg = {"configurable": {"thread_id": "t-resume"}}
    with pytest.raises(LLMCallError):
        await graph.ainvoke({"company": "良品铺子"}, cfg)
    snapshot = await graph.aget_state(cfg)
    assert snapshot.next == ("write",)  # plan/retrieve 的检查点已入库，断在 write
    state = await graph.ainvoke(None, cfg)  # None = 不注入新输入，携检查点续跑
    assert state["report"] == "续跑后的报告"
    assert len([c for c in stub.calls if c[0] == "plan"]) == 1  # plan 未重跑
    assert len([c for c in stub.calls if c[0] == "write"]) == 2  # write 失败一次 + 续跑一次
