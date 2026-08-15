"""S1 最小闭环：plan → retrieve → write 一条 LangGraph 链。

四件套（S1 验收口径）：
- State：S1State（TypedDict 通道集），节点返回局部更新，LangGraph 合并进通道；
- 节点：plan/write 走 LLM 薄客户端（replay 优先），retrieve 纯语料检索零 LLM；
- 边：START → plan → retrieve → write → END，线性无分支（S2 才引入 supervisor 并行）;
- checkpointer：compile(checkpointer=...) 后每个超步落一次检查点（按 thread_id 隔离），
  某节点抛错时此前检查点已持久化，携同 thread_id 以 ainvoke(None) 续跑，只重执行断点节点。

cassette 坐标：scenario_id 由 build_graph 闭包携带，node_id 即图节点名（plan/write），
attempt 固定 1（S1 无节点级重试），call_index 每节点单调计数（每节点恰一次调用即 0）。
"""

import json
import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from argus.core.llm import CallContext, LLMClient, Message
from argus.core.types import ArgusError, ModelTier
from argus.search import CorpusIndex, Evidence

_EVIDENCE_CLIP_CHARS = 800  # 证据入 prompt 截断：8 条 × 800 字 ≈ 3.2k token，qwen-plus 绰绰有余

_PLAN_SYSTEM = "你是尽调研究规划员。只输出一个 JSON 字符串数组，不要输出任何其他文字。"

_PLAN_USER_TMPL = (
    "目标公司：{company}。为撰写该公司的尽调研究报告，给出 4 个中文检索查询词组，"
    "每个词组由 2-4 个关键词构成、词间以空格分隔，依次覆盖四个方面："
    "主营业务与经营业绩、风险与诉讼合规、重大事件与舆情、行业地位与竞争格局。"
    '输出格式示例：["关键词甲 关键词乙", "关键词丙 关键词丁", "…", "…"]'
)

_WRITE_SYSTEM = (
    "你是尽调分析师。只依据给定的编号证据写报告，每个论断句末以 [编号] 标注出处"
    "（可多个，如 [1][3]）；证据覆盖不到的方面直接写明证据不足，禁止编造。"
)

_WRITE_USER_TMPL = (
    "目标公司：{company}\n\n证据列表：\n{evidence_block}\n\n"
    "请依据以上证据撰写 600-900 字的中文尽调研究报告，结构：一、公司概况与经营业绩；"
    "二、风险与合规；三、近期重大事件与舆情；四、综合评估。"
)

_JSON_ARRAY_RE = re.compile(r"\[.*?\]", re.DOTALL)


class S1State(TypedDict):
    """S1 图状态：company 为输入，其余由各节点写入（线性链，默认覆盖式通道即可）。"""

    company: str
    queries: list[str]
    evidence: list[Evidence]
    report: str


def parse_queries(raw: str) -> list[str]:
    """从 LLM 输出提取 JSON 字符串数组：容忍 ```json 围栏与前后缀说明文字，解析失败抛错。"""
    match = _JSON_ARRAY_RE.search(raw)
    if match is None:
        raise ArgusError(f"planner 输出中找不到 JSON 数组：{raw[:200]!r}")
    try:
        data = json.loads(match.group())
    except json.JSONDecodeError as exc:
        raise ArgusError(f"planner JSON 解析失败：{match.group()[:200]!r}") from exc
    queries = [q.strip() for q in data if isinstance(q, str) and q.strip()]
    if not queries:
        raise ArgusError(f"planner 未给出有效查询词组：{raw[:200]!r}")
    return queries[:6]


def _clip(text: str, limit: int = _EVIDENCE_CLIP_CHARS) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


def evidence_label(number: int, ev: Evidence) -> str:
    """证据编号标签：write 的 prompt 与 CLI 引用脚注共用同一编号口径。"""
    loc = f"第{ev['page']}页" if ev["page"] is not None else ev["source_id"]
    return f"[{number}] 《{ev['doc_title']}》{loc}"


def format_evidence(evidence: list[Evidence]) -> str:
    return "\n".join(
        f"{evidence_label(i, ev)}：{_clip(ev['text'])}" for i, ev in enumerate(evidence, start=1)
    )


def build_graph(
    llm: LLMClient,
    index: CorpusIndex,
    *,
    scenario_id: str,
    k_evidence: int = 8,
) -> StateGraph[S1State, None, S1State, S1State]:
    """组装 S1 链，返回未编译 StateGraph——checkpointer 由调用方 compile 时注入。"""

    async def plan(state: S1State) -> dict[str, Any]:
        result = await llm.complete(
            tier=ModelTier.FLASH,
            messages=[
                Message("system", _PLAN_SYSTEM),
                Message("user", _PLAN_USER_TMPL.format(company=state["company"])),
            ],
            ctx=CallContext(scenario_id=scenario_id, node_id="plan"),
            max_tokens=256,
        )
        return {"queries": parse_queries(result.text)}

    def retrieve(state: S1State) -> dict[str, Any]:
        evidence = index.search_many(state["queries"], company=state["company"], k_total=k_evidence)
        if not evidence:
            raise ArgusError(
                f"语料中检索不到公司 {state['company']!r} 的证据"
                "（封版语料仅含：良品铺子 / 永辉超市 / 三只松鼠）"
            )
        return {"evidence": evidence}

    async def write(state: S1State) -> dict[str, Any]:
        result = await llm.complete(
            tier=ModelTier.PLUS,
            messages=[
                Message("system", _WRITE_SYSTEM),
                Message(
                    "user",
                    _WRITE_USER_TMPL.format(
                        company=state["company"],
                        evidence_block=format_evidence(state["evidence"]),
                    ),
                ),
            ],
            ctx=CallContext(scenario_id=scenario_id, node_id="write"),
            max_tokens=2048,
        )
        return {"report": result.text}

    graph = StateGraph(S1State)
    graph.add_node("plan", plan)
    graph.add_node("retrieve", retrieve)
    graph.add_node("write", write)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "retrieve")
    graph.add_edge("retrieve", "write")
    graph.add_edge("write", END)
    return graph
