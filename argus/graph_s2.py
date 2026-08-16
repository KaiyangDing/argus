"""S2 多 Agent 化：supervisor 分解 → 并行 researcher 子图 → 汇总去重 → 引用写作。

S2 验收口径（三个概念的可执行版本）：
- supervisor 模式：往哪些方向查的决策权集中在 supervisor 一个节点（产出 aspects），
  researcher 只执行分到的方面、无路由权——对比 S1 把四个方面硬编码进 plan prompt；
- 子图并行：fan_out 条件边返回 Send 列表，同一超步内并行执行 N 个 researcher 任务，
  每个 Send 自带独立输入状态；researcher 是独立 StateGraph（input/output_schema 收窄
  进出口），其 findings 输出经 operator.add reducer 汇入父图，超步屏障保证 merge
  在全部分支完成后才跑；
- MCP：researcher 不 import 检索代码，只持有一个 search_fn——CLI 把 MCP 会话
  （stdio 子进程 + tools/call）适配成该函数注入，见 argus/mcp_client.py。

断点续跑（并行版）：某个 researcher 失败时，同超步已成功分支的写入以 pending writes
落进检查点，续跑只重执行失败分支，成功分支不重跑（LangGraph 内置，零自研）。

cassette 坐标增补：并行分支的 node_id 必须全局唯一否则 call_index 计数随执行序漂移——
故 node_id = supervisor / {aspect_id}-queries / {aspect_id}-summary / write，
aspect_id 由 parse_aspects 按解析序钉死为 r1..rN，replay 下全链确定。
"""

import json
import operator
import re
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from argus.core.llm import CallContext, LLMClient, Message
from argus.core.types import ArgusError, ModelTier
from argus.graph import format_evidence, parse_queries
from argus.search import Evidence

type SearchFn = Callable[[list[str], str, int], Awaitable[list[Evidence]]]

_MIN_ASPECTS = 2
_MAX_ASPECTS = 5
_QUERIES_PER_ASPECT = 3

_SUPERVISOR_SYSTEM = "你是尽调研究主管。只输出一个 JSON 数组，不要输出任何其他文字。"

_SUPERVISOR_USER_TMPL = (
    "目标公司：{company}。请把该公司的尽调研究拆解为 4 个研究方面，每个方面一个对象，"
    "含 aspect（方面名，不超过 10 字）与 focus（该方面需要查证的要点，不超过 40 字）。"
    '输出格式示例：[{{"aspect": "经营业绩", "focus": "营收、净利润与门店渠道变化"}}, …]'
)

_QUERY_SYSTEM = "你是尽调研究员。只输出一个 JSON 字符串数组，不要输出任何其他文字。"

_QUERY_USER_TMPL = (
    "目标公司：{company}。你负责研究方面「{aspect}」（要点：{focus}）。"
    "给出 3 个中文检索查询词组，每个词组由 2-4 个关键词构成、词间以空格分隔，"
    '覆盖该方面的不同角度。输出格式示例：["关键词甲 关键词乙", "…", "…"]'
)

_SUMMARY_SYSTEM = "你是尽调研究员。只依据给定证据归纳要点，禁止编造；不要输出证据编号或引用标记。"

_SUMMARY_USER_TMPL = (
    "目标公司：{company}，研究方面「{aspect}」（要点：{focus}）。\n\n证据：\n{evidence_block}\n\n"
    "请用 100-180 字中文归纳该方面的核心发现；证据覆盖不到的要点直接写明证据不足。"
)

_NO_EVIDENCE_SUMMARY = "未检索到该方面的相关证据，证据不足。"

_WRITE_SYSTEM = (
    "你是尽调分析师。只依据给定的编号证据写报告，每个论断句末以 [编号] 标注出处"
    "（可多个，如 [1][3]）；证据覆盖不到的方面直接写明证据不足，禁止编造。"
)

_WRITE_USER_TMPL = (
    "目标公司：{company}\n\n各方面研究摘要（由并行研究员产出，仅供组织行文参考）：\n"
    "{sections_block}\n\n证据列表：\n{evidence_block}\n\n"
    "请依据以上材料撰写 900-1200 字的中文尽调研究报告：按研究方面依次分节，"
    "最后加一节「综合评估」；每个论断句末以 [编号] 标注出处。"
)


class Aspect(TypedDict):
    """supervisor 分解出的研究方面；aspect_id=r1..rN 兼任 cassette node_id 前缀与汇总排序键。"""

    aspect_id: str
    aspect: str
    focus: str


class Finding(TypedDict):
    """单个 researcher 的完整产出：经 operator.add 汇入父图（并行分支唯一的合并通道）。"""

    aspect_id: str
    aspect: str
    focus: str
    queries: list[str]
    summary: str
    evidence: list[Evidence]


class Section(TypedDict):
    """merge 产物：方面摘要 + 该方面证据的全局引用编号（与 S2State.evidence 位置对齐）。"""

    aspect: str
    summary: str
    refs: list[int]


class S2State(TypedDict):
    """S2 父图状态：findings 带 add reducer 承接并行写入，其余通道各只有一个写者。"""

    company: str
    aspects: list[Aspect]
    findings: Annotated[list[Finding], operator.add]
    evidence: list[Evidence]
    sections: list[Section]
    report: str


class ResearcherInput(TypedDict):
    """researcher 子图入口 = Send 载荷：company + 分到的方面。"""

    company: str
    aspect_id: str
    aspect: str
    focus: str


class ResearcherState(ResearcherInput):
    queries: list[str]
    evidence: list[Evidence]
    findings: list[Finding]


class ResearcherOutput(TypedDict):
    """子图出口收窄到 findings：company 等共享键不回写父图，避免并行分支撞 LastValue 通道。"""

    findings: list[Finding]


_ASPECT_ID_RE = re.compile(r"^r(\d+)$")


def finding_order(finding: Finding) -> int:
    """并行分支汇入序不保证稳定：按 aspect_id 数字序排列，merge 与 CLI 共用同一口径。"""
    match = _ASPECT_ID_RE.match(finding["aspect_id"])
    if match is None:
        raise ArgusError(f"非法 aspect_id：{finding['aspect_id']!r}（应为 r1..r{_MAX_ASPECTS}）")
    return int(match.group(1))


def _extract_json_array(raw: str) -> list[Any]:
    """从 LLM 输出提取首个完整 JSON 数组：raw_decode 容忍 ```json 围栏与前后缀说明文字。"""
    start = raw.find("[")
    if start < 0:
        raise ArgusError(f"输出中找不到 JSON 数组：{raw[:200]!r}")
    try:
        data, _ = json.JSONDecoder().raw_decode(raw[start:])
    except json.JSONDecodeError as exc:
        raise ArgusError(f"JSON 数组解析失败：{raw[start : start + 200]!r}") from exc
    if not isinstance(data, list):
        raise ArgusError(f"解析结果不是数组：{raw[:200]!r}")
    return data


def parse_aspects(raw: str) -> list[Aspect]:
    """解析 supervisor 输出为 2-5 个研究方面，按解析序分配 aspect_id=r1..rN。"""
    aspects: list[Aspect] = []
    for item in _extract_json_array(raw):
        if not isinstance(item, dict):
            continue
        aspect = str(item.get("aspect", "")).strip()
        focus = str(item.get("focus", "")).strip()
        if not aspect:
            continue
        aspects.append(Aspect(aspect_id=f"r{len(aspects) + 1}", aspect=aspect, focus=focus))
        if len(aspects) == _MAX_ASPECTS:
            break
    if len(aspects) < _MIN_ASPECTS:
        raise ArgusError(f"supervisor 未给出足够研究方面（至少 {_MIN_ASPECTS} 个）：{raw[:200]!r}")
    return aspects


def merge_findings(findings: list[Finding]) -> tuple[list[Evidence], list[Section]]:
    """全局去重编号：按 aspect_id 排序后逐方面并入，(source_id, text) 相同的证据共用首个编号。"""
    merged: list[Evidence] = []
    number_by_key: dict[tuple[str, str], int] = {}
    sections: list[Section] = []
    for finding in sorted(findings, key=finding_order):
        refs: list[int] = []
        for ev in finding["evidence"]:
            key = (ev["source_id"], ev["text"])
            number = number_by_key.get(key)
            if number is None:
                merged.append(ev)
                number = len(merged)
                number_by_key[key] = number
            if number not in refs:
                refs.append(number)
        sections.append(Section(aspect=finding["aspect"], summary=finding["summary"], refs=refs))
    return merged, sections


def format_sections(sections: list[Section]) -> str:
    lines = []
    for section in sections:
        refs = "".join(f"[{n}]" for n in section["refs"]) or "无"
        lines.append(f"【{section['aspect']}】（相关证据：{refs}）{section['summary']}")
    return "\n".join(lines)


def _build_researcher(
    llm: LLMClient, search_fn: SearchFn, *, scenario_id: str, k_per_aspect: int
) -> StateGraph[ResearcherState, None, ResearcherInput, ResearcherOutput]:
    """researcher 子图：为分到的方面生成查询 → 检索工具取证 → 归纳要点摘要。"""

    async def gen_queries(state: ResearcherState) -> dict[str, Any]:
        result = await llm.complete(
            tier=ModelTier.FLASH,
            messages=[
                Message("system", _QUERY_SYSTEM),
                Message(
                    "user",
                    _QUERY_USER_TMPL.format(
                        company=state["company"], aspect=state["aspect"], focus=state["focus"]
                    ),
                ),
            ],
            ctx=CallContext(scenario_id=scenario_id, node_id=f"{state['aspect_id']}-queries"),
            max_tokens=256,
        )
        return {"queries": parse_queries(result.text)[:_QUERIES_PER_ASPECT]}

    async def search(state: ResearcherState) -> dict[str, Any]:
        evidence = await search_fn(state["queries"], state["company"], k_per_aspect)
        return {"evidence": evidence}

    async def summarize(state: ResearcherState) -> dict[str, Any]:
        if state["evidence"]:
            result = await llm.complete(
                tier=ModelTier.FLASH,
                messages=[
                    Message("system", _SUMMARY_SYSTEM),
                    Message(
                        "user",
                        _SUMMARY_USER_TMPL.format(
                            company=state["company"],
                            aspect=state["aspect"],
                            focus=state["focus"],
                            evidence_block=format_evidence(state["evidence"]),
                        ),
                    ),
                ],
                ctx=CallContext(scenario_id=scenario_id, node_id=f"{state['aspect_id']}-summary"),
                max_tokens=512,
            )
            summary = result.text.strip()
        else:
            summary = _NO_EVIDENCE_SUMMARY  # 零证据不烧 LLM：replay 下调用序也随之确定
        finding = Finding(
            aspect_id=state["aspect_id"],
            aspect=state["aspect"],
            focus=state["focus"],
            queries=state["queries"],
            summary=summary,
            evidence=state["evidence"],
        )
        return {"findings": [finding]}

    sub = StateGraph(ResearcherState, input_schema=ResearcherInput, output_schema=ResearcherOutput)
    sub.add_node("gen_queries", gen_queries)
    sub.add_node("search", search)
    sub.add_node("summarize", summarize)
    sub.add_edge(START, "gen_queries")
    sub.add_edge("gen_queries", "search")
    sub.add_edge("search", "summarize")
    sub.add_edge("summarize", END)
    return sub


def build_graph_s2(
    llm: LLMClient,
    search_fn: SearchFn,
    *,
    scenario_id: str,
    k_per_aspect: int = 4,
) -> StateGraph[S2State, None, S2State, S2State]:
    """组装 S2 图，返回未编译 StateGraph——checkpointer 由调用方 compile 时注入。"""

    async def supervisor(state: S2State) -> dict[str, Any]:
        result = await llm.complete(
            tier=ModelTier.FLASH,
            messages=[
                Message("system", _SUPERVISOR_SYSTEM),
                Message("user", _SUPERVISOR_USER_TMPL.format(company=state["company"])),
            ],
            ctx=CallContext(scenario_id=scenario_id, node_id="supervisor"),
            max_tokens=512,
        )
        return {"aspects": parse_aspects(result.text)}

    def fan_out(state: S2State) -> list[Send]:
        return [
            Send("researcher", ResearcherInput(company=state["company"], **aspect))
            for aspect in state["aspects"]
        ]

    def merge(state: S2State) -> dict[str, Any]:
        evidence, sections = merge_findings(state["findings"])
        if not evidence:
            raise ArgusError(
                f"各研究方面均未检索到公司 {state['company']!r} 的证据"
                "（封版语料仅含：良品铺子 / 永辉超市 / 三只松鼠）"
            )
        return {"evidence": evidence, "sections": sections}

    async def write(state: S2State) -> dict[str, Any]:
        result = await llm.complete(
            tier=ModelTier.PLUS,
            messages=[
                Message("system", _WRITE_SYSTEM),
                Message(
                    "user",
                    _WRITE_USER_TMPL.format(
                        company=state["company"],
                        sections_block=format_sections(state["sections"]),
                        evidence_block=format_evidence(state["evidence"]),
                    ),
                ),
            ],
            ctx=CallContext(scenario_id=scenario_id, node_id="write"),
            max_tokens=3072,
        )
        return {"report": result.text}

    graph = StateGraph(S2State)
    graph.add_node("supervisor", supervisor)
    graph.add_node(
        "researcher",
        _build_researcher(
            llm, search_fn, scenario_id=scenario_id, k_per_aspect=k_per_aspect
        ).compile(),
    )
    graph.add_node("merge", merge)
    graph.add_node("write", write)
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor", fan_out, ["researcher"])
    graph.add_edge("researcher", "merge")
    graph.add_edge("merge", "write")
    graph.add_edge("write", END)
    return graph
