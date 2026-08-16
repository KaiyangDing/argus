"""S4 demo：streamlit 单页——选一家公司 → 流式看多 Agent 运行 → 带引用尽调报告。

    uv add streamlit                          # 一次性
    uv run streamlit run argus/webapp.py      # 从仓库根目录启动

与 CLI 完全同一条管线：build_graph_s2 + stdio MCP 检索 + cassette 录放 + BudgetGate。
dev 默认 replay：整页演示回放 s2-<slug> 带子，零网络零真实调用（BudgetGate 照记
折算费用，页脚如实标注）。k 钉死 4 与录制一致——检索不进带子，k 一变 summarize 的
prompt 就与录制不符，回放会因 request_digest 校验报 CassetteMismatchError。
缺带（s2-yh / s2-szss 未录时）页面明确报错，按 argus/cli.py docstring 录一次即可。
演示不落 checkpoint（InMemorySaver）；断点续跑语义看 CLI 的 --thread，本页不重复。
"""

import asyncio
import time
from collections.abc import Callable
from typing import Any

import streamlit as st
from langgraph.checkpoint.memory import InMemorySaver

from argus.core.cassette import CassetteStore
from argus.core.config import get_settings
from argus.core.llm import BudgetGate, LLMClient
from argus.core.types import ArgusError
from argus.demo import STAGE_LABELS, RunView, apply_event, new_run, run_progress
from argus.graph import evidence_label
from argus.graph_s2 import build_graph_s2
from argus.mcp_client import stdio_search_fn

_SCENARIO_SLUGS = {"良品铺子": "lpz", "永辉超市": "yh", "三只松鼠": "szss"}
_STAGE_ICONS = {"idle": "⏳", "gen_queries": "🧭", "search": "🔍", "summarize": "✍️", "done": "✅"}
_K_PER_ASPECT = 4  # 与 cassette 录制参数一致，勿改（见模块 docstring）
_PACE_SECONDS = 0.35  # replay 一两秒跑完，放慢节奏才看得见并行推进

type OnEvent = Callable[[tuple[Any, ...], str, Any], None]


async def _stream_graph(company: str, scenario: str, on_event: OnEvent) -> tuple[str, str]:
    """跑一次 S2 图，把每个流事件交给 on_event；返回 (llm_mode, 折算费用)。"""
    settings = get_settings()
    gate = BudgetGate("demo", settings.budget_default_yuan)
    client = LLMClient(settings, gates=[gate], cassette_store=CassetteStore())
    try:
        async with stdio_search_fn() as search_fn:
            graph = build_graph_s2(
                client, search_fn, scenario_id=scenario, k_per_aspect=_K_PER_ASPECT
            ).compile(checkpointer=InMemorySaver())
            async for ns, mode, payload in graph.astream(
                {"company": company},
                {"configurable": {"thread_id": f"demo-{scenario}"}},
                stream_mode=["updates", "debug"],
                subgraphs=True,
            ):
                on_event(ns, mode, payload)
    finally:
        await client.aclose()
    return settings.llm_mode, str(gate.spent_yuan)


def _clip(text: str, limit: int = 200) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


def _render_progress(run: RunView) -> None:
    st.progress(run_progress(run), text=f"研究进行中 · {run['company']}")
    if not run["aspects"]:
        st.caption("supervisor 正在拆解研究方面…")
        return
    for col, view in zip(st.columns(len(run["aspects"])), run["aspects"], strict=True):
        with col:
            st.markdown(f"**{view['aspect_id']} · {view['aspect']}**")
            st.caption(view["focus"] or "—")
            st.markdown(f"{_STAGE_ICONS[view['stage']]} {STAGE_LABELS[view['stage']]}")
            if view["stage"] == "done":
                st.caption(f"证据 {view['evidence_count']} 条")


def _render_result(run: RunView, llm_mode: str, spent: str) -> None:
    st.divider()
    st.markdown(run["report"])
    with st.expander(f"证据引用（{len(run['evidence'])} 条，跨方面全局去重编号）"):
        for i, ev in enumerate(run["evidence"], start=1):
            st.markdown(f"**{evidence_label(i, ev)}**（{ev['source_id']}）")
            st.caption(_clip(ev["text"]))
    with st.expander("研究方面明细（supervisor 分解 → researcher 并行执行）"):
        for view in run["aspects"]:
            st.markdown(f"**{view['aspect_id']} {view['aspect']}**：{'；'.join(view['queries'])}")
            st.caption(view["summary"])
    st.caption(
        f"模式 {llm_mode} | 折算费用 ¥{spent}（replay 为带内记账，无真实调用） | "
        f"方面 {len(run['sections'])} 个 | 证据 {len(run['evidence'])} 条"
    )


def main() -> None:
    st.set_page_config(page_title="Argus 尽调研究", page_icon="🔎", layout="wide")
    st.title("Argus · 多 Agent 尽调研究")
    st.caption(
        "输入一家公司 → supervisor 拆解研究方面 → researcher 并行检索封版语料（MCP）"
        "→ 汇总去重 → 带引用报告。LangGraph 实现。"
    )

    with st.sidebar:
        company = st.selectbox("目标公司（封版语料）", list(_SCENARIO_SLUGS))
        pace = st.toggle("放慢节奏（便于观察并行推进）", value=True)
        run_clicked = st.button("开始研究", type="primary", use_container_width=True)
        st.divider()
        st.caption(
            f"LLM 模式：**{get_settings().llm_mode}**"
            "（dev 默认 replay：回放 cassette，零网络零真实调用）"
        )
        st.caption("缺带报错时按 argus/cli.py docstring 录制一次（≤¥0.1/家）")

    if run_clicked:
        run = new_run(company)
        area = st.empty()

        def on_event(ns: tuple[Any, ...], mode: str, payload: Any) -> None:
            if apply_event(run, ns, mode, payload):
                with area.container():
                    _render_progress(run)
                if pace:
                    time.sleep(_PACE_SECONDS)

        with area.container():
            _render_progress(run)
        try:
            llm_mode, spent = asyncio.run(
                _stream_graph(company, f"s2-{_SCENARIO_SLUGS[company]}", on_event)
            )
        except ArgusError as exc:
            st.error(f"运行失败：{exc}")
            st.stop()
        st.session_state["last_run"] = (run, llm_mode, spent)

    if "last_run" in st.session_state:
        _render_result(*st.session_state["last_run"])


main()  # streamlit run 以脚本方式执行本模块
