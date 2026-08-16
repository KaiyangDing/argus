"""S4 demo 事件层：把 astream(updates+debug, subgraphs=True) 原始事件翻译成 UI 进度视图。

为什么消费 debug 流：researcher 子图 output_schema 收窄到 findings，updates 流里
gen_queries/search 的载荷是 None，看不出哪个并行分支推进到了哪一步；debug 流的 task
事件自带该任务的输入状态（含 aspect_id/aspect），每次阶段推进都能归属到方面——
不改图代码、不加自定义 stream writer，纯消费框架已有事件。

本模块零 streamlit 依赖：apply_event / run_progress 是纯函数，tests/test_demo.py
用合成事件与 s2-lpz 带回放两路覆盖；argus/webapp.py 只做渲染。
"""

from typing import Any, TypedDict

from argus.graph_s2 import Section
from argus.search import Evidence

# researcher 分支阶段推进序：debug task 事件的节点名即阶段名；idle=派发前，done=finding 已汇入父图
STAGES = ("idle", "gen_queries", "search", "summarize", "done")

STAGE_LABELS = {
    "idle": "待派发",
    "gen_queries": "生成查询",
    "search": "检索取证",
    "summarize": "归纳摘要",
    "done": "完成",
}


class AspectView(TypedDict):
    """单个研究方面的 UI 视图：queries/summary/evidence_count 在 done 时一并就位。"""

    aspect_id: str
    aspect: str
    focus: str
    stage: str  # STAGES 之一
    queries: list[str]
    evidence_count: int
    summary: str


class RunView(TypedDict):
    """一次运行的全量视图：事件总量 ~3×N+6，webapp 每次变化整体重绘即可，不做增量。"""

    company: str
    aspects: list[AspectView]  # supervisor 产出前为空；产出后按解析序（=aspect_id 数字序）
    evidence: list[Evidence]
    sections: list[Section]
    report: str


def new_run(company: str) -> RunView:
    return RunView(company=company, aspects=[], evidence=[], sections=[], report="")


def _aspect_by_id(run: RunView, aspect_id: Any) -> AspectView | None:
    for view in run["aspects"]:
        if view["aspect_id"] == aspect_id:
            return view
    return None


def _advance(view: AspectView, stage: str) -> bool:
    """阶段只进不退：并行分支事件到达序不定，晚到的低阶段事件不得回拨状态。"""
    if STAGES.index(stage) <= STAGES.index(view["stage"]):
        return False
    view["stage"] = stage
    return True


def _apply_update(run: RunView, ns: tuple[Any, ...], payload: dict[str, Any]) -> bool:
    if ns:  # 子图 updates 载荷被 output_schema 收窄（多为 None）；阶段推进走 debug 流
        return False
    changed = False
    for node, update in payload.items():
        if not isinstance(update, dict):
            continue
        if node == "supervisor":
            run["aspects"] = [
                AspectView(
                    aspect_id=a["aspect_id"],
                    aspect=a["aspect"],
                    focus=a["focus"],
                    stage="idle",
                    queries=[],
                    evidence_count=0,
                    summary="",
                )
                for a in update.get("aspects") or []
            ]
            changed = True
        elif node == "researcher":
            for finding in update.get("findings") or []:
                view = _aspect_by_id(run, finding["aspect_id"])
                if view is None:
                    continue
                view["queries"] = list(finding["queries"])
                view["evidence_count"] = len(finding["evidence"])
                view["summary"] = finding["summary"]
                _advance(view, "done")
                changed = True
        elif node == "merge":
            run["evidence"] = update.get("evidence") or []
            run["sections"] = update.get("sections") or []
            changed = True
        elif node == "write":
            run["report"] = str(update.get("report") or "")
            changed = True
    return changed


def _apply_debug(run: RunView, ns: tuple[Any, ...], payload: dict[str, Any]) -> bool:
    """researcher 子图内的 task 启动事件 → 按输入里的 aspect_id 推进该方面阶段。"""
    if payload.get("type") != "task":
        return False
    task = payload.get("payload") or {}
    if not ns or task.get("name") not in ("gen_queries", "search", "summarize"):
        return False
    task_input = task.get("input")
    if not isinstance(task_input, dict):
        return False
    view = _aspect_by_id(run, task_input.get("aspect_id"))
    return view is not None and _advance(view, task["name"])


def apply_event(run: RunView, ns: tuple[Any, ...], mode: str, payload: Any) -> bool:
    """消费 astream(stream_mode=["updates", "debug"], subgraphs=True) 的一个事件。

    返回视图是否发生变化（webapp 据此决定要不要重绘）；未知形状一律静默忽略，
    demo 展示层不因框架事件格式演进而炸运行。
    """
    if not isinstance(payload, dict):
        return False
    if mode == "updates":
        return _apply_update(run, ns, payload)
    if mode == "debug":
        return _apply_debug(run, ns, payload)
    return False


def run_progress(run: RunView) -> float:
    """粗粒度进度 [0, 1]：supervisor 拆解占 10%，researcher 三阶段共 70%，merge 10%，write 10%。"""
    if not run["aspects"]:
        return 0.0
    top = len(STAGES) - 1
    per_aspect = sum(STAGES.index(v["stage"]) for v in run["aspects"]) / (top * len(run["aspects"]))
    fraction = 0.1 + 0.7 * per_aspect
    if run["evidence"] or run["sections"]:
        fraction = max(fraction, 0.9)
    if run["report"]:
        fraction = 1.0
    return round(fraction, 3)
