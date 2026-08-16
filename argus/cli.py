"""S2 CLI：一条命令跑通 supervisor → 并行 researcher → 汇总 → 引用报告。

    uv run argus 良品铺子

启动时先以 stdio 子进程拉起语料检索 MCP 服务器（python -m argus.mcp_server），
researcher 经 tools/call 取证——图代码只见 SearchFn，不知道 MCP 存在。

断点续跑（S1 语义的并行版）：checkpointer 每个超步后落盘 runtime/checkpoints.sqlite，
以 thread_id 隔离运行；启动时先 aget_state 查该 thread 有无待执行节点（snapshot.next
非空 = 上次没跑完），有则 ainvoke(None) 从断点继续。并行超步中某个 researcher 失败时，
成功分支的写入已作为 pending writes 入库，续跑只重执行失败分支。

录制 S2 cassette（一次性，≤¥0.1，产物入 git 后 replay 永久零调用）：
    $env:ARGUS_ENV="demo"; $env:ARGUS_LLM_MODE="record"
    uv run argus 良品铺子 --thread rec-s2-lpz
    $env:ARGUS_ENV="dev"; $env:ARGUS_LLM_MODE="replay"
录制会话必须整条链一次跑通（半途失败会落半盘带子），故 record 模式禁止续跑旧 thread；
失败后换新 --thread 重录即可完整覆盖。
"""

import argparse
import asyncio
import sys
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from argus.core.cassette import CassetteStore
from argus.core.config import get_settings
from argus.core.llm import BudgetGate, LLMClient
from argus.core.logging import configure_logging
from argus.core.types import ArgusError
from argus.graph import evidence_label
from argus.graph_s2 import build_graph_s2, finding_order
from argus.mcp_client import stdio_search_fn

DEFAULT_DB = Path("runtime") / "checkpoints.sqlite"

# 封版语料三家公司 → cassette/thread 默认 id 的 ASCII slug；语料外公司原样返回（检索会报错）
_SCENARIO_SLUGS = {"良品铺子": "lpz", "永辉超市": "yh", "三只松鼠": "szss"}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="argus", description="Argus S2：公司尽调研究报告")
    parser.add_argument("company", help="目标公司名（封版语料：良品铺子 / 永辉超市 / 三只松鼠）")
    parser.add_argument(
        "--thread", default=None, help="运行线程 id，默认 s2-<公司slug>；同 id 续跑"
    )
    parser.add_argument("--scenario", default=None, help="cassette 场景 id，默认 s2-<公司slug>")
    parser.add_argument("--k", type=int, default=4, help="每个研究方面的证据条数上限（默认 4）")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="checkpoint SQLite 路径")
    parser.add_argument("--budget", type=Decimal, default=None, help="本次运行预算上限（元）")
    return parser


async def _run(args: argparse.Namespace) -> None:
    settings = get_settings()
    slug = _SCENARIO_SLUGS.get(args.company, args.company)
    thread = args.thread or f"s2-{slug}"
    scenario = args.scenario or f"s2-{slug}"
    gate = BudgetGate(
        "s2-run", args.budget if args.budget is not None else settings.budget_default_yuan
    )
    client = LLMClient(settings, gates=[gate], cassette_store=CassetteStore())
    args.db.parent.mkdir(parents=True, exist_ok=True)
    try:
        async with (
            stdio_search_fn() as search_fn,
            AsyncSqliteSaver.from_conn_string(str(args.db)) as saver,
        ):
            graph = build_graph_s2(
                client, search_fn, scenario_id=scenario, k_per_aspect=args.k
            ).compile(checkpointer=saver)
            cfg: dict[str, Any] = {"configurable": {"thread_id": thread}}
            snapshot = await graph.aget_state(cfg)
            if snapshot.next:
                if settings.llm_mode == "record":
                    raise ArgusError(
                        "录制会话必须整条链一次跑通（避免半盘带子）：请换一个新 --thread 重录"
                    )
                print(f"检测到断点（待执行节点：{', '.join(snapshot.next)}），从检查点续跑…")
                state = await graph.ainvoke(None, cfg)
            else:
                state = await graph.ainvoke({"company": args.company}, cfg)
    finally:
        await client.aclose()  # record 模式在此落盘 cassette

    print("\n====== 尽调研究报告 ======\n")
    print(state["report"])
    print("\n—— 研究方面（supervisor 分解，researcher 并行执行）——")
    for finding in sorted(state["findings"], key=finding_order):
        print(f"{finding['aspect_id']} {finding['aspect']}：{'；'.join(finding['queries'])}")
    print("\n—— 证据引用 ——")
    for i, ev in enumerate(state["evidence"], start=1):
        print(f"{evidence_label(i, ev)}（{ev['source_id']}）")
    print(
        f"\n—— 本次运行 ——\n模式 {settings.llm_mode} | 花费 ¥{gate.spent_yuan} | "
        f"thread={thread} | scenario={scenario} | "
        f"方面 {len(state['sections'])} 个 | 证据 {len(state['evidence'])} 条"
    )


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    configure_logging()
    try:
        asyncio.run(_run(args))
    except ArgusError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    except KeyboardInterrupt:
        print("\n已中断：已完成超步的检查点在库，重跑同一命令将从断点续跑", file=sys.stderr)
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
