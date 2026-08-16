"""S3 评测回归基线：三家公司 pipeline + judge 全链带回放，分数与 eval/baseline.json 精确一致。

基线纪律（m0 缺带必红的同款延伸）：baseline.json 一旦在库，缺带子 / 带子 digest 失配 /
分数漂移都必须红——指标变化只能来自"显式重录 → 人工复核 → 重定基线"的一次提交，
不允许静默漂移。基线未建立（文件不存在）时本文件整体 skip：按 argus/eval.py 模块
docstring 的录制流程建基线后转为强制回归。
"""

import json
from typing import Any

import pytest
import respx

from argus.core.cassette import CassetteStore
from argus.core.config import ArgusSettings
from argus.search import DEFAULT_CHUNKS_PATH

eval_mod = pytest.importorskip("argus.eval", reason="S3 源码未应用（argus/eval.py）")
mcp_pkg = pytest.importorskip("mcp", reason="mcp 未安装：uv add mcp")
argus_mcp_server = pytest.importorskip("argus.mcp_server", reason="S2 源码未应用")
argus_mcp_client = pytest.importorskip("argus.mcp_client", reason="S2 源码未应用")

pytestmark = [
    pytest.mark.skipif(
        not DEFAULT_CHUNKS_PATH.exists(),
        reason="封版语料未就位：按 reports/m0_corpus_manifest.md 复现命令恢复 corpus/derived",
    ),
    pytest.mark.skipif(
        not eval_mod.DEFAULT_CASES_PATH.exists(),
        reason="S3 题库未就位：eval/cases.jsonl（金标要点，用户核对后入库）",
    ),
    pytest.mark.skipif(
        not eval_mod.DEFAULT_BASELINE_PATH.exists(),
        reason="S3 基线未建立：录制后 uv run argus-eval --promote",
    ),
]


def _settings() -> ArgusSettings:
    # 显式钉死 dev/replay：shell 里残留录制期环境变量也不会触发真实调用
    return ArgusSettings(_env_file=None, env="dev", llm_mode="replay")  # type: ignore[call-arg]


@respx.mock  # 不注册任何路由：一旦发出真实 HTTP 立刻报 unmocked（回放必须零网络）
async def test_eval_replay_matches_baseline() -> None:
    cases = eval_mod.load_cases()
    store = CassetteStore()
    settings = _settings()
    scores: list[dict[str, Any]] = []
    async with mcp_pkg.Client(argus_mcp_server.mcp) as client:
        search_fn = argus_mcp_client.client_search_fn(client)
        for case in cases:
            score, _details = await eval_mod.run_case(
                settings, store, search_fn, case, scenario_id=f"s3-{case['case_id']}"
            )
            scores.append(score)

    current = {"cases": {s["case_id"]: s for s in scores}, "aggregate": eval_mod.aggregate(scores)}
    baseline = json.loads(eval_mod.DEFAULT_BASELINE_PATH.read_text(encoding="utf-8"))
    assert eval_mod.compare_to_baseline(current, baseline) == []  # 分数与基线逐键精确一致
    assert baseline["meta"]["corpus_hash"] == eval_mod.corpus_hash()  # 基线钉在封版语料上
    assert len(respx.calls) == 0  # 全链（pipeline + judge）零 HTTP
