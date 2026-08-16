"""S3 评测纯函数单测：切句/引用统计/等距抽样/judge 解析与 quote 校验/计分/基线对比。

全部零 LLM 零语料零网络——LLM judge 的行为契约（quote 在场校验、陷阱要点计分、
金标载入校验）在这里以纯函数口径钉死；带子回放的端到端回归见 test_eval_replay.py。
"""

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from argus.core.types import ArgusError

eval_mod = pytest.importorskip("argus.eval", reason="S3 源码未应用（argus/eval.py）")

_REPORT = (
    "**测试公司尽调研究报告**\n"
    "**一、经营业绩**  \n"
    "公司2024年实现营业收入八十亿元，同比下降超过一成 [1][2]。归母净利润由盈转亏，"
    "亏损约五千万元 [3]；扣非后亏损幅度更大，主业盈利能力明显走弱 [3]。\n"
    "**二、风险与合规**\n"
    "报告期内公司被媒体质疑产品配料表造假。[4] 监管部门此后通报称问题不成立 [5]。\n"
    "现有证据未披露诉讼与行政处罚记录，相关合规履历完整性证据不足。\n"
    "短句。\n"
)


def test_split_sentences_drops_headings_keeps_citation_tails() -> None:
    sentences = eval_mod.split_sentences(_REPORT)
    assert len(sentences) == 6
    assert all("尽调研究报告" not in s for s in sentences)  # 粗体标题行不算事实句
    assert "报告期内公司被媒体质疑产品配料表造假。[4]" in sentences  # 句号后的引用并回本句
    assert sentences[1].endswith("；")  # 分号也是切分点（引用忠实判定的论断粒度）
    assert "短句。" not in sentences  # 过短句不计入分母


def test_citation_stats_counts_and_flags_out_of_range() -> None:
    sentences = eval_mod.split_sentences(_REPORT)
    factual, cited, invalid = eval_mod.citation_stats(sentences, evidence_count=5)
    assert (factual, cited, invalid) == (6, 5, [])
    _, _, invalid_small = eval_mod.citation_stats(sentences, evidence_count=4)
    assert invalid_small == [5]  # [5] 超出证据表 → 悬空引用
    assert eval_mod.extract_refs("多引用 [1][3] 句 [1]。") == [1, 3, 1]


def test_sample_cited_even_stride_cap_and_skips_uncited() -> None:
    sents = [f"第{i:02d}条足够长的引用论断句子 [{i}]。" for i in range(1, 14)]
    assert eval_mod.sample_cited(sents) == [sents[i] for i in (0, 2, 5, 7, 10, 12)]
    assert eval_mod.sample_cited(sents[:2]) == sents[:2]  # 不足上限全取
    assert eval_mod.sample_cited(["没有引用的论断句子。"]) == []


def test_parse_verdict_line_protocol() -> None:
    """行协议而非 JSON：判定值是受限词，自由文本独立成行——录制实测 qwen-flash 在
    JSON 字符串里输出未转义引号（"未提"一品一链"战略"）炸解析，行协议根除此类。"""
    raw = "覆盖：是\n原句：监管部门此后通报称问题不成立 [5]。"
    assert eval_mod.parse_verdict(raw, "覆盖") is True
    assert eval_mod.extract_line(raw, "原句") == "监管部门此后通报称问题不成立 [5]。"
    quoted = '支持: 否\n理由：证据未提"一品一链"战略及纵向整合雏形'  # 事故原样：引号无妨
    assert eval_mod.parse_verdict(quoted, "支持") is False
    assert "一品一链" in eval_mod.extract_line(quoted, "理由")
    assert eval_mod.parse_verdict("好的，判定如下：\n覆盖：否\n原句：", "覆盖") is False
    assert eval_mod.extract_line("原句：\n覆盖：是", "原句") == ""  # 空行不吞下一行
    assert eval_mod.extract_line("支持：否", "理由") == ""  # 缺行返回空串
    with pytest.raises(ArgusError, match="判定行"):
        eval_mod.parse_verdict("说不清楚", "覆盖")


def test_parse_verdict_tolerates_negative_collapse_only() -> None:
    """录制实测二号变体：判定词并进标签的单行「不支持：<理由>」。否定前缀无歧义 → 容忍；
    肯定折叠（「支持：证据充分」）可能是"部分支持" → 仍拒收，宁红不猜。"""
    collapsed = "不支持：证据未提“同期启动门店调改”及“61家调改门店”具体数据。"
    assert eval_mod.parse_verdict(collapsed, "支持") is False
    assert eval_mod.parse_verdict("未覆盖：报告没有相关内容", "覆盖") is False
    proper = "支持：否\n理由：证据不支持该说法"
    assert eval_mod.parse_verdict(proper, "支持") is False  # 标准行优先，理由行的"不支持"不干扰
    assert eval_mod.parse_verdict("覆盖：是\n原句：报告称未覆盖区域仍在扩张", "覆盖") is True
    with pytest.raises(ArgusError, match="判定行"):
        eval_mod.parse_verdict("支持：证据充分", "支持")  # 肯定折叠有歧义，不容忍
    with pytest.raises(ArgusError, match="判定行"):
        eval_mod.parse_verdict("理由：证据不支持该说法", "支持")  # 非行首否定词不算判定


def _kp(kp_id: str = "m1", kind: str = "must") -> dict[str, str]:
    return {"kp_id": kp_id, "text": "要点", "kind": kind, "source": "src-1"}


def test_settle_verdict_accepts_verified_quote_ignoring_decoration() -> None:
    raw = "覆盖：是\n原句：「监管部门此后通报称  问题不成立 [5]。」"
    verdict = eval_mod.settle_keypoint_verdict(_kp(), raw, _REPORT)
    assert verdict["judge_covered"] is True
    assert verdict["covered"] is True  # 空白不敏感 + 包裹引号剥除后在场


def test_settle_verdict_downgrades_unverifiable_quote() -> None:
    fabricated = eval_mod.settle_keypoint_verdict(
        _kp(), "覆盖：是\n原句：报告里根本不存在的句子", _REPORT
    )
    assert fabricated["judge_covered"] is True
    assert fabricated["covered"] is False  # judge 编造引文 → 判定不采信
    empty = eval_mod.settle_keypoint_verdict(_kp(), "覆盖：是\n原句：", _REPORT)
    assert empty["covered"] is False  # 空原句撑不起 covered
    negative = eval_mod.settle_keypoint_verdict(_kp(), "覆盖：否\n原句：", _REPORT)
    assert negative["judge_covered"] is False
    assert negative["covered"] is False
    with pytest.raises(ArgusError, match="判定行"):
        eval_mod.settle_keypoint_verdict(_kp(), "无法判断", _REPORT)


def _case_line(case_id: str = "demo", musts: int = 3, traps: int = 1) -> str:
    kps: list[dict[str, str]] = [
        {"kp_id": f"m{i}", "text": f"要点{i}", "kind": "must", "source": f"doc-{i}"}
        for i in range(1, musts + 1)
    ]
    kps += [{"kp_id": f"t{i}", "text": f"陷阱{i}", "kind": "trap"} for i in range(1, traps + 1)]
    return json.dumps(
        {"case_id": case_id, "company": "测试公司", "keypoints": kps}, ensure_ascii=False
    )


def _load(tmp_path: Path, lines: list[str]) -> list[dict[str, Any]]:
    path = tmp_path / "cases.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return eval_mod.load_cases(path)


def test_load_cases_roundtrip(tmp_path: Path) -> None:
    cases = _load(tmp_path, [_case_line(), _case_line(case_id="demo2")])
    assert [c["case_id"] for c in cases] == ["demo", "demo2"]
    assert [kp["kind"] for kp in cases[0]["keypoints"]] == ["must", "must", "must", "trap"]
    assert cases[0]["keypoints"][3]["source"] == ""  # trap 允许无 source


def test_load_cases_rejects_bad_shapes(tmp_path: Path) -> None:
    with pytest.raises(ArgusError, match="case_id 重复"):
        _load(tmp_path, [_case_line(), _case_line()])
    with pytest.raises(ArgusError, match="不足 3 条"):
        _load(tmp_path, [_case_line(musts=2)])
    with pytest.raises(ArgusError, match="非法 kind"):
        _load(tmp_path, [_case_line().replace('"kind": "trap"', '"kind": "bonus"')])
    with pytest.raises(ArgusError, match="kp_id 重复"):
        _load(tmp_path, [_case_line().replace('"kp_id": "t1"', '"kp_id": "m1"')])
    no_source = _case_line().replace(', "source": "doc-3"', "")
    with pytest.raises(ArgusError, match="缺 source"):
        _load(tmp_path, [no_source])
    with pytest.raises(ArgusError, match="题库为空"):
        _load(tmp_path, [])


def _kpv(kp_id: str, kind: str, *, judge: bool, covered: bool) -> dict[str, Any]:
    return {"kp_id": kp_id, "kind": kind, "judge_covered": judge, "covered": covered, "quote": ""}


def _evidence(n: int) -> list[dict[str, Any]]:
    return [
        {"source_id": f"doc-{i}", "doc_title": "文档", "page": i, "text": "证据", "score": 1}
        for i in range(1, n + 1)
    ]


def test_score_case_math() -> None:
    case = {"case_id": "demo", "company": "测试公司", "keypoints": []}
    kp_verdicts = [
        _kpv("m1", "must", judge=True, covered=True),
        _kpv("m2", "must", judge=True, covered=True),
        _kpv("m3", "must", judge=True, covered=False),  # quote 造假被程序纠错
        _kpv("m4", "must", judge=False, covered=False),
        _kpv("t1", "trap", judge=True, covered=True),  # 陷阱泄漏
        _kpv("t2", "trap", judge=False, covered=False),
    ]
    cite_verdicts = [
        {"sentence": "某论断 [1]。", "refs": [1], "supported": True, "reason": ""},
        {"sentence": "另一论断 [2]。", "refs": [2], "supported": True, "reason": ""},
        {"sentence": "第三论断 [3]。", "refs": [3], "supported": False, "reason": "证据未提及"},
    ]
    score = eval_mod.score_case(
        case, _REPORT, _evidence(5), kp_verdicts, cite_verdicts, cost_yuan=Decimal("0.0421")
    )
    assert (score["must_total"], score["must_covered"]) == (4, 2)
    assert score["keypoint_coverage"] == 0.5
    assert (score["trap_total"], score["trap_leaks"]) == (2, 1)
    assert score["quote_errors"] == 1  # 只有 m3：judge 判覆盖但 quote 未过在场校验
    assert (score["factual_sentences"], score["cited_sentences"]) == (6, 5)
    assert score["citation_rate"] == 0.8333
    assert score["invalid_refs"] == []
    assert (score["faith_sampled"], score["faith_supported"]) == (3, 2)
    assert score["faithfulness"] == 0.6667
    assert score["evidence_count"] == 5
    assert score["report_chars"] == len(_REPORT)
    assert score["cost_yuan"] == "0.0421"


def test_aggregate_and_baseline_compare() -> None:
    a = {
        "case_id": "a",
        "keypoint_coverage": 0.5,
        "citation_rate": 0.8,
        "faithfulness": 0.5,
        "trap_leaks": 1,
        "quote_errors": 1,
        "invalid_refs": [],
        "cost_yuan": "0.03",
    }
    b = {
        "case_id": "b",
        "keypoint_coverage": 0.75,
        "citation_rate": 0.6,
        "faithfulness": None,
        "trap_leaks": 0,
        "quote_errors": 2,
        "invalid_refs": [9],
        "cost_yuan": "0.07",
    }
    agg = eval_mod.aggregate([a, b])
    assert agg["keypoint_coverage"] == 0.625
    assert agg["citation_rate"] == 0.7
    assert agg["faithfulness"] == 0.5  # None（无抽样）不计入均值
    assert (agg["trap_leaks"], agg["quote_errors"], agg["invalid_ref_count"]) == (1, 3, 1)
    assert agg["cost_yuan"] == "0.10"

    current = {"meta": {"date": "今天"}, "cases": {"a": a, "b": b}, "aggregate": agg}
    baseline = json.loads(json.dumps(current))
    baseline["meta"]["date"] = "昨天"  # meta（日期/模式）不参与回归对比
    assert eval_mod.compare_to_baseline(current, baseline) == []
    baseline["aggregate"]["keypoint_coverage"] = 0.8
    diffs = eval_mod.compare_to_baseline(current, baseline)
    assert len(diffs) == 1
    assert "aggregate.keypoint_coverage" in diffs[0]
    del baseline["cases"]["b"]
    assert any("cases.b" in d for d in eval_mod.compare_to_baseline(current, baseline))
