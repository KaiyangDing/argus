"""S3 评测：封版语料出题 + LLM judge 打分 + 回归基线。

防作弊设计（S3 验收口径）：
- 金标先行：eval/cases.jsonl 的要点从封版语料人工标注（source 字段溯源到 source_id），
  先于任何评测运行存在；禁止从生成报告反向抄题，否则指标循环自证；
- 输入白名单：要点判定只见（报告全文, 要点文本），不见中间摘要与证据表；引用忠实判定
  只见（论断句, 该句所引证据原文），不见报告其余部分——"支持"只能来自被引证据本身；
- quote 在场校验：judge 判 covered 必须逐字摘录报告原句，程序验证该句在场（空白不敏感），
  编造引文 → 判定降级为未覆盖并计 quote_errors——机器校验 judge，不盲信；
- 陷阱要点：kind=trap 的似真伪事实与 must 同流程判定（judge 无法区分），被盖章"覆盖"
  即暴露报告幻觉或 judge 放水，计 trap_leaks（目标恒为 0）。

回归基线：录制一次（pipeline + judge 全部进 s3-<case> 带子），
    $env:ARGUS_ENV="demo"; $env:ARGUS_LLM_MODE="record"
    uv run argus-eval                    # 三 case 全跑，约 ¥0.2
    $env:ARGUS_ENV="dev"; $env:ARGUS_LLM_MODE="replay"
    uv run argus-eval --promote          # replay 复核带子完整 + 写 eval/baseline.json
基线与带子同 commit 入库；此后 tests/test_eval_replay.py 强制回归——分数漂移必红，
指标变化只能来自"显式重录 → 人工复核 → 重定基线"的一次提交。
录制中途失败会落半盘带（run_case 的 finally 仍会落盘）：重跑同一命令整盘覆盖即可。
"""

import argparse
import asyncio
import json
import re
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver

from argus.core.cassette import CassetteStore
from argus.core.config import ArgusSettings, get_settings
from argus.core.llm import BudgetGate, CallContext, LLMClient, Message
from argus.core.logging import configure_logging
from argus.core.types import ArgusError, ModelTier
from argus.graph_s2 import SearchFn, build_graph_s2
from argus.mcp_client import stdio_search_fn
from argus.search import Evidence

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES_PATH = _REPO_ROOT / "eval" / "cases.jsonl"
DEFAULT_BASELINE_PATH = _REPO_ROOT / "eval" / "baseline.json"
DEFAULT_RESULTS_PATH = _REPO_ROOT / "runtime" / "eval" / "results.json"
CORPUS_META_PATH = _REPO_ROOT / "corpus" / "derived" / "corpus_meta.json"

_MIN_FACT_CHARS = 10  # 剔除引用标记后不足 10 字的碎句不计入事实句分母【实现细则】
_FAITH_SAMPLE_CAP = 6  # 忠实度抽样上限：等距覆盖全文，控制 judge 调用数【实现细则】
_EVIDENCE_CLIP_CHARS = 600

_REF_RE = re.compile(r"\[(\d+)\]")
_SENT_END_RE = re.compile(r"[。！？；]")
_HEADING_PREFIX_RE = re.compile(r"^(?:[一二三四五六七八九十]+、|【[^】]+】)")
_SENT_SPLIT_RE = re.compile(r"[^。！？；]*(?:[。！？；]\s*(?:\[\d+\]\s*)*|$)")
_WS_RE = re.compile(r"\s+")
_QUOTE_MARKS = "「」『』“”\"'‘’"  # judge 摘录时画蛇添足的包裹引号，在场校验前剥掉

_JUDGE_KP_SYSTEM = (
    "你是严格的评测判定员。只依据给定报告的文字判断，不使用任何外部知识，"
    "不做善意推测。严格按要求的两行格式输出，不要输出任何其他文字。"
)

_JUDGE_KP_USER_TMPL = (
    "报告全文：\n{report}\n\n待判定要点：{keypoint}\n\n"
    "判定：仅凭报告文字能否推出该要点成立（含义一致才算覆盖；只是主题相关、"
    "方向相反或数字不符都算未覆盖）。输出恰好两行，第一行只能写「覆盖：是」或"
    "「覆盖：否」（不要写“未覆盖”等其他形式），第二行以「原句：」开头：\n"
    "覆盖：是（或：否）\n"
    "原句：逐字摘录报告中支撑判定的那句话，不要添加引号或改写；覆盖为否时本行留空"
)

_JUDGE_CITE_SYSTEM = (
    "你是严格的引用核查员。只依据给出的证据文字判断，不使用任何外部知识。"
    "严格按要求的两行格式输出，不要输出任何其他文字。"
)

_JUDGE_CITE_USER_TMPL = (
    "论断句：{sentence}\n\n该句所引证据原文：\n{evidence_block}\n\n"
    "判定：仅凭这些证据能否支持该论断句的全部事实内容（部分支持、需要外部知识补全"
    "都算不支持）；若论断句本身是「证据不足/未披露」类否定性陈述，证据确实不含"
    "该信息即算支持。输出恰好两行，第一行只能写「支持：是」或「支持：否」"
    "（不要写“不支持”等其他形式），第二行以「理由：」开头：\n"
    "支持：是（或：否）\n"
    "理由：不超过 30 字的一句话"
)


class KeyPoint(TypedDict):
    """金标要点：must=报告应覆盖（source 溯源到语料）；trap=语料反驳的似真伪事实。"""

    kp_id: str
    text: str
    kind: str  # "must" | "trap"（loader 校验）
    source: str  # must：语料 source_id；trap：""


class EvalCase(TypedDict):
    case_id: str
    company: str
    keypoints: list[KeyPoint]


class KeyPointVerdict(TypedDict):
    """judge_covered=judge 原判；covered=经 quote 在场校验后的终判（两者差=quote_error）。"""

    kp_id: str
    kind: str
    judge_covered: bool
    covered: bool
    quote: str


class CitationVerdict(TypedDict):
    sentence: str
    refs: list[int]
    supported: bool
    reason: str


class CaseScore(TypedDict):
    """单 case 全部指标：纯 JSON 标量，落盘/对比/断言共用同一形状。"""

    case_id: str
    company: str
    must_total: int
    must_covered: int
    keypoint_coverage: float
    trap_total: int
    trap_leaks: int
    quote_errors: int
    factual_sentences: int
    cited_sentences: int
    citation_rate: float
    invalid_refs: list[int]
    faith_sampled: int
    faith_supported: int
    faithfulness: float | None
    evidence_count: int
    report_chars: int
    cost_yuan: str


def corpus_hash() -> str:
    """封版语料指纹（corpus_meta.json）：写进基线 meta，评测钉在哪版语料上必须可查。"""
    try:
        meta = json.loads(CORPUS_META_PATH.read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return ""
    return str(meta.get("corpus_hash", ""))


def load_cases(path: Path = DEFAULT_CASES_PATH) -> list[EvalCase]:
    """载入并校验题库：kind 枚举、must 必须溯源、id 唯一、每 case 至少 3 条 must。"""
    if not path.exists():
        raise ArgusError(f"缺评测题库：{path}")
    cases: list[EvalCase] = []
    seen_case: set[str] = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ArgusError(f"题库第 {line_no} 行不是合法 JSON：{line[:100]!r}") from exc
        case_id = str(raw.get("case_id", "")).strip()
        if not case_id:
            raise ArgusError(f"题库第 {line_no} 行缺 case_id")
        if case_id in seen_case:
            raise ArgusError(f"case_id 重复：{case_id}")
        seen_case.add(case_id)
        company = str(raw.get("company", "")).strip()
        if not company:
            raise ArgusError(f"case {case_id} 缺公司名")
        kps_raw = raw.get("keypoints")
        if not isinstance(kps_raw, list):
            raise ArgusError(f"case {case_id} 缺 keypoints 数组")
        keypoints: list[KeyPoint] = []
        seen_kp: set[str] = set()
        for kp in kps_raw:
            kp_id = str(kp.get("kp_id", "")).strip()
            text = str(kp.get("text", "")).strip()
            kind = str(kp.get("kind", "")).strip()
            source = str(kp.get("source", "")).strip()
            if not kp_id or not text:
                raise ArgusError(f"case {case_id} 存在缺 kp_id/text 的要点")
            if kind not in ("must", "trap"):
                raise ArgusError(f"非法 kind：{kind!r}（只允许 must/trap）")
            if kp_id in seen_kp:
                raise ArgusError(f"kp_id 重复：{case_id}/{kp_id}")
            seen_kp.add(kp_id)
            if kind == "must" and not source:
                raise ArgusError(f"must 要点缺 source 溯源：{case_id}/{kp_id}（金标先行）")
            keypoints.append(KeyPoint(kp_id=kp_id, text=text, kind=kind, source=source))
        musts = sum(1 for k in keypoints if k["kind"] == "must")
        if musts < 3:
            raise ArgusError(f"case {case_id} 的 must 要点不足 3 条")
        cases.append(EvalCase(case_id=case_id, company=company, keypoints=keypoints))
    if not cases:
        raise ArgusError(f"题库为空：{path}")
    return cases


def _is_heading(line: str) -> bool:
    """标题行判据：剥掉 markdown 记号后以中文序号/【】开头，或短且无句读无引用。"""
    stripped = line.strip().strip("*#").strip()
    if not stripped:
        return True
    if _HEADING_PREFIX_RE.match(stripped):
        return True
    return (
        len(stripped) <= 40 and not _SENT_END_RE.search(stripped) and not _REF_RE.search(stripped)
    )


def split_sentences(report: str) -> list[str]:
    """报告 → 事实句列表：剔标题行，按句末标点切分并把紧随的 [n] 并回本句。"""
    sentences: list[str] = []
    for raw_line in report.splitlines():
        line = raw_line.strip()
        if not line or _is_heading(line):
            continue
        for match in _SENT_SPLIT_RE.finditer(line):
            sentence = match.group().strip()
            if len(_REF_RE.sub("", sentence)) >= _MIN_FACT_CHARS:
                sentences.append(sentence)
    return sentences


def extract_refs(sentence: str) -> list[int]:
    return [int(m) for m in _REF_RE.findall(sentence)]


def citation_stats(sentences: list[str], evidence_count: int) -> tuple[int, int, list[int]]:
    """→ (事实句数, 带引用句数, 越界引用编号)：citation_rate 与悬空引用的机器口径。"""
    cited = 0
    invalid: list[int] = []
    for sentence in sentences:
        refs = extract_refs(sentence)
        if refs:
            cited += 1
        invalid.extend(r for r in refs if r < 1 or r > evidence_count)
    return len(sentences), cited, invalid


def sample_cited(sentences: list[str], cap: int = _FAITH_SAMPLE_CAP) -> list[str]:
    """带引用句的确定性等距抽样：首尾必取、顺序保持——同一报告永远抽同几句（可回放）。"""
    cited = [s for s in sentences if extract_refs(s)]
    if len(cited) <= cap:
        return cited
    step = (len(cited) - 1) / (cap - 1)
    return [cited[round(i * step)] for i in range(cap)]


def parse_verdict(raw: str, label: str) -> bool:
    """行协议判定解析：找「label：是/否」行。判定输出弃用 JSON——录制实测 qwen-flash
    会在 JSON 字符串值里输出未转义引号炸解析；行协议把自由文本（原句/理由）放在
    受限词之外独立成行，从格式上根除转义问题。

    另容忍一类无歧义变体：行首否定前缀折叠（「不支持：…」「未覆盖…」→ 否，录制
    实测二号事故形态）；肯定折叠（「支持：证据充分」）存在"部分支持"歧义，不容忍。"""
    match = re.search(rf"{label}[^\S\n]*[:：][^\S\n]*(是|否)", raw)
    if match is not None:
        return match.group(1) == "是"
    if re.search(rf"(?:^|\n)[^\S\n]*(?:不|未|无|非){label}", raw):
        return False
    raise ArgusError(f"judge 输出中找不到「{label}：是/否」判定行：{raw[:200]!r}")


def extract_line(raw: str, label: str) -> str:
    """取「label：…」行冒号后的同行文本；缺行或空行返回空串（横向空白正则防吞下一行）。"""
    match = re.search(rf"{label}[^\S\n]*[:：][^\S\n]*(.+)", raw)
    return match.group(1).strip() if match else ""


def quote_in_report(quote: str, report: str) -> bool:
    """quote 在场校验（空白不敏感、剥包裹引号）：空 quote 不在场。"""
    normalized = _WS_RE.sub("", quote).strip(_QUOTE_MARKS)
    return bool(normalized) and normalized in _WS_RE.sub("", report)


def settle_keypoint_verdict(kp: KeyPoint, raw: str, report: str) -> KeyPointVerdict:
    """judge 原判 + quote 在场校验 → 终判：编造引文的 covered 一律降级（防 judge 幻觉）。"""
    judge_covered = parse_verdict(raw, "覆盖")
    quote = extract_line(raw, "原句")
    covered = judge_covered and quote_in_report(quote, report)
    return KeyPointVerdict(
        kp_id=kp["kp_id"],
        kind=kp["kind"],
        judge_covered=judge_covered,
        covered=covered,
        quote=quote,
    )


async def judge_keypoints(
    llm: LLMClient, report: str, case: EvalCase, *, scenario_id: str
) -> list[KeyPointVerdict]:
    """逐要点独立判定（must/trap 同流程，judge 无法区分）；顺序=题库序，带子坐标确定。"""
    verdicts: list[KeyPointVerdict] = []
    for kp in case["keypoints"]:
        result = await llm.complete(
            tier=ModelTier.FLASH,
            messages=[
                Message("system", _JUDGE_KP_SYSTEM),
                Message(
                    "user",
                    _JUDGE_KP_USER_TMPL.format(report=report, keypoint=kp["text"]),
                ),
            ],
            ctx=CallContext(scenario_id=scenario_id, node_id=f"judge-{kp['kp_id']}"),
            max_tokens=256,
            temperature=0.0,
        )
        verdicts.append(settle_keypoint_verdict(kp, result.text, report))
    return verdicts


def _clip(text: str, limit: int = _EVIDENCE_CLIP_CHARS) -> str:
    return text if len(text) <= limit else text[:limit] + "…"


async def judge_citations(
    llm: LLMClient, sampled: list[str], evidence: list[Evidence], *, scenario_id: str
) -> list[CitationVerdict]:
    """引用忠实判定：只给该句所引证据（白名单）；引用全越界的句子机器直接判不支持。"""
    verdicts: list[CitationVerdict] = []
    for i, sentence in enumerate(sampled, start=1):
        refs = [r for r in dict.fromkeys(extract_refs(sentence)) if 1 <= r <= len(evidence)]
        if not refs:
            verdicts.append(
                CitationVerdict(
                    sentence=sentence, refs=[], supported=False, reason="引用编号全部越界"
                )
            )
            continue  # 零合法引用不烧 LLM：replay 下调用序照样确定
        block = "\n".join(f"[{r}] {_clip(evidence[r - 1]['text'])}" for r in refs)
        result = await llm.complete(
            tier=ModelTier.FLASH,
            messages=[
                Message("system", _JUDGE_CITE_SYSTEM),
                Message(
                    "user",
                    _JUDGE_CITE_USER_TMPL.format(sentence=sentence, evidence_block=block),
                ),
            ],
            ctx=CallContext(scenario_id=scenario_id, node_id=f"judge-cite-{i}"),
            max_tokens=192,
            temperature=0.0,
        )
        verdicts.append(
            CitationVerdict(
                sentence=sentence,
                refs=refs,
                supported=parse_verdict(result.text, "支持"),
                reason=extract_line(result.text, "理由"),
            )
        )
    return verdicts


def score_case(
    case: EvalCase,
    report: str,
    evidence: list[Evidence],
    kp_verdicts: list[KeyPointVerdict],
    cite_verdicts: list[CitationVerdict],
    *,
    cost_yuan: Decimal,
) -> CaseScore:
    musts = [v for v in kp_verdicts if v["kind"] == "must"]
    traps = [v for v in kp_verdicts if v["kind"] == "trap"]
    must_covered = sum(1 for v in musts if v["covered"])
    sentences = split_sentences(report)
    factual, cited, invalid = citation_stats(sentences, len(evidence))
    supported = sum(1 for v in cite_verdicts if v["supported"])
    return CaseScore(
        case_id=case["case_id"],
        company=case["company"],
        must_total=len(musts),
        must_covered=must_covered,
        keypoint_coverage=round(must_covered / len(musts), 4),
        trap_total=len(traps),
        trap_leaks=sum(1 for v in traps if v["covered"]),
        quote_errors=sum(1 for v in kp_verdicts if v["judge_covered"] and not v["covered"]),
        factual_sentences=factual,
        cited_sentences=cited,
        citation_rate=round(cited / factual, 4) if factual else 0.0,
        invalid_refs=sorted(set(invalid)),
        faith_sampled=len(cite_verdicts),
        faith_supported=supported,
        faithfulness=round(supported / len(cite_verdicts), 4) if cite_verdicts else None,
        evidence_count=len(evidence),
        report_chars=len(report),
        cost_yuan=str(cost_yuan),
    )


def aggregate(scores: list[CaseScore]) -> dict[str, Any]:
    """跨 case 汇总：比率取均值，计数取总和；faithfulness 无抽样的 case 不计入均值。"""
    faith = [s["faithfulness"] for s in scores if s["faithfulness"] is not None]
    return {
        "keypoint_coverage": round(sum(s["keypoint_coverage"] for s in scores) / len(scores), 4),
        "citation_rate": round(sum(s["citation_rate"] for s in scores) / len(scores), 4),
        "faithfulness": round(sum(faith) / len(faith), 4) if faith else None,
        "trap_leaks": sum(s["trap_leaks"] for s in scores),
        "quote_errors": sum(s["quote_errors"] for s in scores),
        "invalid_ref_count": sum(len(s["invalid_refs"]) for s in scores),
        "cost_yuan": str(sum(Decimal(s["cost_yuan"]) for s in scores)),
    }


def compare_to_baseline(current: dict[str, Any], baseline: dict[str, Any]) -> list[str]:
    """对比 cases + aggregate 两节（meta 含日期/模式，不参与）；返回差异行，空=一致。"""
    diffs: list[str] = []

    def _walk(cur: Any, base: Any, path: str) -> None:
        if isinstance(base, dict) and isinstance(cur, dict):
            for key in sorted(base.keys() | cur.keys()):
                _walk(cur.get(key), base.get(key), f"{path}.{key}")
        elif cur != base:
            diffs.append(f"{path}: {base!r} → {cur!r}")

    for section in ("cases", "aggregate"):
        _walk(current.get(section), baseline.get(section), section)
    return diffs


async def run_case(
    settings: ArgusSettings,
    store: CassetteStore,
    search_fn: SearchFn,
    case: EvalCase,
    *,
    scenario_id: str,
    k_per_aspect: int = 4,
) -> tuple[CaseScore, dict[str, Any]]:
    """单 case 全链：S2 图生成报告 → 双 judge 打分 → 计分；返回 (得分, 判定明细)。

    每 case 独立 LLMClient/BudgetGate：花费按 case 结算，record 模式一 case 一盘带
    （client.aclose 落盘）。评测运行一次性跑完，checkpointer 用内存即可。
    """
    gate = BudgetGate(f"eval-{case['case_id']}", settings.budget_default_yuan)
    client = LLMClient(settings, gates=[gate], cassette_store=store)
    try:
        graph = build_graph_s2(
            client, search_fn, scenario_id=scenario_id, k_per_aspect=k_per_aspect
        ).compile(checkpointer=InMemorySaver())
        state = await graph.ainvoke(
            {"company": case["company"]}, {"configurable": {"thread_id": f"eval-{scenario_id}"}}
        )
        report, evidence = state["report"], state["evidence"]
        kp_verdicts = await judge_keypoints(client, report, case, scenario_id=scenario_id)
        sampled = sample_cited(split_sentences(report))
        cite_verdicts = await judge_citations(client, sampled, evidence, scenario_id=scenario_id)
    finally:
        await client.aclose()  # record 模式在此落盘本 case 的 cassette
    score = score_case(
        case, report, evidence, kp_verdicts, cite_verdicts, cost_yuan=gate.spent_yuan
    )
    return score, {"keypoints": kp_verdicts, "citations": cite_verdicts}


async def run_eval(cases: list[EvalCase], *, k_per_aspect: int = 4) -> dict[str, Any]:
    """全量评测：MCP stdio 一条会话服务所有 case；结果含 verdicts 明细供人工抽检。"""
    settings = get_settings()
    store = CassetteStore()
    scores: list[CaseScore] = []
    verdicts: dict[str, Any] = {}
    async with stdio_search_fn() as search_fn:
        for case in cases:
            score, details = await run_case(
                settings,
                store,
                search_fn,
                case,
                scenario_id=f"s3-{case['case_id']}",
                k_per_aspect=k_per_aspect,
            )
            scores.append(score)
            verdicts[case["case_id"]] = details
    return {
        "meta": {
            "llm_mode": settings.llm_mode,
            "corpus_hash": corpus_hash(),
            "date": datetime.now(UTC).isoformat(timespec="seconds"),
            "k_per_aspect": k_per_aspect,
        },
        "cases": {s["case_id"]: s for s in scores},
        "aggregate": aggregate(scores),
        "verdicts": verdicts,
    }


def _fmt_pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def _print_results(results: dict[str, Any], baseline_path: Path) -> None:
    print("\n====== S3 评测结果 ======")
    for score in results["cases"].values():
        print(
            f"[{score['case_id']}] {score['company']}："
            f"要点 {score['must_covered']}/{score['must_total']}"
            f"（{_fmt_pct(score['keypoint_coverage'])}）"
            f" 陷阱泄漏 {score['trap_leaks']}/{score['trap_total']}"
            f" 引用率 {_fmt_pct(score['citation_rate'])}"
            f" 忠实度 {_fmt_pct(score['faithfulness'])}"
            f" quote纠错 {score['quote_errors']} 花费 ¥{score['cost_yuan']}"
        )
    agg = results["aggregate"]
    print(
        f"总评：要点覆盖 {_fmt_pct(agg['keypoint_coverage'])}"
        f" | 引用率 {_fmt_pct(agg['citation_rate'])}"
        f" | 忠实度 {_fmt_pct(agg['faithfulness'])}"
        f" | 陷阱泄漏 {agg['trap_leaks']} | 越界引用 {agg['invalid_ref_count']}"
        f" | 总花费 ¥{agg['cost_yuan']}"
    )
    if baseline_path.exists():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        diffs = compare_to_baseline(results, baseline)
        if diffs:
            print(f"与基线存在 {len(diffs)} 处差异：")
            for line in diffs:
                print(f"  {line}")
        else:
            print("与基线一致。")
    else:
        print(f"尚无基线（{baseline_path}）：复核数字后用 --promote 建立。")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="argus-eval", description="Argus S3：评测与回归基线")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES_PATH, help="题库 jsonl 路径")
    parser.add_argument(
        "--case", action="append", default=None, help="只跑指定 case_id（可重复；默认全部）"
    )
    parser.add_argument("--k", type=int, default=4, help="每研究方面证据条数上限（默认 4）")
    parser.add_argument("--out", type=Path, default=DEFAULT_RESULTS_PATH, help="结果明细输出路径")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_PATH, help="回归基线路径")
    parser.add_argument(
        "--promote",
        action="store_true",
        help="打分后把本次 meta/cases/aggregate 写为回归基线（须全量运行）",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    configure_logging()
    try:
        if args.promote and args.case:
            raise ArgusError("--promote 必须全量运行，不能与 --case 同用（防半截基线）")
        cases = load_cases(args.cases)
        if args.case:
            wanted = set(args.case)
            unknown = wanted - {c["case_id"] for c in cases}
            if unknown:
                raise ArgusError(f"题库中不存在的 case_id：{sorted(unknown)}")
            cases = [c for c in cases if c["case_id"] in wanted]
        results = asyncio.run(run_eval(cases, k_per_aspect=args.k))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        _print_results(results, args.baseline)
        print(f"明细（含逐条判定与 quote，供人工抽检）已写入 {args.out}")
        if args.promote:
            baseline = {key: results[key] for key in ("meta", "cases", "aggregate")}
            args.baseline.parent.mkdir(parents=True, exist_ok=True)
            args.baseline.write_text(
                json.dumps(baseline, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            print(f"已定基线：{args.baseline}（与带子同 commit 入库）")
    except ArgusError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    except KeyboardInterrupt:
        print("\n已中断：record 模式下本次带子不完整，重跑同一命令整盘覆盖", file=sys.stderr)
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
