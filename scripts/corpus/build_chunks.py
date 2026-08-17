"""content_list → chunks.jsonl（v3 阶段 B，[AI写]）：MinerU 块流映射为检索块，纯函数确定性构建。

分发规则（v3 契约，产品仓同口径）：
- header（页眉）/ footer / page_number → 丢弃记数（页眉=文档名逐页重复，doc_title 字段已载）；
- text 带 text_level → 章节面包屑（多级：新标题清除更深层级；"××年度报告"类封面卷名
  计数但不进面包屑——与 doc_title 重复）；不独立成块；
- text 正文 → sanitize 脱敏 → 目标 800 / 上限 1200 字聚合，换节冲洗；
- table → 渲染为竖线分隔文本行（每 <tr> 一行、单元格 " | " 连接、剥全部 HTML 标签——
  实测标签占 HTML 表字符 75%，纯噪声）+ 修"逗号后空格"劈开的数字；表题/表脚注随体；
  < 400 字小表随文入流；> 2000 字按行组切分、每组重复表头行（脚注只挂末组）；
  表前 ≤200 字的缓冲短文（如"单位：元"）折叠进表块作上下文，不再挤成碎块；
- image → 有 VLM 图述旁挂（corpus/derived/vlm_captions.jsonl，可选）则独立成块并标
  [图述]（模型转写非原文）；否则图题/图注以 [图] 前缀随文入流；两者皆无丢弃记数；
- 计划外块类型一律丢弃并记账（报告可查，绝不静默）。

schema（冻结契约）：chunk_id = sha256(doc_sha:seq)（顶替 v1 char_offset 公式——MinerU 重排
文本无原文偏移）；company 为新增显式字段（source_id 前缀派生）；source_id / doc_title /
page / text 与 v1 同名同义，search.py 零改动可读。

确定性：纯函数、无模型无随机无时间戳——阶段 A（模型推理）的非确定性由"产物冻结"纪律包住，
本步恢复"同输入必得同输出"。

CLI：uv run python scripts/corpus/build_chunks.py --out corpus/derived/chunks_v3_staging.jsonl
     （验收后再以默认 --out corpus/derived/chunks.jsonl 正式切换）
"""

import argparse
import hashlib
import json
import re
import sys
from html import unescape
from pathlib import Path
from typing import Any

from scripts.corpus.sanitize import SanitizeStats, flag_address_lines, sanitize_text

TARGET_CHARS = 800
MAX_CHARS = 1200
TABLE_INLINE_MAX = 400   # 小于此长的整表随文入流，保留上下文局部性
TABLE_MAX = 2000         # 表块上限（渲染后文本）；超过按行组切
FOLD_MAX = 200           # 表前缓冲 ≤ 此长折叠进表块（"单位：元"类前导短句）
DROP_TYPES = {"header", "footer", "page_number"}
COMPANY_BY_SLUG = {"lpz": "良品铺子", "yh": "永辉超市", "szss": "三只松鼠"}

_SENTENCE_ENDS = "。！？"
_TR_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.DOTALL)
_TD_RE = re.compile(r"<t[dh][^>]*>(.*?)</t[dh]>", re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
_COMMA_SPACE_RE = re.compile(r"(?<=\d),\s+(?=\d{3})")       # "2,243,055, 222.59" → 修复
_DOCLIKE_TITLE_RE = re.compile(r"(半?年度报告(全文)?|招股说明书)$")


def _render_table(html: str) -> list[str]:
    """HTML 表 → 文本行（每 <tr> 一行、单元格 ' | ' 连接）；全空行丢弃；无 <tr> 退化为剥标签整段。"""
    lines: list[str] = []
    for row_inner in _TR_RE.findall(html):
        cells = [_TAG_RE.sub(" ", c).strip() for c in _TD_RE.findall(row_inner)]
        if any(cells):
            lines.append(" | ".join(cells))
    if not lines:
        stripped = _TAG_RE.sub(" ", html).strip()
        lines = [stripped] if stripped else []
    return [_COMMA_SPACE_RE.sub(",", unescape(line)) for line in lines]


def _split_long_unit(text: str) -> list[str]:
    """超长段兜底（v1 句切逻辑回迁）：按句末标点切进上限，窗口内无句界则硬切。

    当前语料实测零触发（MinerU 版面段落受作者分段习惯约束，无一超 1200）；
    本函数为未来语料（如产品阶段用户上传的密排长段文档）预置，触发即计入
    report.oversize_units 哨兵。
    """
    pieces: list[str] = []
    start = 0
    n = len(text)
    while n - start > MAX_CHARS:
        window = text[start : start + MAX_CHARS]
        cut_rel = max(window.rfind(ch) for ch in _SENTENCE_ENDS)
        cut = start + (cut_rel + 1 if cut_rel >= 0 else MAX_CHARS)
        pieces.append(text[start:cut])
        start = cut
    pieces.append(text[start:])
    return pieces


def _join_caption(value: object) -> str:
    """MinerU 的 *_caption/*_footnote 实测为 list[str]；容错 str/None。"""
    if isinstance(value, list):
        return " ".join(str(v).strip() for v in value if str(v).strip())
    return str(value).strip() if value else ""


def _looks_like_header(line: str) -> bool:
    """表头行准入：不超长且空胞不过半——跨页合并表的续行（大量空胞+一条长文本胞）不配当表头。"""
    cells = [c.strip() for c in line.split(" | ")]
    return len(line) <= 200 and sum(1 for c in cells if not c) * 2 <= len(cells)


def _table_texts(caption: str, html: str, footnote: str) -> list[str]:
    """整表 ≤ TABLE_MAX 一块；超长按行组切、每组重复表头行（首行须过准入判定）；空表返回 []。"""
    lines = _render_table(html)
    if not lines:
        return []
    prefix = f"{caption}\n" if caption else ""
    suffix = f"\n{footnote}" if footnote else ""
    whole = prefix + "\n".join(lines) + suffix
    if len(whole) <= TABLE_MAX or len(lines) <= 2:
        return [whole]
    if _looks_like_header(lines[0]):
        header, data = lines[0], lines[1:]
    else:
        header, data = "", lines  # 首行不像表头：不重复，只作普通数据行
    budget = TABLE_MAX - len(prefix) - len(header)
    groups: list[list[str]] = []
    group: list[str] = []
    group_len = 0
    for line in data:
        if group and group_len + len(line) > budget:
            groups.append(group)
            group, group_len = [], 0
        group.append(line)
        group_len += len(line) + 1
    if group:
        groups.append(group)
    parts = []
    for i, grp in enumerate(groups):
        text = prefix + (f"{header}\n" if header else "") + "\n".join(grp)
        if i == len(groups) - 1:
            text += suffix
        parts.append(text)
    return parts


def build_doc_chunks(
    items: list[dict[str, Any]],
    *,
    doc: dict[str, Any],
    company: str,
    sidecar: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """单文档纯函数构建：content_list 块流 → (chunk 行列表, 报告条目)。sidecar 键 = 图片文件名。"""
    doc_sha = str(doc["sha256"])
    rows: list[dict[str, Any]] = []
    levels: dict[int, str] = {}
    buf: list[str] = []
    buf_len = 0
    buf_page = 1
    stats = SanitizeStats()
    addr_flags: list[str] = []
    drops: dict[str, int] = {}
    counts = {"text": 0, "table": 0, "image": 0}
    titles = doclike_titles = tables_split = inline_tables = folded_contexts = 0
    oversize_units = 0

    def emit(kind: str, text: str, page: int) -> None:
        section = " / ".join(levels[k] for k in sorted(levels))
        seq = len(rows)
        full = (f"【{section}】\n" if section else "") + text
        rows.append({
            "chunk_id": hashlib.sha256(f"{doc_sha}:{seq}".encode()).hexdigest(),
            "doc_sha": doc_sha,
            "source_id": str(doc["source_id"]),
            "company": company,
            "doc_title": str(doc["doc_title"]),
            "source_type": str(doc["source_type"]),
            "source_tier": int(doc["source_tier"]),
            "published_at": doc.get("published_at"),
            "page": page,
            "seq": seq,
            "kind": kind,
            "section": section,
            "text": full,
            "text_hash": hashlib.sha256(full.encode()).hexdigest(),
        })
        counts[kind] += 1

    def flush() -> None:
        nonlocal buf, buf_len
        if buf:
            emit("text", "\n".join(buf), buf_page)
            buf, buf_len = [], 0

    def take_fold_context() -> str:
        """表前短缓冲折叠：≤ FOLD_MAX 取走作表块上下文，超过则正常冲洗，返回上下文文本。"""
        nonlocal buf, buf_len
        if buf and buf_len <= FOLD_MAX:
            context = "\n".join(buf)
            buf, buf_len = [], 0
            return context
        flush()
        return ""

    def add_unit(text: str, page: int) -> None:
        nonlocal buf_len, buf_page
        if buf and buf_len + len(text) > MAX_CHARS:
            flush()
        if not buf:
            buf_page = page
        buf.append(text)
        buf_len += len(text)
        if buf_len >= TARGET_CHARS:
            flush()

    for item in items:
        kind = str(item.get("type"))
        page = int(item.get("page_idx", 0)) + 1
        if kind in DROP_TYPES:
            drops[kind] = drops.get(kind, 0) + 1
        elif kind == "text":
            level = item.get("text_level")
            raw = str(item.get("text") or "")
            if level:
                flush()
                title = raw.strip()
                if _DOCLIKE_TITLE_RE.search(title.replace(" ", "")):
                    doclike_titles += 1  # 封面卷名与 doc_title 重复，不进面包屑
                    continue
                lv = int(level)
                for deeper in [k for k in levels if k >= lv]:
                    del levels[deeper]
                levels[lv] = title
                titles += 1
                continue
            clean, hit = sanitize_text(raw)
            stats.add(hit)
            addr_flags.extend(flag_address_lines(clean))
            clean = clean.strip()
            if not clean:
                drops["empty_text"] = drops.get("empty_text", 0) + 1
            elif len(clean) > MAX_CHARS:
                oversize_units += 1  # 哨兵：超长段出现即入账，兜底行为可观测
                for piece in _split_long_unit(clean):
                    add_unit(piece, page)
            else:
                add_unit(clean, page)
        elif kind == "table":
            html, hit = sanitize_text(str(item.get("table_body") or ""))
            stats.add(hit)
            parts = _table_texts(
                _join_caption(item.get("table_caption")), html,
                _join_caption(item.get("table_footnote")),
            )
            if not parts:
                drops["empty_table"] = drops.get("empty_table", 0) + 1
            elif len(parts) == 1 and len(parts[0]) < TABLE_INLINE_MAX:
                add_unit(parts[0], page)
                inline_tables += 1
            else:
                context = take_fold_context()
                folded_contexts += bool(context)
                tables_split += len(parts) > 1
                for i, part in enumerate(parts):
                    text = f"{context}\n{part}" if context and i == 0 else part
                    emit("table", text, page)
        elif kind == "image":
            cap = " ".join(x for x in (
                _join_caption(item.get("image_caption")),
                _join_caption(item.get("image_footnote")),
            ) if x)
            desc = sidecar.get(Path(str(item.get("img_path") or "")).name)
            if desc:
                flush()
                emit("image", f"[图述] {cap}：{desc}" if cap else f"[图述] {desc}", page)
            elif cap:
                add_unit(f"[图] {cap}", page)
            else:
                drops["image_no_caption"] = drops.get("image_no_caption", 0) + 1
        else:
            drops[kind] = drops.get(kind, 0) + 1  # 计划外类型记账，绝不静默
    flush()

    report = {
        "source_id": str(doc["source_id"]),
        "company": company,
        "chunks": {**counts, "total": len(rows)},
        "dropped": dict(sorted(drops.items())),
        "titles": titles,
        "doclike_titles_skipped": doclike_titles,
        "tables_split": tables_split,
        "inline_tables": inline_tables,
        "folded_contexts": folded_contexts,
        "oversize_units": oversize_units,
        "sanitize_hits": {
            "id_number": stats.id_number, "mobile": stats.mobile,
            "landline": stats.landline, "email": stats.email,
        },
        "address_flag_lines": addr_flags,
        "text_chars": sum(len(r["text"]) for r in rows),
    }
    return rows, report


def _load_sidecar(path: Path) -> dict[str, dict[str, str]]:
    """旁挂图述（可选）：{source_id: {图片文件名: 描述}}；文件不存在返回空。"""
    if not path.exists():
        return {}
    out: dict[str, dict[str, str]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                name = Path(str(row["img_path"])).name
                out.setdefault(str(row["source_id"]), {})[name] = str(row["description"])
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="content_list → chunks.jsonl（v3 阶段 B）")
    parser.add_argument("--manifest", type=Path, default=Path("corpus/manifest.json"))
    parser.add_argument("--mineru-root", type=Path, default=Path("corpus/derived/mineru"))
    parser.add_argument("--out", type=Path, default=Path("corpus/derived/chunks.jsonl"))
    parser.add_argument("--vlm-captions", type=Path, default=Path("corpus/derived/vlm_captions.jsonl"))
    args = parser.parse_args(argv)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    docs = sorted(manifest["docs"], key=lambda d: str(d["source_id"]))
    if not docs:
        print("manifest.docs 为空：先完成语料归档")
        return 1
    sidecar_all = _load_sidecar(args.vlm_captions)

    all_rows: list[dict[str, Any]] = []
    reports: list[dict[str, Any]] = []
    for doc in docs:
        source_id = str(doc["source_id"])
        slug = source_id.split("-")[0]
        company = COMPANY_BY_SLUG.get(slug)
        if company is None:
            print(f"{source_id}: 未知公司前缀 {slug}（COMPANY_BY_SLUG 需补映射）")
            return 1
        hits = sorted((args.mineru_root / source_id).glob(f"*/{source_id}_content_list.json"))
        if not hits:
            print(f"{source_id}: 缺 content_list（先跑 scripts/corpus/mineru_convert.py）")
            return 1
        items = json.loads(hits[0].read_text(encoding="utf-8"))
        rows, report = build_doc_chunks(
            items, doc=doc, company=company, sidecar=sidecar_all.get(source_id, {}),
        )
        all_rows.extend(rows)
        reports.append(report)
        print(f"{source_id}: {report['chunks']['total']} 块 "
              f"(text {report['chunks']['text']} / table {report['chunks']['table']}"
              f" / image {report['chunks']['image']}) · 丢弃 {report['dropped']}")
    if not all_rows:
        print("零块产出：content_list 内容异常")
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    report_path = args.out.parent / "build_report.json"
    report_path.write_text(
        json.dumps({"docs": reports}, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    total_chars = sum(r["text_chars"] for r in reports)
    est_tokens = int(total_chars / 1.33)  # v1 实测中文财报 ≈1.33 字符/token
    print(f"共 {len(all_rows)} 块 → {args.out}\n报告 → {report_path}\n"
          f"总字符 {total_chars:,} ≈ {est_tokens:,} token · "
          f"embedding 报价 ≈ ¥{est_tokens / 1000 * 0.0005:.2f}（text-embedding-v4）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
