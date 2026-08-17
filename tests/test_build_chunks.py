"""阶段 B 纯函数单测：content_list 块流 → chunks 的分发/聚合/表格/图片/脱敏/确定性规则。"""

import hashlib
from typing import Any

from scripts.corpus.build_chunks import (
    MAX_CHARS,
    TABLE_MAX,
    TARGET_CHARS,
    _render_table,
    _split_long_unit,
    build_doc_chunks,
)

DOC = {
    "source_id": "lpz-test",
    "sha256": "f" * 64,
    "doc_title": "良品铺子测试文档",
    "source_type": "annual_report",
    "source_tier": "1",
    "published_at": "2024-01-01",
}


def _text(s: str, page: int = 0, level: int | None = None) -> dict[str, Any]:
    item: dict[str, Any] = {"type": "text", "text": s, "page_idx": page}
    if level:
        item["text_level"] = level
    return item


def _table(html: str, page: int = 0, caption: list[str] | None = None,
           foot: list[str] | None = None) -> dict[str, Any]:
    return {"type": "table", "table_body": html, "page_idx": page,
            "table_caption": caption or [], "table_footnote": foot or []}


def _image(page: int = 0, caption: list[str] | None = None,
           path: str = "images/abc.jpg") -> dict[str, Any]:
    return {"type": "image", "image_caption": caption or [], "image_footnote": [],
            "img_path": path, "page_idx": page}


def build(items: list[dict[str, Any]], sidecar: dict[str, str] | None = None):
    return build_doc_chunks(items, doc=DOC, company="良品铺子", sidecar=sidecar or {})


def test_drop_types_counted_and_no_chunks() -> None:
    rows, report = build([
        {"type": "header", "text": "页眉", "page_idx": 0},
        {"type": "footer", "text": "页脚", "page_idx": 0},
        {"type": "page_number", "text": "3", "page_idx": 0},
        {"type": "unknown_kind", "page_idx": 0},
    ])
    assert rows == []
    assert report["dropped"] == {"footer": 1, "header": 1, "page_number": 1, "unknown_kind": 1}


def test_title_breadcrumb_multilevel_and_replacement() -> None:
    rows, report = build([
        _text("第三节 管理层讨论", level=1),
        _text("一、主营业务", level=2),
        _text("正文甲" * 300),
        _text("第四节 公司治理", level=1),
        _text("正文乙" * 300),
    ])
    assert report["titles"] == 3
    assert rows[0]["section"] == "第三节 管理层讨论 / 一、主营业务"
    assert rows[0]["text"].startswith("【第三节 管理层讨论 / 一、主营业务】\n")
    assert rows[1]["section"] == "第四节 公司治理"  # 新一级标题清除更深层级


def test_doclike_cover_title_skipped_from_breadcrumb() -> None:
    rows, report = build([
        _text("良品铺子股份有限公司2024 年年度报告", level=1),
        _text("(一) 主要会计数据", level=2),
        _text("正文" * 500),
    ])
    assert report["doclike_titles_skipped"] == 1
    assert rows[0]["section"] == "(一) 主要会计数据"  # 卷名不占面包屑


def test_text_aggregation_target_and_max() -> None:
    rows, _ = build([_text("甲" * 300, page=1), _text("乙" * 300, page=2), _text("丙" * 300, page=3)])
    assert len(rows) == 1  # 900 ≥ 800 目标即冲洗，三段合一块
    assert rows[0]["page"] == 2  # page_idx 1 → 页 2（首个入缓冲单元的页）
    assert TARGET_CHARS <= len(rows[0]["text"]) - rows[0]["text"].count("\n") <= MAX_CHARS

    rows, _ = build([_text("甲" * 700), _text("乙" * 600)])
    assert len(rows) == 2  # 700+600 超上限 1200，先冲洗再入
    assert rows[0]["seq"] == 0
    assert rows[1]["seq"] == 1


def test_oversize_paragraph_split_at_sentence_boundary() -> None:
    para = ("甲" * 500 + "。" + "乙" * 400 + "。" + "丙" * 600 + "。")  # 1503 字超长段
    pieces = _split_long_unit(para)
    assert "".join(pieces) == para  # 零字符损失
    assert all(len(p) <= MAX_CHARS for p in pieces)
    assert pieces[0].endswith("。")  # 切点落在句末标点之后

    rows, report = build([_text(para)])
    assert report["oversize_units"] == 1  # 哨兵入账
    assert all(len(r["text"]) <= MAX_CHARS + 1 for r in rows)  # 块长受控（+1 为单元间换行）


def test_oversize_paragraph_hard_cut_without_sentence_ends() -> None:
    para = "长" * 2500  # 无任何句末标点
    pieces = _split_long_unit(para)
    assert [len(p) for p in pieces] == [MAX_CHARS, MAX_CHARS, 2500 - 2 * MAX_CHARS]
    assert "".join(pieces) == para

    _, report = build([_text("短段落不触发哨兵" * 10)])
    assert report["oversize_units"] == 0


def test_chunk_id_formula_and_schema_contract() -> None:
    rows, _ = build([_text("正文" * 500)])
    row = rows[0]
    assert row["chunk_id"] == hashlib.sha256(f"{DOC['sha256']}:0".encode()).hexdigest()
    assert row["text_hash"] == hashlib.sha256(row["text"].encode()).hexdigest()
    assert row["company"] == "良品铺子"
    assert row["source_tier"] == 1
    # search.py Evidence 依赖的键 + 契约新增键全部在场
    for key in ("source_id", "doc_title", "page", "text", "company",
                "kind", "seq", "section", "doc_sha", "text_hash"):
        assert key in row


def test_render_table_strips_tags_fixes_numbers_keeps_spans_content() -> None:
    html = ("<table><tr><td rowspan=1 colspan=1>项目</td><td rowspan=1 colspan=12>本期</td></tr>"
            "<tr><td>净资产</td><td>2,243,055, 222.59</td></tr>"
            "<tr><td></td><td></td></tr></table>")
    assert _render_table(html) == ["项目 | 本期", "净资产 | 2,243,055,222.59"]  # 全空行丢弃
    assert _render_table("<p>无行表格</p>") == ["无行表格"]  # 无 <tr> 退化为剥标签整段


def test_small_table_inlined_into_text_flow() -> None:
    rows, report = build([
        _text("上表如下"),
        _table("<table><tr><td>营收</td><td>71.6亿</td></tr></table>"),
        _text("下文继续" * 300),
    ])
    assert report["inline_tables"] == 1
    assert report["chunks"]["table"] == 0
    assert "营收 | 71.6亿" in rows[0]["text"]  # 小表与上下文同块


def test_pre_table_short_context_folds_into_table_chunk() -> None:
    big = "<table><tr><td>项目</td><td>金额</td></tr>" + "".join(
        f"<tr><td>科目{i}名称较长较长较长较长较长</td><td>{i}00,000.00</td></tr>" for i in range(30)
    ) + "</table>"
    rows, report = build([_text("单位：元"), _table(big)])
    assert report["folded_contexts"] == 1
    assert report["chunks"]["text"] == 0  # 短前导没有挤成碎块
    assert rows[0]["kind"] == "table"
    assert rows[0]["text"].splitlines()[0] == "单位：元"

    rows, report = build([_text("长前导" * 200), _table(big)])  # 600 字 > FOLD_MAX → 正常冲洗
    assert report["folded_contexts"] == 0
    assert rows[0]["kind"] == "text"
    assert rows[1]["kind"] == "table"


def test_big_table_split_repeats_header_footnote_on_last() -> None:
    header = "<tr><td>项目</td><td>本期</td></tr>"
    row_tpl = "<tr><td>科目{i}很长很长很长很长很长很长很长很长很长很长</td><td>{i}00,000.00</td></tr>"
    body = "<table>" + header + "".join(row_tpl.format(i=i) for i in range(80)) + "</table>"
    rows, report = build([_table(body, caption=["合并利润表"], foot=["注：单位为元"])])
    assert report["tables_split"] == 1
    assert len(rows) >= 2
    for row in rows:
        assert row["kind"] == "table"
        assert len(row["text"]) <= TABLE_MAX + 200  # 面包屑/上下文富余
        body_lines = row["text"].split("\n")
        assert body_lines[0] == "合并利润表"  # 每片带表题（本例无面包屑）
        assert body_lines[1] == "项目 | 本期"  # 每片重复表头行
    assert "注：单位为元" in rows[-1]["text"]
    assert all("注：单位为元" not in r["text"] for r in rows[:-1])


def test_pseudo_header_not_repeated_in_split() -> None:
    junk = "<tr>" + "<td></td>" * 9 + "<td>万。2023年二季度执行回款37.5万续行内容</td></tr>"
    data = "".join(
        f"<tr><td>原告{i}公司名称很长很长很长很长</td><td>被告{i}公司名称也很长很长很长</td>"
        f"<td>{i}</td><td>租赁合同纠纷及很长很长的案件进展描述文字内容</td></tr>"
        for i in range(40)
    )
    rows, report = build([_table("<table>" + junk + data + "</table>")])
    assert report["tables_split"] == 1
    assert len(rows) >= 2
    hits = sum(1 for r in rows if "万。2023年二季度执行回款" in r["text"])
    assert hits == 1  # 空胞过半的续行只作首片数据行，不被逐片当表头重复


def test_image_rules_caption_flow_and_sidecar_standalone() -> None:
    rows, report = build([_image()])  # 无题无图述 → 丢弃
    assert rows == []
    assert report["dropped"] == {"image_no_caption": 1}

    rows, _ = build([_image(caption=["2023年物流仓网布局"]), _text("正文" * 500)])
    assert "[图] 2023年物流仓网布局" in rows[0]["text"]  # 图题随文入流

    rows, report = build([_image(caption=["布局图"])], sidecar={"abc.jpg": "地图显示华中华东仓网"})
    assert report["chunks"]["image"] == 1
    assert rows[0]["kind"] == "image"
    assert rows[0]["text"] == "[图述] 布局图：地图显示华中华东仓网"


def test_sanitize_applied_to_text_and_tables() -> None:
    rows, report = build([
        _text("联系电话 13912345678 请勿外传" + "补" * 800),
        _table("<table><tr><td>邮箱</td><td>ir@example.com</td></tr></table>", caption=["联系方式" * 40]),
    ])
    assert report["sanitize_hits"]["mobile"] == 1
    assert report["sanitize_hits"]["email"] == 1
    assert all("13912345678" not in r["text"] and "ir@example.com" not in r["text"] for r in rows)
    assert any("［已脱敏］" in r["text"] for r in rows)


def test_deterministic_same_input_same_output() -> None:
    items = [
        _text("第一节", level=1),
        _text("正文" * 500, page=3),
        _table("<table><tr><td>k</td><td>v</td></tr></table>", page=4),
        _image(caption=["图题"], page=5),
    ]
    assert build(items) == build(items)
