"""S1 关键词检索单测：跑在封版语料上（corpus/derived 不入 git，缺失即跳过并给出恢复口径）。"""

import pytest

from argus.search import DEFAULT_CHUNKS_PATH, CorpusIndex

pytestmark = pytest.mark.skipif(
    not DEFAULT_CHUNKS_PATH.exists(),
    reason="封版语料未就位：按 reports/m0_corpus_manifest.md 复现命令恢复 corpus/derived",
)


@pytest.fixture(scope="module")
def index() -> CorpusIndex:
    return CorpusIndex.load()


def test_search_filters_by_company_and_ranks(index: CorpusIndex) -> None:
    hits = index.search("营收 净利润 增长", company="良品铺子", k=5)
    assert hits
    assert len(hits) <= 5
    assert all("良品铺子" in h["text"] or "良品铺子" in h["doc_title"] for h in hits)
    scores = [h["score"] for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_search_many_dedupes_and_caps(index: CorpusIndex) -> None:
    hits = index.search_many(
        ["良品铺子 营收 门店", "良品铺子 营收 门店", "良品铺子 食品安全"],
        company="良品铺子",
        k_total=6,
    )
    assert hits
    assert len(hits) <= 6
    keys = [(h["source_id"], h["text"]) for h in hits]
    assert len(keys) == len(set(keys))


def test_search_unknown_company_returns_empty(index: CorpusIndex) -> None:
    assert index.search("营收 利润", company="不存在的公司", k=3) == []


def test_search_deterministic(index: CorpusIndex) -> None:
    twice = [
        index.search_many(["良品铺子 配料表 举报", "良品铺子 市监局"], company="良品铺子")
        for _ in range(2)
    ]
    assert twice[0] == twice[1]
