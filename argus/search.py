"""S1 语料关键词检索：chunks.jsonl 内存索引 + 子串计数打分（不自研倒排/向量，S2 再升级）。

打分口径【实现细则】：先按公司名硬过滤（doc_title 或正文含公司名，本语料 23 份文档
标题均含公司名，见 reports/m0_corpus_manifest.md），再对查询词组逐词计
min(出现次数, 5) × len(词) 求和——长词更特异权重更高，计数封顶防年报重复段刷分。
排序确定性：(-score, 语料行序)，同分按封版语料顺序，两次检索字节级同结果。
"""

import json
from pathlib import Path
from typing import TypedDict

from argus.core.types import ArgusError

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHUNKS_PATH = _REPO_ROOT / "corpus" / "derived" / "chunks.jsonl"

_COUNT_CAP = 5  # 单词条计分封顶：年报模板段高频重复不该无限刷分


class Evidence(TypedDict):
    """进 LangGraph 状态的证据条目：纯 dict，checkpointer 序列化零风险。"""

    source_id: str
    doc_title: str
    page: int | None
    text: str
    score: int


class CorpusIndex:
    def __init__(self, chunks: list[dict[str, object]]) -> None:
        if not chunks:
            raise ArgusError("语料为空：chunks.jsonl 未就位或内容为空")
        self._chunks = chunks

    @classmethod
    def load(cls, path: Path = DEFAULT_CHUNKS_PATH) -> CorpusIndex:
        if not path.exists():
            raise ArgusError(f"缺语料文件：{path}（corpus/derived 不入 git，按 manifest 恢复）")
        with path.open(encoding="utf-8") as f:
            return cls([json.loads(line) for line in f if line.strip()])

    def search(self, query: str, *, company: str, k: int = 5) -> list[Evidence]:
        """单查询词组检索：词组按空白切词，对公司名过滤后的 chunk 计分取 top-k。"""
        terms = [t for t in query.split() if t]
        if not terms:
            return []
        scored: list[tuple[int, int, Evidence]] = []
        for pos, chunk in enumerate(self._chunks):
            text = str(chunk["text"])
            title = str(chunk["doc_title"])
            if company not in text and company not in title:
                continue
            score = sum(min(text.count(t), _COUNT_CAP) * len(t) for t in terms)
            if score <= 0:
                continue
            page = chunk.get("page")
            scored.append(
                (
                    score,
                    pos,
                    Evidence(
                        source_id=str(chunk["source_id"]),
                        doc_title=title,
                        page=int(page) if isinstance(page, int) else None,
                        text=text,
                        score=score,
                    ),
                )
            )
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [ev for _, _, ev in scored[:k]]

    def search_many(self, queries: list[str], *, company: str, k_total: int = 8) -> list[Evidence]:
        """多查询合并：逐查询取 top-k_total，按 (source_id, text) 去重保留最高分，再全局截断。"""
        best: dict[tuple[str, str], tuple[int, int, Evidence]] = {}
        for qi, query in enumerate(queries):
            for rank, ev in enumerate(self.search(query, company=company, k=k_total)):
                key = (ev["source_id"], ev["text"])
                order = qi * k_total + rank  # 首次命中的稳定序：同分去重后排序仍确定
                kept = best.get(key)
                if kept is None or ev["score"] > kept[0]:
                    best[key] = (ev["score"], kept[1] if kept else order, ev)
        merged = sorted(best.values(), key=lambda item: (-item[0], item[1]))
        return [ev for _, _, ev in merged[:k_total]]
