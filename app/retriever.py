"""Chunking + xếp hạng từ vựng (BM25 / TF-IDF) ở mức đoạn văn.
Tuần 3 sẽ thêm vector search, hybrid (RRF) và reranker vào chính lớp này."""
from dataclasses import dataclass

from .chunker import Chunk, split_words
from .inverted_index import InvertedIndex

MODES = ("bm25", "tfidf")


@dataclass
class Hit:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(self, chunk_size: int = 60, overlap: int = 15):
        self.chunk_size, self.overlap = chunk_size, overlap
        self.docs: dict[str, str] = {}
        self._reset()

    def _reset(self):
        self.chunks: list[Chunk] = []
        self.inv = InvertedIndex()

    def _index_many(self, pairs):
        new = []
        for name, text in pairs:
            for p in split_words(text, self.chunk_size, self.overlap):
                new.append(Chunk(len(self.chunks) + len(new), name, p))
        for c in new:
            self.inv.add(c.id, c.text)
        self.chunks.extend(new)

    def sync(self, docs: dict):
        """Làm cho chỉ mục khớp với `docs` (chỉ dựng lại khi tài liệu thay đổi)."""
        if docs != self.docs:
            self._reset()
            self.docs = dict(docs)
            self._index_many(self.docs.items())

    def add_documents(self, items: dict):
        if any(n in self.docs for n in items):      # ghi đè tài liệu cần dựng lại chỉ mục
            self.docs.update(items)
            self._reset()
            self._index_many(self.docs.items())
        else:
            self.docs.update(items)
            self._index_many(items.items())

    def add_document(self, name: str, text: str):
        self.add_documents({name: text})

    def remove_document(self, name: str):
        self.docs.pop(name, None)
        self._reset()
        self._index_many(self.docs.items())

    def search(self, query: str, k: int = 5, mode: str = "bm25") -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        ranked = self.inv.search(query, k, mode)
        return [Hit(self.chunks[cid], s) for cid, s in ranked]
