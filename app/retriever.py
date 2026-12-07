"""Chunking + BM25/TF-IDF + vector search + hybrid fusion (RRF) + optional second-stage reranking."""
import threading
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .chunker import Chunk, split_words
from .embeddings import get_embedder
from .inverted_index import InvertedIndex
from .rerank import get_reranker

BASE_MODES = ("bm25", "tfidf", "vector", "hybrid")
MODES = BASE_MODES + ("hybrid+rerank",)


@dataclass
class Hit:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(self, embedder=None, chunk_size: int = 60, overlap: int = 15, reranker=None, fold: bool = False):
        self.embedder = embedder or get_embedder()
        self._reranker = reranker
        self.chunk_size, self.overlap = chunk_size, overlap
        self.fold = fold
        self.docs: dict[str, str] = {}
        self._lock = threading.RLock()
        self._reset()

    @property
    def reranker(self):
        with self._lock:
            if self._reranker is None:
                self._reranker = get_reranker()
            return self._reranker

    def _reset(self):
        self.chunks: list[Chunk] = []
        self.inv = InvertedIndex(fold=self.fold)
        self.vecs = np.zeros((0, 1), dtype=np.float32)

    def _index_many(self, pairs):
        new = []
        for name, text in pairs:
            for p in split_words(text, self.chunk_size, self.overlap):
                new.append(Chunk(len(self.chunks) + len(new), name, p))
        if not new:
            return
        for c in new:
            self.inv.add(c.id, c.text)
        v = np.vstack([self.embedder.embed([c.text for c in new[i:i + 256]]) for i in range(0, len(new), 256)])
        self.vecs = v if self.vecs.shape[0] == 0 else np.vstack([self.vecs, v])
        self.chunks.extend(new)

    def set_fold(self, fold: bool):
        with self._lock:
            if fold != self.fold:
                self.fold = fold
                self._reset()
                self._index_many(self.docs.items())

    def sync(self, docs: dict, fold: bool | None = None):
        """Make the index match `docs` (rebuilds only if they or `fold` changed)."""
        with self._lock:
            fold_changed = fold is not None and fold != self.fold
            if fold_changed:
                self.fold = fold
            if docs != self.docs or fold_changed:
                self._reset()
                self.docs = dict(docs)
                self._index_many(self.docs.items())

    def add_documents(self, items: dict):
        with self._lock:
            if any(n in self.docs for n in items):      # replacing documents needs a rebuild
                self.docs.update(items)
                self._reset()
                self._index_many(self.docs.items())
            else:
                self.docs.update(items)
                self._index_many(items.items())

    def add_document(self, name: str, text: str):
        self.add_documents({name: text})

    def remove_document(self, name: str):
        with self._lock:
            self.docs.pop(name, None)
            self._reset()
            self._index_many(self.docs.items())

    def _vector(self, query: str, k: int):
        if not len(self.chunks) or k <= 0:
            return []
        sims = self.vecs @ self.embedder.embed([query])[0]
        top = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in top if sims[i] > 0]

    def search(self, query: str, k: int = 5, mode: str = "hybrid") -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if k <= 0:
            return []
        with self._lock:
            if mode.endswith("+rerank"):
                pool = self.search(query, max(k * 4, 20), mode[:-len("+rerank")])
                return self.reranker.rerank(query, pool)[:k]
            pool = max(k * 4, 20)
            if mode in ("bm25", "tfidf"):
                ranked = self.inv.search(query, pool, mode)
            elif mode == "vector":
                ranked = self._vector(query, pool)
            else:
                fused = defaultdict(float)
                for lst in (self.inv.search(query, pool, "bm25"), self._vector(query, pool)):
                    for rank, (cid, _) in enumerate(lst):
                        fused[cid] += 1.0 / (60 + rank + 1)   # Reciprocal Rank Fusion
                ranked = sorted(fused.items(), key=lambda x: -x[1])
            return [Hit(self.chunks[cid], s) for cid, s in ranked[:k]]
