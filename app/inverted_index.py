"""Inverted index from scratch (dict = hash map) with TF-IDF and BM25 scoring."""
import math
from collections import Counter, defaultdict

from .tokenizer import tokenize


class InvertedIndex:
    def __init__(self, fold: bool = False):
        self.fold = fold
        self.postings: dict[str, dict[int, int]] = defaultdict(dict)  # term -> {chunk_id: tf}
        self.doc_len: dict[int, int] = {}
        self._norms = None

    @property
    def n(self) -> int:
        return len(self.doc_len)

    def add(self, cid: int, text: str) -> None:
        if cid in self.doc_len:
            for post in self.postings.values():
                post.pop(cid, None)
        terms = tokenize(text, self.fold)
        self.doc_len[cid] = len(terms)
        for t in terms:
            self.postings[t][cid] = self.postings[t].get(cid, 0) + 1
        self._norms = None

    def idf(self, term: str, method: str = "bm25") -> float:
        if method not in ("bm25", "tfidf"):
            raise ValueError(f"method must be 'bm25' or 'tfidf', got {method!r}")
        df = len(self.postings.get(term, ()))
        if df == 0:
            return 0.0
        if method == "bm25":
            return math.log(1 + (self.n - df + 0.5) / (df + 0.5))
        return math.log(1 + self.n / df)

    def _compute_norms(self) -> None:
        sq = defaultdict(float)
        for term, post in self.postings.items():
            idf = self.idf(term, "tfidf")
            for cid, tf in post.items():
                sq[cid] += ((1 + math.log(tf)) * idf) ** 2
        self._norms = {c: math.sqrt(v) or 1.0 for c, v in sq.items()}

    def search(self, query: str, k: int = 10, method: str = "bm25", k1: float = 1.5, b: float = 0.75):
        if method not in ("bm25", "tfidf"):
            raise ValueError(f"method must be 'bm25' or 'tfidf', got {method!r}")
        if k <= 0:
            return []
        q = Counter(tokenize(query, self.fold))
        scores: dict[int, float] = defaultdict(float)
        avgdl = (sum(self.doc_len.values()) / self.n) if self.n else 1.0
        if method == "tfidf" and self._norms is None:
            self._compute_norms()
        for term, qc in q.items():
            idf = self.idf(term, method)
            for cid, tf in self.postings.get(term, {}).items():
                if method == "bm25":
                    scores[cid] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * self.doc_len[cid] / (avgdl or 1)))
                else:
                    scores[cid] += (1 + math.log(tf)) * idf * (1 + math.log(qc)) * idf
        if method == "tfidf":
            for cid in scores:
                scores[cid] /= self._norms[cid]
        return sorted(scores.items(), key=lambda x: -x[1])[:k]
