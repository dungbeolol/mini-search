"""Second-stage rerankers. CrossEncoderReranker (RERANKER=ce) reads query+passage jointly, so it is
more accurate but much slower than first-stage retrieval; LexicalReranker is an offline baseline."""
import os

from .tokenizer import tokenize


class LexicalReranker:
    """Query-term coverage plus proximity (smallest window that contains all matched terms)."""
    name = "lexical (offline)"

    def score(self, query: str, text: str) -> float:
        q = set(tokenize(query, True))
        toks = tokenize(text, True)
        matched = q & set(toks)
        if not q or not matched:
            return 0.0
        need, have, best, left = len(matched), {}, len(toks), 0
        for right, t in enumerate(toks):
            if t in matched:
                have[t] = have.get(t, 0) + 1
            while len(have) == need:
                best = min(best, right - left + 1)
                lt = toks[left]
                if lt in have:
                    have[lt] -= 1
                    if have[lt] == 0:
                        del have[lt]
                left += 1
        return len(matched) / len(q) + 0.5 * need / best

    def rerank(self, query, hits):
        from .retriever import Hit
        return sorted((Hit(h.chunk, self.score(query, h.chunk.text)) for h in hits), key=lambda h: -h.score)


class CrossEncoderReranker:
    def __init__(self, name=None):
        from sentence_transformers import CrossEncoder
        self.name = name or os.getenv("RERANK_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
        self.model = CrossEncoder(self.name)

    def rerank(self, query, hits):
        from .retriever import Hit
        if not hits:
            return []
        scores = self.model.predict([(query, h.chunk.text) for h in hits])
        return sorted((Hit(h.chunk, float(s)) for h, s in zip(hits, scores)), key=lambda h: -h.score)


def get_reranker():
    return CrossEncoderReranker() if os.getenv("RERANKER") == "ce" else LexicalReranker()
