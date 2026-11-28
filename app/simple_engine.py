"""The engine behind the main page: document-level inverted index (HashMap) + TF-IDF, nothing else.
This module never imports or calls embeddings, vector search or rerankers."""
import unicodedata

from .inverted_index import InvertedIndex
from .tokenizer import TOKEN_RE, normalize, tokenize


class MiniSearchEngine:
    def __init__(self, fold: bool = False):
        self.fold = fold                      # True = accent-insensitive search
        self.docs: dict[str, str] = {}        # file name -> text (single source of truth)
        self._reset()

    def _reset(self):
        self.index = InvertedIndex(fold=self.fold)
        self.names: dict[int, str] = {}       # doc id -> file name
        self._next = 0

    def _add(self, name: str, text: str):
        self.names[self._next] = name
        self.index.add(self._next, text)
        self._next += 1

    def _rebuild(self):
        self._reset()
        for name, text in self.docs.items():
            self._add(name, text)

    def set_fold(self, fold: bool):
        """Switch accent-insensitive search on/off (rebuilds the index, which is cheap at this scale)."""
        if fold != self.fold:
            self.fold = fold
            self._rebuild()

    def add_documents(self, items: dict):
        # Store text as NFC so character offsets used for highlighting match what the tokenizer sees.
        items = {n: unicodedata.normalize("NFC", t) for n, t in items.items()}
        replacing = any(n in self.docs for n in items)
        self.docs.update(items)
        if replacing:
            self._rebuild()
        else:
            for name, text in items.items():
                self._add(name, text)

    def remove(self, name: str):
        self.docs.pop(name, None)
        self._rebuild()

    def clear(self):
        self.docs.clear()
        self._reset()

    def _spans(self, text: str, qset: set):
        """Character spans of tokens whose *normalized* form is a query term (so 'NGƯỢC' matches 'ngược')."""
        return [(m.start(), m.end()) for m in TOKEN_RE.finditer(text) if normalize(m.group(), self.fold) in qset]

    @staticmethod
    def _snippet(text: str, spans, size: int = 280):
        """Preview as [[text, is_match], ...] so the client can render <mark> without trusting raw HTML."""
        if not spans:
            return [[text[:size] + ("…" if len(text) > size else ""), False]]
        s = max(0, spans[0][0] - 80)
        if s > 0:
            sp = text.find(" ", s)
            if 0 <= sp < spans[0][0]:
                s = sp + 1
        e = min(len(text), s + size)
        for a, b in spans:
            if a < e < b:
                e = b
        segs, pos = ([["… ", False]] if s > 0 else []), s
        for a, b in spans:
            if b <= s or a >= e:
                continue
            if a > pos:
                segs.append([text[pos:a], False])
            segs.append([text[a:b], True])
            pos = b
        if pos < e:
            segs.append([text[pos:e], False])
        if e < len(text):
            segs.append([" …", False])
        return segs

    def search(self, query: str, k: int = 10, method: str = "tfidf") -> dict:
        query = unicodedata.normalize("NFC", query)
        terms = list(dict.fromkeys(tokenize(query, self.fold)))
        qset, results = set(terms), []
        for cid, score in self.index.search(query, k, method):
            name = self.names[cid]
            text = self.docs[name]
            spans = self._spans(text, qset)
            results.append({
                "doc": name, "score": round(score, 4), "matches": len(spans),
                "terms": [[t, self.index.postings[t][cid]] for t in terms if cid in self.index.postings.get(t, {})],
                "snippet": self._snippet(text, spans),
            })
        return {"terms": terms, "results": results}
