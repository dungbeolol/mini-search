"""Pluggable embedders. Default is offline feature hashing (lexical + char n-grams, NOT truly semantic);
set EMBEDDER=st to use sentence-transformers for real semantic vectors."""
import os
import zlib

import numpy as np

from .tokenizer import tokenize


class HashingEmbedder:
    def __init__(self, dim: int = 1024):
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            toks = tokenize(text, fold=True)
            feats = toks + [f"#{t[i:i + 3]}" for t in toks for i in range(max(1, len(t) - 2))]
            for f in feats:
                h = zlib.crc32(f.encode())
                out[row, h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
            n = np.linalg.norm(out[row])
            if n:
                out[row] /= n
        return out


class SentenceTransformerEmbedder:
    def __init__(self, name: str = "paraphrase-multilingual-MiniLM-L12-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(name)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)


def get_embedder():
    return SentenceTransformerEmbedder() if os.getenv("EMBEDDER") == "st" else HashingEmbedder()
