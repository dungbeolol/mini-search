import time

from .llm import get_llm


def ask(retriever, question: str, k: int = 4, mode: str = "hybrid", llm=None) -> dict:
    llm = llm or get_llm()
    t0 = time.perf_counter()
    hits = retriever.search(question, k, mode)
    t_ret = (time.perf_counter() - t0) * 1000
    answer = llm.answer(question, hits) if hits else "Không tìm thấy tài liệu liên quan."
    return {
        "answer": answer,
        "llm": llm.name,
        "llm_error": getattr(llm, "last_error", None),
        "retrieval_ms": round(t_ret, 3),
        "sources": [{"n": i, "doc": h.chunk.doc, "score": round(h.score, 4), "text": h.chunk.text}
                    for i, h in enumerate(hits, 1)],
    }
