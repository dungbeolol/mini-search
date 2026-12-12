import time

from .llm import ExtractiveLLM, get_llm


def ask(retriever, question: str, k: int = 4, mode: str = "hybrid", llm=None, sensitive=frozenset()) -> dict:
    """`sensitive`: names of documents that must not leave this machine. If any retrieved passage comes from one,
    a remote LLM is replaced by the offline extractive answer."""
    llm = llm or get_llm()
    t0 = time.perf_counter()
    hits = retriever.search(question, k, mode)
    t_ret = (time.perf_counter() - t0) * 1000
    blocked = sorted({h.chunk.doc for h in hits if h.chunk.doc in sensitive}) if getattr(llm, "remote", False) else []
    if blocked:
        llm = ExtractiveLLM()
    answer = llm.answer(question, hits) if hits else "Không tìm thấy tài liệu liên quan."
    return {
        "answer": answer,
        "llm": llm.name,
        "remote": bool(hits) and bool(getattr(llm, "remote", False)),     # True = content was sent to Google
        "sensitive_docs": blocked,
        "llm_error": getattr(llm, "last_error", None),
        "retrieval_ms": round(t_ret, 3),
        "sources": [{"n": i, "doc": h.chunk.doc, "score": round(h.score, 4), "text": h.chunk.text}
                    for i, h in enumerate(hits, 1)],
    }
