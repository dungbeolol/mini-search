import json
import threading
import time

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agent import run_agent
from .chunker import split_words
from .embeddings import get_embedder
from .evaluation import ROOT, evaluate
from .ingest import MAX_FILE_BYTES, ingest
from .llm import gemini_available, gemini_model
from .privacy import looks_sensitive
from .rag import ask
from .rerank import get_reranker
from .retriever import MODES, Retriever
from .sessions import IDLE_TTL, Session, SessionStore
from .tokenizer import tokenize

app = FastAPI(title="Mini Search Engine")

SAMPLE_DOCS = {p.name: p.read_text(encoding="utf-8") for p in sorted((ROOT / "data" / "sample").glob("*.txt"))}
SESSIONS = SessionStore(SAMPLE_DOCS)          # one private workspace per browser (cookie "sid")
COOKIE = "sid"


def workspace(request: Request, response: Response) -> Session:
    sid, s, created = SESSIONS.acquire(request.cookies.get(COOKIE))
    if created:
        response.set_cookie(COOKIE, sid, httponly=True, samesite="lax", max_age=IDLE_TTL)
    return s


# Embedding model and reranker are heavy, so they are shared by all sessions and created on first use.
_shared: dict = {}
_shared_lock = threading.Lock()


class _SharedReranker:
    def rerank(self, query, pool):
        with _shared_lock:
            if "rr" not in _shared:
                _shared["rr"] = get_reranker()
            rr = _shared["rr"]
        return rr.rerank(query, pool)


def get_retriever(s: Session) -> Retriever:
    """Advanced engine for one session (BM25/vector/hybrid/rerank/RAG/agent). The main page never calls this."""
    with s.lock:
        if s.retriever is None:
            with _shared_lock:
                if "emb" not in _shared:
                    _shared["emb"] = get_embedder()
                emb = _shared["emb"]
            s.retriever = Retriever(emb, reranker=_SharedReranker(), fold=s.engine.fold)
        s.retriever.sync(s.engine.docs, fold=s.engine.fold)
        return s.retriever


class Question(BaseModel):
    question: str
    k: int = Field(4, ge=1, le=50)
    mode: str = "hybrid"


class Settings(BaseModel):
    fold: bool


def _check(mode: str):
    if mode not in MODES:
        raise HTTPException(400, f"mode must be one of {MODES}")


def _docs(s: Session):
    return [{"name": n, "words": len(t.split()), "chunks": len(split_words(t)), "sensitive": n in s.sensitive}
            for n, t in s.engine.docs.items()]


@app.get("/healthz")
def healthz():
    return {"ok": True}          # no session is created, so container health checks do not use up workspaces


# ---------- documents ----------
@app.get("/api/documents")
def documents(s: Session = Depends(workspace)):
    with s.lock:
        return _docs(s)


@app.post("/api/documents")
async def upload(files: list[UploadFile], s: Session = Depends(workspace)):
    """Every file gets a verdict in `report` (added / replaced / warning / skipped + reason)."""
    batch = []
    for f in files:
        raw = await f.read(MAX_FILE_BYTES + 1)
        batch.append((f.filename or "", None if len(raw) > MAX_FILE_BYTES else raw))
    with s.lock:
        before = set(s.engine.docs)
        accepted, report = ingest(batch, s.engine.docs)
        if accepted:
            s.engine.add_documents(accepted)
        for n in accepted:                      # new file whose name hints at sensitive content: flag it automatically
            if n not in before and looks_sensitive(n):
                s.sensitive.add(n)
                report.append({"name": n, "status": "warning",
                               "message": "tên tệp gợi ý tài liệu nhạy cảm: đã tự đánh dấu 🔒, sẽ không gửi tới Gemini"})
        return {"documents": _docs(s), "report": report}


@app.delete("/api/documents/{name}")
def delete(name: str, s: Session = Depends(workspace)):
    with s.lock:
        s.engine.remove(name)
        s.sensitive.discard(name)
        return _docs(s)


@app.delete("/api/documents")
def delete_all(s: Session = Depends(workspace)):
    with s.lock:
        s.engine.clear()
        s.sensitive.clear()
        return _docs(s)


class SensitiveFlag(BaseModel):
    sensitive: bool


@app.put("/api/documents/{name}/sensitive")
def mark_sensitive(name: str, body: SensitiveFlag, s: Session = Depends(workspace)):
    """Documents marked sensitive are never sent to Gemini (RAG falls back to the offline answer, the agent is kept offline)."""
    with s.lock:
        if name not in s.engine.docs:
            raise HTTPException(404, "không có tài liệu này")
        (s.sensitive.add if body.sensitive else s.sensitive.discard)(name)
        return _docs(s)


@app.get("/api/llm")
def llm_info():
    """Tells the UI whether RAG / agent currently call Gemini (so it can show the privacy notice)."""
    on = gemini_available()
    return {"remote": on, "model": gemini_model() if on else None}


# ---------- settings ----------
@app.get("/api/settings")
def get_settings(s: Session = Depends(workspace)):
    with s.lock:
        return {"fold": s.engine.fold}


@app.put("/api/settings")
def put_settings(body: Settings, s: Session = Depends(workspace)):
    """fold=true makes the main search accent-insensitive ("chi muc nguoc" finds "chỉ mục ngược")."""
    with s.lock:
        s.engine.set_fold(body.fold)
        return {"fold": s.engine.fold}


# ---------- search ----------
@app.get("/api/search")
def search(q: str, mode: str = "tfidf", k: int = Query(10, ge=1, le=100), s: Session = Depends(workspace)):
    """Document-level results. tfidf/bm25 use only the inverted index; other modes use the advanced
    retriever and are grouped by document (best chunk per document)."""
    _check(mode)
    t0 = time.perf_counter()
    if mode in ("tfidf", "bm25"):
        with s.lock:
            out = s.engine.search(q, k, mode)
    else:
        with s.lock:
            fold = s.engine.fold
            hits = get_retriever(s).search(q, k * 5, mode)
        seen = {}
        for h in hits:
            seen.setdefault(h.chunk.doc, {"doc": h.chunk.doc, "score": round(h.score, 4), "matches": None,
                                          "terms": [], "snippet": [[h.chunk.text, False]]})
        terms = list(dict.fromkeys(tokenize(q, fold)))
        out = {"terms": terms, "results": list(seen.values())[:k]}
    return {"mode": mode, "time_ms": round((time.perf_counter() - t0) * 1000, 3), **out}


@app.get("/api/search/chunks")
def search_chunks(q: str, mode: str = "hybrid", k: int = Query(5, ge=1, le=100), s: Session = Depends(workspace)):
    """Chunk-level results (what the advanced page uses)."""
    _check(mode)
    t0 = time.perf_counter()
    with s.lock:
        hits = get_retriever(s).search(q, k, mode)
    ms = (time.perf_counter() - t0) * 1000
    return {"time_ms": round(ms, 3), "results": [{"doc": h.chunk.doc, "score": round(h.score, 4), "text": h.chunk.text} for h in hits]}


# ---------- advanced: RAG / agent / evaluation ----------
@app.post("/api/ask")
def ask_endpoint(body: Question, s: Session = Depends(workspace)):
    _check(body.mode)
    return ask(get_retriever(s), body.question, body.k, body.mode, sensitive=frozenset(s.sensitive))


@app.post("/api/agent")
def agent_endpoint(body: Question, s: Session = Depends(workspace)):
    return run_agent(body.question, get_retriever(s), frozenset(s.sensitive))


@app.get("/api/eval")
def eval_endpoint(s: Session = Depends(workspace)):
    cases = json.loads((ROOT / "data" / "eval.json").read_text(encoding="utf-8"))
    with s.lock:
        return evaluate(get_retriever(s), cases)


app.mount("/", StaticFiles(directory=ROOT / "static", html=True), name="static")
