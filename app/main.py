"""API: quản lý tài liệu, cài đặt, tìm kiếm TF-IDF/BM25 trên inverted index, tìm theo đoạn và đánh giá."""
import json
import time

from fastapi import Depends, FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .chunker import split_words
from .evaluation import ROOT, evaluate
from .ingest import MAX_FILE_BYTES, ingest
from .retriever import MODES, Retriever
from .sessions import IDLE_TTL, Session, SessionStore

app = FastAPI(title="Mini Search Engine")

SAMPLE_DOCS = {p.name: p.read_text(encoding="utf-8") for p in sorted((ROOT / "data" / "sample").glob("*.txt"))}
SESSIONS = SessionStore(SAMPLE_DOCS)          # mỗi trình duyệt một không gian riêng (cookie "sid")
COOKIE = "sid"


def workspace(request: Request, response: Response) -> Session:
    sid, s, created = SESSIONS.acquire(request.cookies.get(COOKIE))
    if created:
        response.set_cookie(COOKIE, sid, httponly=True, samesite="lax", max_age=IDLE_TTL)
    return s


def get_retriever(s: Session) -> Retriever:
    """Chỉ mục theo đoạn văn của một phiên. Trang chính (TF-IDF/BM25 theo tài liệu) không gọi hàm này."""
    with s.lock:
        if s.retriever is None:
            s.retriever = Retriever()
        s.retriever.sync(s.engine.docs)
        return s.retriever


class Settings(BaseModel):
    fold: bool


def _check(mode: str):
    if mode not in MODES:
        raise HTTPException(400, f"mode must be one of {MODES}")


def _docs(s: Session):
    return [{"name": n, "words": len(t.split()), "chunks": len(split_words(t))} for n, t in s.engine.docs.items()]


@app.get("/healthz")
def healthz():
    return {"ok": True}          # không tạo phiên nên health check không chiếm không gian làm việc


# ---------- tài liệu ----------
@app.get("/api/documents")
def documents(s: Session = Depends(workspace)):
    with s.lock:
        return _docs(s)


@app.post("/api/documents")
async def upload(files: list[UploadFile], s: Session = Depends(workspace)):
    """Mỗi tệp có một kết luận trong `report` (added / replaced / warning / skipped + lý do)."""
    batch = []
    for f in files:
        raw = await f.read(MAX_FILE_BYTES + 1)
        batch.append((f.filename or "", None if len(raw) > MAX_FILE_BYTES else raw))
    with s.lock:
        accepted, report = ingest(batch, s.engine.docs)
        if accepted:
            s.engine.add_documents(accepted)
        return {"documents": _docs(s), "report": report}


@app.delete("/api/documents/{name}")
def delete(name: str, s: Session = Depends(workspace)):
    with s.lock:
        s.engine.remove(name)
        return _docs(s)


@app.delete("/api/documents")
def delete_all(s: Session = Depends(workspace)):
    with s.lock:
        s.engine.clear()
        return _docs(s)


# ---------- cài đặt ----------
@app.get("/api/settings")
def get_settings(s: Session = Depends(workspace)):
    return {"fold": s.engine.fold}


@app.put("/api/settings")
def put_settings(body: Settings, s: Session = Depends(workspace)):
    """fold=true: tìm không phân biệt dấu ("chi muc nguoc" tìm được "chỉ mục ngược")."""
    with s.lock:
        s.engine.set_fold(body.fold)
        return {"fold": s.engine.fold}


# ---------- tìm kiếm ----------
@app.get("/api/search")
def search(q: str, mode: str = "tfidf", k: int = 10, s: Session = Depends(workspace)):
    """Kết quả theo tài liệu. `mode=tfidf` (mặc định) hoặc `bm25`, cả hai chỉ dùng inverted index.
    `time_ms` đo thời gian tìm trên server."""
    _check(mode)
    t0 = time.perf_counter()
    with s.lock:
        out = s.engine.search(q, k, mode)
    return {"mode": mode, "time_ms": round((time.perf_counter() - t0) * 1000, 3), **out}


@app.get("/api/search/chunks")
def search_chunks(q: str, mode: str = "bm25", k: int = 5, s: Session = Depends(workspace)):
    """Kết quả theo đoạn văn (60 từ, chồng lấp 15 từ)."""
    _check(mode)
    t0 = time.perf_counter()
    hits = get_retriever(s).search(q, k, mode)
    ms = (time.perf_counter() - t0) * 1000
    return {"time_ms": round(ms, 3), "results": [{"doc": h.chunk.doc, "score": round(h.score, 4), "text": h.chunk.text} for h in hits]}


# ---------- đánh giá truy xuất ----------
@app.get("/api/eval")
def eval_endpoint(s: Session = Depends(workspace)):
    """Recall@k, MRR, nDCG@k và độ trễ của từng chế độ trên data/eval.json (dùng tài liệu của phiên hiện tại)."""
    cases = json.loads((ROOT / "data" / "eval.json").read_text(encoding="utf-8"))
    return evaluate(get_retriever(s), cases)


app.mount("/", StaticFiles(directory=ROOT / "static", html=True), name="static")
