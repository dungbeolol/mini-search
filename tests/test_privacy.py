import pytest
from fastapi.testclient import TestClient

from app import agent as agent_mod
from app import main, rag
from app.embeddings import HashingEmbedder
from app.evaluation import ROOT, load_dir
from app.llm import GeminiLLM
from app.privacy import looks_sensitive
from app.rag import ask
from app.retriever import Retriever

DOC = "giao-thong-an-toan-duong-bo.txt"
Q = "uống rượu bia khi lái xe"


class Resp:
    text = "Trả lời từ Gemini [1]."


class FakeClient:
    def __init__(self):
        self.calls = []
        self.models = self

    def generate_content(self, **kw):
        self.calls.append(kw)
        return Resp()


@pytest.fixture(scope="module")
def r():
    r = Retriever(HashingEmbedder())
    load_dir(r, ROOT / "data" / "sample")
    return r


def test_name_hints():
    assert looks_sensitive("Báo cáo bí mật.txt") and looks_sensitive("bang-luong_noi-bo.txt")
    assert looks_sensitive("my-PASSWORD-list.txt") and not looks_sensitive("du-lich-am-thuc-hue.txt")


def test_name_hints_extra_from_env(monkeypatch):
    monkeypatch.setenv("SENSITIVE_NAME_HINTS", "hợp đồng")
    assert looks_sensitive("hop-dong-thue-nha.txt")


def test_sample_documents_are_not_flagged(r):
    assert not [n for n in r.docs if looks_sensitive(n)]


def test_ask_uses_gemini_when_nothing_is_sensitive(r):
    c = FakeClient()
    out = ask(r, Q, llm=GeminiLLM(client=c), sensitive=frozenset({"du-lich-am-thuc-hue.txt"}))
    assert len(c.calls) == 1 and out["remote"] is True and out["sensitive_docs"] == []


def test_ask_goes_offline_when_a_source_is_sensitive(r):
    c = FakeClient()
    out = ask(r, Q, llm=GeminiLLM(client=c), sensitive=frozenset({DOC}))
    assert c.calls == []                                   # nothing was sent to Google
    assert out["remote"] is False and out["sensitive_docs"] == [DOC] and out["llm"].startswith("extractive")


def test_agent_tools_hide_sensitive_documents(r):
    s = frozenset({DOC})
    assert DOC not in agent_mod._run_tool("search_docs", {"query": Q, "k": 5}, r, s)
    assert "nhạy cảm" in agent_mod._run_tool("read_doc", {"name": DOC}, r, s)
    assert DOC in agent_mod._run_tool("search_docs", {"query": Q, "k": 5}, r)      # unchanged without a flag


def test_agent_stays_offline_when_question_hits_sensitive_doc(r, monkeypatch):
    monkeypatch.setattr(agent_mod, "gemini_api_key", lambda: "key")
    monkeypatch.setattr(agent_mod, "gemini_agent", lambda *a, **k: pytest.fail("Gemini must not be called"))
    out = agent_mod.run_agent(Q, r, frozenset({DOC}))
    assert out["remote"] is False and out["sensitive_docs"] == [DOC] and "offline" in out["agent"]


def test_agent_marks_remote_when_gemini_runs(r, monkeypatch):
    monkeypatch.setattr(agent_mod, "gemini_api_key", lambda: "key")
    monkeypatch.setattr(agent_mod, "gemini_agent", lambda *a, **k: {"agent": "m", "answer": "x", "steps": []})
    assert agent_mod.run_agent(Q, r)["remote"] is True


@pytest.fixture
def client():
    return TestClient(main.app)


def up(client, name, text):
    return client.post("/api/documents", files=[("files", (name, text.encode(), "text/plain"))]).json()


def test_filename_autoflag_toggle_and_cleanup(client):
    d = up(client, "bao-cao-bi-mat.txt", "Dự án Phượng Hoàng có ngân sách mười tỷ đồng.")
    assert any(x["name"] == "bao-cao-bi-mat.txt" and x["sensitive"] for x in d["documents"])
    assert any("nhạy cảm" in x["message"] for x in d["report"])
    url = "/api/documents/bao-cao-bi-mat.txt/sensitive"
    assert not next(x for x in client.put(url, json={"sensitive": False}).json() if x["name"].startswith("bao"))["sensitive"]
    assert client.put("/api/documents/khong-co.txt/sensitive", json={"sensitive": True}).status_code == 404
    client.put(url, json={"sensitive": True})
    client.delete("/api/documents/bao-cao-bi-mat.txt")
    d = up(client, "bao-cao-bi-mat.txt", "Dự án Phượng Hoàng.")
    client.put(url, json={"sensitive": False})
    assert not main.SESSIONS.get(client.cookies.get("sid")).sensitive


def test_ask_endpoint_blocks_gemini_for_flagged_doc(client, monkeypatch):
    c = FakeClient()
    monkeypatch.setattr(rag, "get_llm", lambda: GeminiLLM(client=c))
    up(client, "ghi-chu.txt", "Dự án Phượng Hoàng có ngân sách mười tỷ đồng.")
    client.put("/api/documents/ghi-chu.txt/sensitive", json={"sensitive": True})
    out = client.post("/api/ask", json={"question": "dự án Phượng Hoàng ngân sách bao nhiêu", "k": 2}).json()
    assert c.calls == [] and "ghi-chu.txt" in out["sensitive_docs"] and out["remote"] is False


def test_llm_info_reports_whether_gemini_is_active(client, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert client.get("/api/llm").json() == {"remote": False, "model": None}
