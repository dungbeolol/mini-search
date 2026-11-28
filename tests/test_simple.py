import re
import unicodedata

import pytest
from fastapi.testclient import TestClient
from helpers import to_cp1258

from app import main
from app.simple_engine import MiniSearchEngine


@pytest.fixture
def client():
    return TestClient(main.app)          # each client has its own cookie jar, hence its own private workspace


def retriever_of(client):
    return main.SESSIONS.get(client.cookies.get("sid")).retriever


def upload(client, name, text):
    return client.post("/api/documents", files=[("files", (name, text.encode(), "text/plain"))])


def test_multi_word_query_returns_documents_containing_the_terms(client):
    upload(client, "new.txt", "mèo ngồi trên thảm")
    r = client.get("/api/search", params={"q": "chỉ mục ngược"})
    assert r.status_code == 200 and r.json()["mode"] == "tfidf"
    # cả hai tài liệu đều chứa đủ 3 từ một lần; chuẩn hóa độ dài quyết định thứ tự nên chỉ kiểm tra tập kết quả
    assert {x["doc"] for x in r.json()["results"]} == {"inverted-index.txt", "rag-va-llm.txt"}
    assert r.json()["time_ms"] >= 0


def test_results_are_grouped_by_document(client):
    upload(client, "multi.txt", "mèo mèo mèo mèo ngủ")
    res = client.get("/api/search", params={"q": "mèo"}).json()["results"]
    assert [r["doc"] for r in res].count("multi.txt") == 1
    assert res[0]["matches"] == 4 and res[0]["terms"] == [["mèo", 4]]


def test_highlight_uses_normalized_terms(client):
    upload(client, "n.txt", "Chỉ mục NGƯỢC rất nhanh")
    r = client.get("/api/search", params={"q": "ngược"}).json()["results"][0]
    assert [t for t, hit in r["snippet"] if hit] == ["NGƯỢC"]


def test_stopword_only_query_returns_no_results(client):
    d = client.get("/api/search", params={"q": "và của"}).json()
    assert d["terms"] == [] and d["results"] == []


def test_upload_list_delete_clear(client):
    docs = upload(client, "x.txt", "một hai ba").json()["documents"]
    assert "x.txt" in [d["name"] for d in docs]
    assert "x.txt" not in [d["name"] for d in client.delete("/api/documents/x.txt").json()]
    assert client.delete("/api/documents").json() == []
    assert client.get("/api/search", params={"q": "chỉ mục"}).json()["results"] == []


def test_replacing_a_file_updates_the_index(client):
    upload(client, "r.txt", "alpha beta")
    upload(client, "r.txt", "gamma delta")
    assert client.get("/api/search", params={"q": "alpha"}).json()["results"] == []
    assert client.get("/api/search", params={"q": "gamma"}).json()["results"][0]["doc"] == "r.txt"


def test_bm25_mode_stays_on_the_inverted_index(client):
    d = client.get("/api/search", params={"q": "bm25", "mode": "bm25"}).json()
    assert d["mode"] == "bm25" and d["results"][0]["doc"] == "bm25.txt"
    assert retriever_of(client) is None                       # chưa dựng chỉ mục theo đoạn


def test_tfidf_and_bm25_return_the_same_documents_for_a_simple_query(client):
    a = client.get("/api/search", params={"q": "inverted index", "mode": "tfidf"}).json()["results"]
    b = client.get("/api/search", params={"q": "inverted index", "mode": "bm25"}).json()["results"]
    assert {x["doc"] for x in a} == {x["doc"] for x in b}


def test_unsupported_modes_are_rejected(client):
    assert client.get("/api/search", params={"q": "x", "mode": "nope"}).status_code == 400
    assert client.get("/api/search", params={"q": "x", "mode": "vector"}).status_code == 400


def test_chunk_endpoint_returns_passages(client):
    r = client.get("/api/search/chunks", params={"q": "cà phê trứng"}).json()["results"][0]
    assert r["doc"] == "ha-noi-ca-phe.txt" and "text" in r
    assert client.get("/api/search/chunks", params={"q": "x", "mode": "nope"}).status_code == 400


def test_documents_report_chunk_counts(client):
    docs = {d["name"]: d for d in client.get("/api/documents").json()}
    assert all(d["chunks"] >= 1 for d in docs.values())
    long_text = " ".join(f"từ{i}" for i in range(130))
    assert [d for d in upload(client, "long.txt", long_text).json()["documents"] if d["name"] == "long.txt"][0]["chunks"] == 3


def test_eval_endpoint_compares_modes(client):
    table = client.get("/api/eval").json()
    assert set(table) == {"bm25", "tfidf"} and table["bm25"]["recall@3"] >= 0.8


def test_main_page_is_minimal(client):
    html = client.get("/").text
    assert "Mini Search Engine" in html and "RAG" not in html
    assert "<select" not in html and not re.search(r"\bagent\b", html, re.I)
    assert "mode=tfidf" in html and "setTimeout" in html


def test_engine_snippet_window_contains_first_match():
    e = MiniSearchEngine()
    e.add_documents({"long.txt": "lorem " * 200 + "mục tiêu nằm ở đây " + "ipsum " * 200})
    seg = e.search("mục tiêu")["results"][0]["snippet"]
    assert seg[0][0] == "… " and [t for t, h in seg if h] == ["mục", "tiêu"]


# ---------- upload verdicts ----------
def post_raw(client, items):
    return client.post("/api/documents", files=[("files", (n, b, "text/plain")) for n, b in items]).json()


def verdicts(out):
    return {r["name"]: r["status"] for r in out["report"]}


def test_upload_reports_every_file(client):
    out = post_raw(client, [("ok.txt", b"alpha beta"), ("pic.png", b"\x89PNG"), ("empty.txt", b"  \n"),
                            ("bin.txt", b"abc\x00\x01def")])
    assert verdicts(out) == {"ok.txt": "added", "pic.png": "skipped", "empty.txt": "skipped", "bin.txt": "skipped"}
    assert [d["name"] for d in out["documents"]].count("ok.txt") == 1 and "pic.png" not in str(out["documents"])


def test_upload_decodes_windows_1258_and_warns(client):
    out = post_raw(client, [("vn.txt", to_cp1258("Chỉ mục ngược"))])
    assert verdicts(out) == {"vn.txt": "warning"} and "cp1258" in out["report"][0]["message"]
    assert client.get("/api/search", params={"q": "ngược"}).json()["results"][0]["doc"] == "vn.txt"


def test_upload_same_name_is_reported_as_replaced(client):
    post_raw(client, [("d.txt", b"one")])
    assert verdicts(post_raw(client, [("d.txt", b"two")])) == {"d.txt": "replaced"}


def test_upload_too_big_is_rejected(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_FILE_BYTES", 10)
    out = post_raw(client, [("big.txt", b"x" * 11)])
    assert verdicts(out) == {"big.txt": "skipped"} and "vượt giới hạn" in out["report"][0]["message"]


def test_upload_strips_directory_from_name(client):
    out = post_raw(client, [("../../etc/evil.txt", b"hello world")])
    assert verdicts(out) == {"evil.txt": "added"}


# ---------- sessions ----------
def test_workspaces_are_private():
    a, b = TestClient(main.app), TestClient(main.app)
    upload(a, "mine.txt", "bí mật riêng của tôi")
    assert a.get("/api/search", params={"q": "bí mật"}).json()["results"][0]["doc"] == "mine.txt"
    assert b.get("/api/search", params={"q": "bí mật"}).json()["results"] == []
    assert "mine.txt" not in [d["name"] for d in b.get("/api/documents").json()]
    a.delete("/api/documents")
    assert len(b.get("/api/documents").json()) == 9          # b still has the sample documents


def test_session_cookie_is_httponly(client):
    assert "httponly" in client.get("/api/documents").headers["set-cookie"].lower()


# ---------- accent-insensitive switch and Unicode ----------
def test_fold_setting_toggles_accent_insensitive_search(client):
    assert client.get("/api/search", params={"q": "chi muc nguoc"}).json()["results"] == []
    assert client.put("/api/settings", json={"fold": True}).json() == {"fold": True}
    r = client.get("/api/search", params={"q": "chi muc nguoc"}).json()["results"]
    assert {x["doc"] for x in r} >= {"inverted-index.txt"}
    assert client.get("/api/settings").json() == {"fold": True}
    client.put("/api/settings", json={"fold": False})
    assert client.get("/api/search", params={"q": "chi muc nguoc"}).json()["results"] == []


def test_decomposed_unicode_document_is_found_by_normal_query(client):
    upload(client, "nfd.txt", unicodedata.normalize("NFD", "Chỉ mục ngược rất nhanh"))
    r = client.get("/api/search", params={"q": "ngược"}).json()["results"]
    assert r[0]["doc"] == "nfd.txt" and [t for t, hit in r[0]["snippet"] if hit] == ["ngược"]
