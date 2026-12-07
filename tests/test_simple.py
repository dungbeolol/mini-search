import re
import unicodedata

import pytest
from fastapi.testclient import TestClient
from helpers import to_cp1258

from app import main
from app.embeddings import HashingEmbedder
from app.rerank import LexicalReranker
from app.simple_engine import MiniSearchEngine


@pytest.fixture
def client():
    return TestClient(main.app)          # each client has its own cookie jar, hence its own private workspace


def retriever_of(client):
    return main.SESSIONS.get(client.cookies.get("sid")).retriever


def upload(client, name, text):
    return client.post("/api/documents", files=[("files", (name, text.encode(), "text/plain"))])


def test_main_search_never_touches_embedding_or_reranker(client, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("embedding/reranker used by the simple search path")
    monkeypatch.setattr(HashingEmbedder, "embed", boom)
    monkeypatch.setattr(LexicalReranker, "rerank", boom)
    upload(client, "new.txt", "mèo ngồi trên thảm")
    r = client.get("/api/search", params={"q": "mũ bảo hiểm"})
    assert r.status_code == 200 and r.json()["mode"] == "tfidf"
    assert r.json()["results"][0]["doc"] == "giao-thong-an-toan-duong-bo.txt"
    assert retriever_of(client) is None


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


def test_other_modes_are_grouped_by_document_too(client):
    d = client.get("/api/search", params={"q": "inverted index", "mode": "hybrid"}).json()
    docs = [r["doc"] for r in d["results"]]
    assert docs and len(docs) == len(set(docs))
    assert client.get("/api/search", params={"q": "x", "mode": "nope"}).status_code == 400


def test_bm25_mode_stays_on_the_inverted_index(client):
    assert client.get("/api/search", params={"q": "rác tái chế", "mode": "bm25"}).json()["results"][0]["doc"] == "moi-truong-xu-ly-rac-thai.txt"
    assert retriever_of(client) is None


def test_chunk_endpoint_keeps_old_behaviour(client):
    r = client.get("/api/search/chunks", params={"q": "bún bò Huế"}).json()["results"][0]
    assert r["doc"] == "du-lich-am-thuc-hue.txt" and "text" in r


def test_main_page_is_minimal_and_links_to_advanced(client):
    html = client.get("/").text
    assert "Mini Search Engine" in html and "RAG" not in html
    assert "<select" not in html and not re.search(r"\bagent\b", html, re.I)
    assert "đánh giá" not in html and "Hỏi" not in html
    assert 'href="/advanced.html"' in html and "mode=tfidf" in html and "setTimeout" in html


def test_advanced_page_keeps_all_features(client):
    html = client.get("/advanced.html").text
    for s in ("hybrid+rerank", "Hỏi (RAG)", "Agent", "/api/search/chunks", "Chạy đánh giá"):
        assert s in html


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
    upload(a, "mine.txt", "quokka riêng của tôi")
    assert a.get("/api/search", params={"q": "quokka"}).json()["results"][0]["doc"] == "mine.txt"
    assert b.get("/api/search", params={"q": "quokka"}).json()["results"] == []
    assert "mine.txt" not in [d["name"] for d in b.get("/api/documents").json()]
    a.delete("/api/documents")
    assert len(b.get("/api/documents").json()) == 9          # b still has the sample documents


def test_session_cookie_is_httponly(client):
    assert "httponly" in client.get("/api/documents").headers["set-cookie"].lower()


# ---------- accent-insensitive switch and Unicode ----------
def test_fold_setting_toggles_accent_insensitive_search(client):
    assert client.get("/api/search", params={"q": "bun bo hue"}).json()["results"] == []
    assert client.put("/api/settings", json={"fold": True}).json() == {"fold": True}
    r = client.get("/api/search", params={"q": "bun bo hue"}).json()["results"]
    assert r[0]["doc"] == "du-lich-am-thuc-hue.txt"
    assert client.get("/api/settings").json() == {"fold": True}
    client.put("/api/settings", json={"fold": False})
    assert client.get("/api/search", params={"q": "bun bo hue"}).json()["results"] == []


def test_decomposed_unicode_document_is_found_by_normal_query(client):
    upload(client, "nfd.txt", unicodedata.normalize("NFD", "Chỉ mục ngược rất nhanh"))
    r = client.get("/api/search", params={"q": "ngược"}).json()["results"]
    assert r[0]["doc"] == "nfd.txt" and [t for t, hit in r[0]["snippet"] if hit] == ["ngược"]
