from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.agent import heuristic_agent
from app.embeddings import HashingEmbedder
from app.evaluation import ROOT, case_metrics, evaluate, load_dir
from app.inverted_index import InvertedIndex
from app.llm import ExtractiveLLM
from app.rag import ask
from app.retriever import Retriever
from app.tokenizer import tokenize


@pytest.fixture(scope="module")
def r():
    r = Retriever(HashingEmbedder())
    load_dir(r, ROOT / "data" / "sample")
    return r


def test_tokenize_stopwords_and_fold():
    assert tokenize("The cat is on the mat") == ["cat", "mat"]
    assert tokenize("An apple is on the table") == ["apple", "table"]
    assert tokenize("Chỉ mục đảo ngược", fold=True) == ["chi", "muc", "dao", "nguoc"]
    assert tokenize("An toàn thông tin") == ["an", "toàn", "thông", "tin"]
    assert tokenize("an toan thong tin", fold=True) == ["an", "toan", "thong", "tin"]


def test_bm25_and_tfidf_rank_repeated_term_higher():
    ix = InvertedIndex()
    ix.add(0, "cat cat cat sat")
    ix.add(1, "cat dog bird fish tree")
    ix.add(2, "dog bird")
    for m in ("bm25", "tfidf"):
        assert ix.search("cat", 3, m)[0][0] == 0


def test_rare_terms_get_higher_idf():
    ix = InvertedIndex()
    for i, t in enumerate(["a1 common rare", "b1 common", "c1 common"]):
        ix.add(i, t)
    assert ix.idf("rare") > ix.idf("common")


def test_hybrid_finds_right_document(r):
    assert r.search("kỹ thuật tưới ngập khô xen kẽ cho lúa", 3, "hybrid")[0].chunk.doc == "nong-nghiep-trong-lua.txt"


def test_remove_document_rebuilds_index(r):
    r2 = Retriever(HashingEmbedder())
    r2.add_document("a.txt", "mèo ngồi trên thảm")
    r2.add_document("b.txt", "chó chạy trong vườn")
    r2.remove_document("a.txt")
    assert [h.chunk.doc for h in r2.search("mèo thảm", 3, "bm25")] == []
    assert r2.search("chó vườn", 3, "bm25")[0].chunk.doc == "b.txt"


def test_rag_answer_has_citation(r):
    out = ask(r, "đội mũ bảo hiểm khi đi xe máy để làm gì", llm=ExtractiveLLM())
    assert "[" in out["answer"] and out["sources"]


def test_agent_splits_multi_part_question(r):
    out = heuristic_agent("quỹ khẩn cấp là gì và cách phân loại rác", r)
    assert len(out["steps"]) == 2


def test_metrics():
    assert case_metrics(["x", "a"], ["a"], 3) == (1.0, 0.5, pytest.approx(0.6309, abs=1e-3))


def test_eval_quality_floor(r):
    import json
    cases = json.loads((ROOT / "data" / "eval.json").read_text(encoding="utf-8"))
    assert evaluate(r, cases)["hybrid"]["recall@3"] >= 0.8


def test_api():
    from app.main import app
    c = TestClient(app)
    assert c.get("/api/search", params={"q": "bún bò Huế"}).json()["results"][0]["doc"] == "du-lich-am-thuc-hue.txt"
    assert "answer" in c.post("/api/ask", json={"question": "quỹ khẩn cấp là gì"}).json()
    assert c.get("/api/search", params={"q": "x", "mode": "nope"}).status_code == 400
    assert c.get("/").status_code == 200
