import json
import pytest

from app.answer_eval import (citation_metrics, contains_all, evaluate_answers, lexical_support, parse_judge, sentences)
from app.beir import load_beir
from app.embeddings import HashingEmbedder
from app.evaluation import ROOT, load_dir, main as eval_main
from app.llm import ExtractiveLLM
from app.rerank import LexicalReranker
from app.retriever import MODES, Retriever


@pytest.fixture(scope="module")
def r():
    r = Retriever(HashingEmbedder())
    load_dir(r, ROOT / "data" / "sample")
    return r


def test_lexical_reranker_prefers_close_full_matches():
    rr = LexicalReranker()
    close = rr.score("inverted index", "an inverted index maps terms")
    far = rr.score("inverted index", "inverted words words words words words words index")
    none = rr.score("inverted index", "coffee in hanoi")
    assert close > far > none == 0.0


def test_hybrid_rerank_mode_works_and_is_registered(r):
    assert "hybrid+rerank" in MODES
    assert r.search("mật khẩu và xác thực hai yếu tố", 3, "hybrid+rerank")[0].chunk.doc == "cong-nghe-thong-tin-an-toan-mang.txt"


def test_batch_add_and_replace():
    x = Retriever(HashingEmbedder())
    x.add_documents({"a.txt": "mèo ngồi trên thảm", "b.txt": "chó chạy trong vườn"})
    x.add_documents({"a.txt": "cá bơi trong hồ"})
    assert x.search("mèo", 3, "bm25") == [] and x.search("cá hồ", 3, "bm25")[0].chunk.doc == "a.txt"


def test_beir_loader_and_eval(tmp_path):
    (tmp_path / "qrels").mkdir()
    (tmp_path / "corpus.jsonl").write_text(
        '{"_id":"d1","title":"Cats","text":"cats purr and sleep"}\n{"_id":"d2","title":"Dogs","text":"dogs bark loudly"}\n')
    (tmp_path / "queries.jsonl").write_text('{"_id":"q1","text":"which animals bark"}\n{"_id":"q2","text":"cats purring"}\n')
    (tmp_path / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\nq1\td2\t1\nq2\td1\t1\nq2\td2\t0\n")
    docs, cases = load_beir(tmp_path)
    assert len(docs) == 2 and {c["relevant"][0] for c in cases} == {"d1", "d2"}
    assert eval_main(["--beir", str(tmp_path), "-k", "1", "--modes", "bm25", "--gate-mode", "bm25", "--min-recall", "0.9"]) == 0


def test_quality_gate_fails_when_below_threshold():
    assert eval_main(["--min-recall", "1.01"]) == 1


def test_sentences_keep_citations_attached():
    assert sentences("Một ý. [1] Ý hai. [2]") == ["Một ý. [1]", "Ý hai. [2]"]


def test_citation_metrics_detect_missing_and_invalid():
    m = citation_metrics("Có nguồn [1]. Không nguồn. Sai nguồn [9].", 2)
    assert m["citation_coverage"] == pytest.approx(2 / 3) and m["citation_validity"] == 0.5


def test_lexical_support_detects_hallucination():
    src = [{"n": 1, "doc": "d", "text": "Cà phê trứng ra đời từ thập niên 1940 ở Hà Nội."}]
    grounded = lexical_support("Cà phê trứng ra đời từ thập niên 1940. [1]", src)
    made_up = lexical_support("Hà Nội có mười triệu dân và nhiều tàu điện ngầm. [1]", src)
    assert grounded > 0.9 and made_up < 0.4


def test_contains_all_is_accent_insensitive():
    assert contains_all("Từ khóa trỏ tới danh sách", ["tu khoa", "danh sách"]) == 1.0


def test_parse_judge():
    assert parse_judge('ok {"faithfulness": 0.5, "relevance": 2, "unsupported_claims": ["x"]}')["relevance"] == 1.0
    assert parse_judge("không có json") is None


def test_answer_eval_separates_faithful_from_hallucinating_llm(r):
    class Liar:
        name = "liar"
        def answer(self, q, hits):
            return "Hệ thống này được phát minh năm 1995 bởi một nhóm kỹ sư ở Singapore. [1]"
    cases = json.loads((ROOT / "data" / "qa.json").read_text(encoding="utf-8"))
    good, _ = evaluate_answers(r, cases, ExtractiveLLM())
    bad, _ = evaluate_answers(r, cases, Liar())
    assert good["lexical_support"] > 0.9 and bad["lexical_support"] < 0.5
