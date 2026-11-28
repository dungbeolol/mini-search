"""Kiểm thử lõi thuật toán: tokenizer, inverted index (TF-IDF, BM25), chunking và đánh giá (không cần web framework)."""
import math

import pytest

from app.chunker import split_words
from app.evaluation import ROOT, case_metrics, evaluate, load_dir, main as eval_main, to_markdown
from app.inverted_index import InvertedIndex
from app.retriever import MODES, Retriever
from app.tokenizer import tokenize


def test_tokenize_stopwords_and_fold():
    assert tokenize("The cat is on the mat") == ["cat", "mat"]
    assert tokenize("Chỉ mục đảo ngược", fold=True) == ["chi", "muc", "dao", "nguoc"]


def test_postings_store_term_frequency_per_document():
    ix = InvertedIndex()
    ix.add(0, "mèo mèo chó")
    ix.add(1, "chó chạy")
    assert ix.postings["mèo"] == {0: 2}
    assert ix.postings["chó"] == {0: 1, 1: 1}
    assert ix.doc_len == {0: 3, 1: 2}


def test_rare_terms_get_higher_idf():
    ix = InvertedIndex()
    for i, t in enumerate(["a1 common rare", "b1 common", "c1 common"]):
        ix.add(i, t)
    assert ix.idf("rare", "tfidf") > ix.idf("common", "tfidf")
    assert ix.idf("khong-co") == 0.0


def test_tfidf_ranks_repeated_term_higher():
    ix = InvertedIndex()
    ix.add(0, "cat cat cat sat")
    ix.add(1, "cat dog bird fish tree")
    ix.add(2, "dog bird")
    assert ix.search("cat", 3, "tfidf")[0][0] == 0
    assert [cid for cid, _ in ix.search("cat", 3, "tfidf")] == [0, 1]       # tài liệu không chứa từ khóa không xuất hiện


def test_shorter_document_wins_when_tf_is_equal():
    ix = InvertedIndex()
    ix.add(0, "alpha beta gamma delta epsilon zeta")
    ix.add(1, "alpha beta")
    ix.add(2, "khac hoan toan")
    assert ix.search("alpha beta", 3, "tfidf")[0][0] == 1


def test_worked_example_in_report():
    """Ví dụ tính tay trong báo cáo: N = 3, truy vấn "chỉ mục"."""
    ix = InvertedIndex()
    docs = ["chỉ mục ngược lưu từ khóa", "tf-idf giảm trọng số từ khóa phổ biến",
            "chỉ mục ngược giúp tìm kiếm nhanh, chỉ mục"]
    for i, d in enumerate(docs):
        ix.add(i, d)
    assert ix.idf("chỉ", "tfidf") == pytest.approx(math.log(1 + 3 / 2))
    ranked = ix.search("chỉ mục", method="tfidf")
    assert [cid for cid, _ in ranked] == [2, 0]
    assert ranked[0][1] == pytest.approx(0.778, abs=1e-3)
    assert ranked[1][1] == pytest.approx(0.731, abs=1e-3)


def test_empty_index_and_unknown_terms():
    ix = InvertedIndex()
    assert ix.search("bất kỳ", method="tfidf") == []
    ix.add(0, "xin chào")
    assert ix.search("khong-co-tu-nay", method="tfidf") == []


# ---------- BM25 ----------
def _filler(n, prefix):
    return " ".join(f"{prefix}{i}" for i in range(n))


def test_bm25_and_tfidf_rank_repeated_term_higher():
    ix = InvertedIndex()
    ix.add(0, "cat cat cat sat")
    ix.add(1, "cat dog bird fish tree")
    ix.add(2, "dog bird")
    for m in ("bm25", "tfidf"):
        assert ix.search("cat", 3, m)[0][0] == 0


def test_bm25_saturates_term_frequency():
    """Bốn tài liệu cùng độ dài; mỗi lần "cat" xuất hiện thêm chỉ cộng ít điểm hơn lần trước."""
    ix = InvertedIndex()
    ix.add(0, "cat " + _filler(9, "a"))
    ix.add(1, "cat cat " + _filler(8, "b"))
    ix.add(2, "cat cat cat cat " + _filler(6, "c"))
    ix.add(3, _filler(10, "d"))
    ix.add(4, _filler(10, "e"))
    s = dict(ix.search("cat", 5, "bm25"))
    assert s[0] < s[1] < s[2]
    assert s[1] < 2 * s[0]                                   # gấp đôi tf không gấp đôi điểm
    assert (s[2] - s[1]) / 2 < s[1] - s[0]                   # mức tăng mỗi lần xuất hiện giảm dần


def test_bm25_penalizes_long_documents():
    ix = InvertedIndex()
    ix.add(0, "cat " + _filler(20, "x"))
    ix.add(1, "cat " + _filler(2, "y"))
    ix.add(2, _filler(8, "z"))
    ix.add(3, _filler(8, "w"))
    assert ix.search("cat", 2, "bm25")[0][0] == 1


def test_idf_differs_between_methods_but_keeps_order():
    ix = InvertedIndex()
    for i, t in enumerate(["a1 common rare", "b1 common", "c1 common"]):
        ix.add(i, t)
    for m in ("bm25", "tfidf"):
        assert ix.idf("rare", m) > ix.idf("common", m) > 0


# ---------- chunking ----------
def test_split_words_overlaps_and_covers_everything():
    words = [f"w{i}" for i in range(100)]
    chunks = split_words(" ".join(words), size=60, overlap=15)
    assert [len(c.split()) for c in chunks] == [60, 55]
    assert chunks[0].split()[45:] == chunks[1].split()[:15]            # chồng lấp 15 từ
    assert chunks[-1].split()[-1] == "w99"


def test_split_words_short_and_empty():
    assert split_words("một hai ba") == ["một hai ba"]
    assert split_words("   ") == []


# ---------- retriever theo đoạn ----------
@pytest.fixture(scope="module")
def r():
    r = Retriever()
    load_dir(r, ROOT / "data" / "sample")
    return r


def test_retriever_finds_right_document(r):
    assert r.search("how does bm25 handle long documents", 3, "bm25")[0].chunk.doc == "bm25.txt"


def test_retriever_rejects_unknown_mode(r):
    with pytest.raises(ValueError):
        r.search("x", 3, "nope")


def test_remove_document_rebuilds_index():
    x = Retriever()
    x.add_document("a.txt", "mèo ngồi trên thảm")
    x.add_document("b.txt", "chó chạy trong vườn")
    x.remove_document("a.txt")
    assert x.search("mèo thảm", 3, "bm25") == []
    assert x.search("chó vườn", 3, "bm25")[0].chunk.doc == "b.txt"


def test_batch_add_and_replace():
    x = Retriever()
    x.add_documents({"a.txt": "mèo ngồi trên thảm", "b.txt": "chó chạy trong vườn"})
    x.add_documents({"a.txt": "cá bơi trong hồ"})
    assert x.search("mèo", 3, "bm25") == [] and x.search("cá hồ", 3, "bm25")[0].chunk.doc == "a.txt"


# ---------- đánh giá ----------
def test_metrics():
    assert case_metrics(["x", "a"], ["a"], 3) == (1.0, 0.5, pytest.approx(0.6309, abs=1e-3))
    assert case_metrics(["x", "y"], ["a"], 3) == (0.0, 0.0, 0.0)


def test_eval_quality_floor(r):
    import json
    cases = json.loads((ROOT / "data" / "eval.json").read_text(encoding="utf-8"))
    table = evaluate(r, cases)
    assert set(table) == set(MODES)
    for mode in MODES:
        assert table[mode]["recall@3"] >= 0.8
    assert "| bm25 |" in to_markdown(table)


def test_quality_gate_fails_when_below_threshold():
    assert eval_main(["--min-recall", "1.01"]) == 1
    assert eval_main(["--min-recall", "0.8", "--min-mrr", "0.8"]) == 0
