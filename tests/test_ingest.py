"""Unit tests for Unicode handling, upload validation, sessions and the fold switch (no web framework needed)."""
import time
import unicodedata

from helpers import to_cp1258

from app.ingest import clean_name, decode_text, ingest
from app.sessions import SessionStore
from app.simple_engine import MiniSearchEngine
from app.tokenizer import tokenize

TEXT = "Chỉ mục ngược rất nhanh"


def test_tokenize_is_identical_for_nfc_and_nfd():
    nfd = unicodedata.normalize("NFD", TEXT)
    assert tokenize(nfd) == tokenize(TEXT) == ["chỉ", "mục", "ngược", "nhanh"]
    assert tokenize(nfd, fold=True) == tokenize(TEXT, fold=True) == ["chi", "muc", "nguoc", "nhanh"]


def test_engine_finds_nfd_document_and_highlights_it():
    e = MiniSearchEngine()
    e.add_documents({"d.txt": unicodedata.normalize("NFD", TEXT)})
    r = e.search(unicodedata.normalize("NFD", "ngược"))["results"]
    assert r[0]["doc"] == "d.txt" and [t for t, hit in r[0]["snippet"] if hit] == ["ngược"]


def test_fold_switch_rebuilds_index():
    e = MiniSearchEngine()
    e.add_documents({"d.txt": TEXT})
    assert e.search("chi muc nguoc")["results"] == []
    e.set_fold(True)
    r = e.search("chi muc nguoc")["results"]
    assert r[0]["doc"] == "d.txt" and [t for t, hit in r[0]["snippet"] if hit] == ["Chỉ", "mục", "ngược"]
    e.set_fold(False)
    assert e.search("chi muc nguoc")["results"] == []


def test_vietnamese_an_is_indexed_and_highlighted():
    e = MiniSearchEngine()
    e.add_documents({"d.txt": "An toàn thông tin"})

    result = e.search("An toàn thông tin")
    assert result["terms"] == ["an", "toàn", "thông", "tin"]
    assert [t for t, hit in result["results"][0]["snippet"] if hit] == ["An", "toàn", "thông", "tin"]

    e.set_fold(True)
    assert e.search("an toan thong tin")["results"][0]["doc"] == "d.txt"


def test_decode_text_variants():
    assert decode_text(TEXT.encode("utf-8")) == (TEXT, "utf-8")
    assert decode_text(b"\xef\xbb\xbf" + TEXT.encode("utf-8"))[0] == TEXT            # BOM removed
    assert decode_text(TEXT.encode("utf-16")) == (TEXT, "utf-16")
    text, enc = decode_text(to_cp1258(TEXT))
    assert enc == "cp1258" and unicodedata.normalize("NFC", text) == TEXT
    for bad in (b"a\x00b\x00\x00", ):
        try:
            decode_text(bad)
            assert False, "binary data must be rejected"
        except ValueError:
            pass


def test_clean_name():
    assert clean_name("..\\..\\x/y/z.txt") == "z.txt" and clean_name("a\x07b.txt") == "ab.txt" and clean_name("") == ""


def test_ingest_verdicts_and_limits(monkeypatch):
    import app.ingest as ing
    acc, rep = ingest([("a.txt", b"hello"), ("b.md", b"x"), ("c.txt", None), ("d.txt", b" "), ("a.txt", b"again")], {})
    assert acc == {"a.txt": "again"}
    assert [r["status"] for r in rep] == ["added", "skipped", "skipped", "skipped", "replaced"]
    acc2, rep2 = ingest([("a.txt", to_cp1258("Chỉ mục"))], {"a.txt": "old"})
    assert acc2 == {"a.txt": "Chỉ mục"} and rep2[0]["status"] == "replaced" and "cp1258" in rep2[0]["message"]
    monkeypatch.setattr(ing, "MAX_DOCS", 2)
    acc, rep = ingest([("x.txt", b"1"), ("y.txt", b"2"), ("z.txt", b"3")], {"old.txt": "o"})
    assert list(acc) == ["x.txt"] and "đã đủ" in rep[-1]["message"]
    monkeypatch.setattr(ing, "MAX_DOCS", 100)
    monkeypatch.setattr(ing, "MAX_TOTAL_BYTES", 10)
    acc, rep = ingest([("big.txt", b"x" * 11)], {})
    assert acc == {} and "tổng dung lượng" in rep[0]["message"]


def test_sessions_are_isolated_and_evicted():
    store = SessionStore({"s.txt": "mẫu"}, max_sessions=2, ttl=3600)
    sid1, s1, c1 = store.acquire(None)
    sid2, s2, c2 = store.acquire(None)
    assert c1 and c2 and s1 is not s2
    s1.engine.add_documents({"mine.txt": "riêng"})
    assert "mine.txt" not in s2.engine.docs
    assert store.acquire(sid1) == (sid1, s1, False)          # existing cookie keeps the workspace
    store.acquire(None)                                      # third visitor evicts the least recently used (sid2)
    assert sid1 in store and sid2 not in store and len(store) == 2


def test_idle_sessions_expire():
    store = SessionStore({}, ttl=0.01)
    sid, _, _ = store.acquire(None)
    time.sleep(0.03)
    new_sid, _, created = store.acquire(sid)
    assert created and new_sid != sid
