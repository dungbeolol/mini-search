import pytest

from app import agent as agent_mod
from app import llm as llm_mod
from app.agent import gemini_agent, run_agent
from app.answer_eval import GeminiJudge
from app.embeddings import HashingEmbedder
from app.evaluation import ROOT, load_dir
from app.llm import ExtractiveLLM, GeminiLLM, get_llm
from app.rag import ask
from app.retriever import Retriever


class Resp:
    def __init__(self, text):
        self.text = text


class FakeModels:
    def __init__(self, fn):
        self.fn, self.calls = fn, []

    def generate_content(self, model, contents, config=None):
        self.calls.append({"model": model, "contents": contents, "config": config})
        return self.fn(self.calls[-1])


class FakeClient:
    def __init__(self, fn):
        self.models = FakeModels(fn)


def boom(call):
    raise RuntimeError("429 RESOURCE_EXHAUSTED")


@pytest.fixture(scope="module")
def r():
    r = Retriever(HashingEmbedder())
    load_dir(r, ROOT / "data" / "sample")
    return r


def test_gemini_llm_sends_sources_and_question(r):
    c = FakeClient(lambda call: Resp("BM25 phạt tài liệu dài [1]."))
    llm = GeminiLLM(client=c, model="m-test")
    assert llm.answer("Đội mũ bảo hiểm có tác dụng gì?", r.search("mũ bảo hiểm xe máy", 2, "bm25")) == "BM25 phạt tài liệu dài [1]."
    call = c.models.calls[0]
    assert call["model"] == "m-test" and "[1] (giao-thong-an-toan-duong-bo.txt)" in call["contents"] and "Đội mũ bảo hiểm" in call["contents"]
    assert "chỉ thị" in call["config"]["system_instruction"] and llm.name == "m-test" and llm.last_error is None


def test_gemini_llm_falls_back_visibly_and_recovers(r):
    hits = r.search("mũ bảo hiểm xe máy", 2, "bm25")
    state = {"fail": True}
    c = FakeClient(lambda call: boom(call) if state["fail"] else Resp("ok [1]"))
    llm = GeminiLLM(client=c, model="m-test")
    out = ask(r, "đội mũ bảo hiểm có tác dụng gì?", llm=llm)
    assert "[" in out["answer"] and "lỗi API" in out["llm"] and "RuntimeError" in out["llm_error"]
    state["fail"] = False
    assert llm.answer("q", hits) == "ok [1]" and llm.name == "m-test"


@pytest.mark.parametrize("text", [None, "", "   "])
def test_gemini_llm_treats_empty_output_as_failure(r, text):
    llm = GeminiLLM(client=FakeClient(lambda call: Resp(text)), model="m")
    assert llm.answer("mũ bảo hiểm", r.search("mũ bảo hiểm", 2, "bm25")) and llm.last_error


def test_get_llm_selection(monkeypatch):
    class Stub:
        name = "stub"
    monkeypatch.setattr(llm_mod, "GeminiLLM", Stub)
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    assert isinstance(get_llm(), ExtractiveLLM)
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    assert isinstance(get_llm(), Stub)
    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.setenv("GOOGLE_API_KEY", "x")
    assert isinstance(get_llm(), Stub)


def test_gemini_agent_logs_tool_calls(r):
    def fn(call):
        search, read = call["config"]["tools"]
        assert "giao-thong-an-toan-duong-bo.txt" in search("mũ bảo hiểm xe máy", 2)
        assert read("giao-thong-an-toan-duong-bo.txt").startswith("An toàn giao thông")
        return Resp("Mũ bảo hiểm giảm nguy cơ chấn thương sọ não (giao-thong-an-toan-duong-bo.txt).")
    c = FakeClient(fn)
    out = gemini_agent("Đội mũ bảo hiểm có tác dụng gì?", r, client=c, model="m-test")
    assert out["agent"] == "m-test" and out["answer"].startswith("Mũ bảo hiểm")
    assert [s["tool"] for s in out["steps"]] == ["search_docs", "read_doc"]
    assert c.models.calls[0]["config"]["automatic_function_calling"] == {"maximum_remote_calls": 5}
    assert all(t.__doc__ for t in c.models.calls[0]["config"]["tools"])


def test_run_agent_falls_back_visibly(r, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    monkeypatch.setattr(agent_mod, "gemini_agent", lambda *a, **k: boom(None))
    out = run_agent("quỹ khẩn cấp là gì và cách phân loại rác", r)
    assert out["agent"].startswith("heuristic") and "Gemini lỗi: RuntimeError" in out["agent"] and len(out["steps"]) == 2


def test_gemini_judge_parses_json_and_survives_errors():
    ok = GeminiJudge(client=FakeClient(lambda c: Resp('{"faithfulness": 0.8, "relevance": 1, "unsupported_claims": []}')), model="m")
    assert ok("q", "a", [{"n": 1, "doc": "d", "text": "t"}])["faithfulness"] == 0.8
    bad = GeminiJudge(client=FakeClient(boom), model="m")
    assert bad("q", "a", []) is None and bad.errors == 1
    assert GeminiJudge(client=FakeClient(lambda c: Resp(None)), model="m")("q", "a", []) is None


def test_config_dicts_validate_against_the_real_sdk(r):
    types = pytest.importorskip("google.genai.types")
    c = FakeClient(lambda call: Resp("ok"))
    GeminiLLM(client=c, model="m").answer("q", r.search("bm25", 1, "bm25"))
    gemini_agent("q", r, client=c, model="m")
    GeminiJudge(client=c, model="m")("q", "a", [])
    for call in c.models.calls:
        types.GenerateContentConfig.model_validate(call["config"])
