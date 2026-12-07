"""Answer-quality evaluation: are answers cited, grounded in the cited sources, and do they contain
the expected facts? Optional LLM judge (Gemini) scores faithfulness and relevance."""
import argparse
import json
import os
import re
import sys

from .evaluation import ROOT, load_dir
from .llm import gemini_client, gemini_model, get_llm
from .rag import ask
from .retriever import Retriever
from .tokenizer import normalize, tokenize

CITE = re.compile(r"\[(\d+)\]")
ABSTAIN = "không tìm thấy"


def sentences(answer: str):
    return [s.strip() for s in re.split(r"(?<=\])\s+|(?<=[.!?])\s+(?!\[)", answer) if s.strip()]


def citation_metrics(answer: str, n_sources: int):
    sents = sentences(answer)
    cites = [int(c) for c in CITE.findall(answer)]
    covered = sum(1 for s in sents if CITE.search(s))
    valid = sum(1 for c in cites if 1 <= c <= n_sources)
    return {"citation_coverage": covered / len(sents) if sents else 0.0,
            "citation_validity": valid / len(cites) if cites else 0.0}


def lexical_support(answer: str, sources):
    """Share of each answer sentence's content terms found in the sources it cites (all sources if none)."""
    by_n = {s["n"]: set(tokenize(s["text"], True)) for s in sources}
    allset = set().union(*by_n.values()) if by_n else set()
    scores = []
    for s in sentences(answer):
        terms = tokenize(CITE.sub("", s), True)
        if not terms:
            continue
        cited = [int(c) for c in CITE.findall(s) if int(c) in by_n]
        pool = set().union(*(by_n[c] for c in cited)) if cited else allset
        scores.append(sum(t in pool for t in terms) / len(terms))
    return sum(scores) / len(scores) if scores else 0.0


def contains_all(answer: str, must_include):
    if not must_include:
        return 1.0
    toks = set(tokenize(answer, True, use_stop=False))
    norm_ans = normalize(answer, True)
    hit = 0
    for k in must_include:
        ktoks = tokenize(k, True, use_stop=False)
        if ktoks:
            hit += all(t in toks for t in ktoks)
        else:
            nk = normalize(k, True).strip()
            hit += bool(nk) and nk in norm_ans
    return hit / len(must_include)


JUDGE_PROMPT = (
    "Đánh giá câu trả lời dựa trên các nguồn. Chỉ dùng nguồn, không dùng kiến thức ngoài.\n"
    "Trả về DUY NHẤT một JSON: {\"faithfulness\": số 0-1 (tỉ lệ nhận định được nguồn ủng hộ), "
    "\"relevance\": số 0-1 (trả lời đúng câu hỏi), \"unsupported_claims\": [chuỗi]}\n\n"
    "Câu hỏi: {q}\n\nNguồn:\n{src}\n\nCâu trả lời: {a}"
)


def parse_judge(text: str):
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        d = json.loads(m.group())
        return {"faithfulness": min(1.0, max(0.0, float(d["faithfulness"]))),
                "relevance": min(1.0, max(0.0, float(d["relevance"]))),
                "unsupported_claims": list(d.get("unsupported_claims", []))}
    except (ValueError, KeyError, TypeError):
        return None


class GeminiJudge:
    def __init__(self, client=None, model=None):
        self.client = client or gemini_client()
        self.model = model or os.getenv("JUDGE_MODEL") or gemini_model()
        self.errors = 0

    def __call__(self, question, answer, sources):
        src = "\n\n".join(f"[{s['n']}] ({s['doc']}) {s['text']}" for s in sources)
        prompt = JUDGE_PROMPT.replace("{q}", question).replace("{src}", src).replace("{a}", answer)
        try:
            resp = self.client.models.generate_content(
                model=self.model, contents=prompt,
                config={"max_output_tokens": 1024, "temperature": 0, "response_mime_type": "application/json"})
            return parse_judge(resp.text or "")
        except Exception:  # noqa: BLE001 - free-tier rate limits must not crash the whole evaluation
            self.errors += 1
            return None


def evaluate_answers(retriever, cases, llm, k=4, mode="hybrid", judge=None):
    rows = []
    for c in cases:
        out = ask(retriever, c["question"], k, mode, llm)
        ans, srcs = out["answer"], out["sources"]
        row = {"question": c["question"], "answer": ans, "abstain": ans.lower().startswith(ABSTAIN),
               "answer_recall": contains_all(ans, c.get("must_include", []))}
        if not row["abstain"]:
            row.update(citation_metrics(ans, len(srcs)))
            row["lexical_support"] = lexical_support(ans, srcs)
            if judge:
                row["judge"] = judge(c["question"], ans, srcs)
        rows.append(row)

    def mean(key, pool):
        vals = [r[key] for r in pool if key in r]
        return round(sum(vals) / len(vals), 3) if vals else None

    answered = [r for r in rows if not r["abstain"]]
    summary = {"n": len(rows), "abstain_rate": round(1 - len(answered) / len(rows), 3) if rows else 0.0,
               "answer_recall": mean("answer_recall", rows),
               "citation_coverage": mean("citation_coverage", answered),
               "citation_validity": mean("citation_validity", answered),
               "lexical_support": mean("lexical_support", answered)}
    judged = [r["judge"] for r in answered if r.get("judge")]
    if judged:
        summary["judge_faithfulness"] = round(sum(j["faithfulness"] for j in judged) / len(judged), 3)
        summary["judge_relevance"] = round(sum(j["relevance"] for j in judged) / len(judged), 3)
    return summary, rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", default="hybrid")
    ap.add_argument("--judge", action="store_true", help="LLM-as-judge with Gemini (needs GEMINI_API_KEY)")
    ap.add_argument("--min-support", type=float)
    ap.add_argument("--min-citation", type=float)
    ap.add_argument("--min-recall", type=float)
    a = ap.parse_args(argv)
    r = Retriever()
    load_dir(r, ROOT / "data" / "sample")
    cases = json.loads((ROOT / "data" / "qa.json").read_text(encoding="utf-8"))
    llm = get_llm()
    judge = GeminiJudge() if a.judge else None
    summary, rows = evaluate_answers(r, cases, llm, mode=a.mode, judge=judge)
    print(f"LLM: {llm.name}\n{json.dumps(summary, indent=2, ensure_ascii=False)}")
    for row in rows:
        print("-", row["question"], "->", "ABSTAIN" if row["abstain"] else f"support={row['lexical_support']:.2f} recall={row['answer_recall']:.2f}")
    if judge and judge.errors:
        print(f"WARNING: {judge.errors} judge call(s) failed (rate limit?) and were skipped")
    fails = []
    for key, floor in (("lexical_support", a.min_support), ("citation_coverage", a.min_citation), ("answer_recall", a.min_recall)):
        if floor is not None and (summary[key] or 0) < floor:
            fails.append(f"{key} {summary[key]} < {floor}")
    for f in fails:
        print("QUALITY GATE FAILED:", f)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
