"""Retrieval evaluation at document level: Recall@k, MRR, nDCG@k, latency, with CI quality gates."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

from .beir import load_beir
from .retriever import MODES, Retriever

ROOT = Path(__file__).resolve().parent.parent


def load_dir(retriever: Retriever, folder: Path):
    retriever.add_documents({p.name: p.read_text(encoding="utf-8") for p in sorted(folder.glob("*.txt"))})


def ranked_docs(retriever, query, mode, k):
    seen = []
    for h in retriever.search(query, max(k * 10, 50), mode):
        if h.chunk.doc not in seen:
            seen.append(h.chunk.doc)
    return seen


def case_metrics(ranked, relevant, k):
    rel = set(relevant)
    if not rel or k <= 0:
        return 0.0, 0.0, 0.0
    top = ranked[:k]
    recall = len(rel & set(top)) / len(rel)
    mrr = next((1 / (i + 1) for i, d in enumerate(ranked) if d in rel), 0.0)
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(top) if d in rel)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(rel), k)))
    return recall, mrr, dcg / idcg


def evaluate(retriever, cases, k=3, modes=MODES):
    table = {}
    names = (f"recall@{k}", "mrr", f"ndcg@{k}")
    for mode in modes:
        if not cases:
            table[mode] = {n: 0.0 for n in names}
            table[mode]["ms/query"] = 0.0
            continue
        rows, t0 = [], time.perf_counter()
        for c in cases:
            rows.append(case_metrics(ranked_docs(retriever, c["query"], mode, k), c["relevant"], k))
        ms = (time.perf_counter() - t0) * 1000 / len(cases)
        table[mode] = {n: round(sum(r[i] for r in rows) / len(rows), 3) for i, n in enumerate(names)}
        table[mode]["ms/query"] = round(ms, 2)
    return table


def to_markdown(table):
    if not table:
        return ""
    cols = list(next(iter(table.values())))
    lines = ["| mode | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    lines += [f"| {m} | " + " | ".join(str(v[c]) for c in cols) + " |" for m, v in table.items()]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--beir", help="folder of a BEIR dataset (default: bundled sample)")
    ap.add_argument("--split", default="test")
    ap.add_argument("-k", type=int, default=3)
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--gate-mode", default="hybrid")
    ap.add_argument("--min-recall", type=float)
    ap.add_argument("--min-mrr", type=float)
    a = ap.parse_args(argv)

    r = Retriever()
    if a.beir:
        docs, cases = load_beir(a.beir, a.split)
        r.add_documents(docs)
    else:
        load_dir(r, ROOT / "data" / "sample")
        cases = json.loads((ROOT / "data" / "eval.json").read_text(encoding="utf-8"))
    modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    print(f"{len(r.docs)} docs, {len(r.chunks)} chunks, {len(cases)} queries, k={a.k}\n")
    table = evaluate(r, cases, a.k, modes)
    print(to_markdown(table))

    if a.min_recall is not None or a.min_mrr is not None:
        if a.gate_mode not in table:
            print(f"\nQUALITY GATE ERROR: gate-mode {a.gate_mode!r} not in evaluated modes {list(table)}")
            return 1
        g, failures = table[a.gate_mode], []
        if a.min_recall is not None and g[f"recall@{a.k}"] < a.min_recall:
            failures.append(f"recall@{a.k} {g[f'recall@{a.k}']} < {a.min_recall}")
        if a.min_mrr is not None and g["mrr"] < a.min_mrr:
            failures.append(f"mrr {g['mrr']} < {a.min_mrr}")
        for f in failures:
            print(f"\nQUALITY GATE FAILED ({a.gate_mode}): {f}")
        return 1 if failures else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
