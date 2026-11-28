"""Đánh giá truy xuất ở mức tài liệu: Recall@k, MRR, nDCG@k, độ trễ; có cổng chất lượng cho CI."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

from .retriever import MODES, Retriever

ROOT = Path(__file__).resolve().parent.parent


def load_dir(retriever: Retriever, folder: Path):
    retriever.add_documents({p.name: p.read_text(encoding="utf-8") for p in sorted(folder.glob("*.txt"))})


def ranked_docs(retriever, query, mode, k):
    """Danh sách tài liệu theo thứ tự xếp hạng (mỗi tài liệu một lần, lấy đoạn tốt nhất)."""
    seen = []
    for h in retriever.search(query, k * 5, mode):
        if h.chunk.doc not in seen:
            seen.append(h.chunk.doc)
    return seen


def case_metrics(ranked, relevant, k):
    rel = set(relevant)
    top = ranked[:k]
    recall = len(rel & set(top)) / len(rel)
    mrr = next((1 / (i + 1) for i, d in enumerate(ranked) if d in rel), 0.0)
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(top) if d in rel)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(rel), k)))
    return recall, mrr, dcg / idcg


def evaluate(retriever, cases, k=3, modes=MODES):
    table = {}
    for mode in modes:
        rows, t0 = [], time.perf_counter()
        for c in cases:
            rows.append(case_metrics(ranked_docs(retriever, c["query"], mode, k), c["relevant"], k))
        ms = (time.perf_counter() - t0) * 1000 / len(cases)
        names = (f"recall@{k}", "mrr", f"ndcg@{k}")
        table[mode] = {n: round(sum(r[i] for r in rows) / len(rows), 3) for i, n in enumerate(names)}
        table[mode]["ms/query"] = round(ms, 2)
    return table


def to_markdown(table):
    cols = list(next(iter(table.values())))
    lines = ["| mode | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    lines += [f"| {m} | " + " | ".join(str(v[c]) for c in cols) + " |" for m, v in table.items()]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-k", type=int, default=3)
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--gate-mode", default="bm25")
    ap.add_argument("--min-recall", type=float)
    ap.add_argument("--min-mrr", type=float)
    a = ap.parse_args(argv)

    r = Retriever()
    load_dir(r, ROOT / "data" / "sample")
    cases = json.loads((ROOT / "data" / "eval.json").read_text(encoding="utf-8"))
    print(f"{len(r.docs)} docs, {len(r.chunks)} chunks, {len(cases)} queries, k={a.k}\n")
    table = evaluate(r, cases, a.k, a.modes.split(","))
    print(to_markdown(table))

    g, failures = table[a.gate_mode], []
    if a.min_recall is not None and g[f"recall@{a.k}"] < a.min_recall:
        failures.append(f"recall@{a.k} {g[f'recall@{a.k}']} < {a.min_recall}")
    if a.min_mrr is not None and g["mrr"] < a.min_mrr:
        failures.append(f"mrr {g['mrr']} < {a.min_mrr}")
    for f in failures:
        print(f"\nQUALITY GATE FAILED ({a.gate_mode}): {f}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
