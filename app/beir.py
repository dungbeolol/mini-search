"""Loader for BEIR-format datasets: corpus.jsonl, queries.jsonl, qrels/<split>.tsv."""
import csv
import json
from pathlib import Path


def load_beir(folder, split: str = "test"):
    folder = Path(folder)
    docs = {}
    with open(folder / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                title = (d.get("title") or "").strip()
                text = (d.get("text") or "").strip()
                docs[str(d["_id"])] = f"{title}. {text}" if title and text else (title or text)
    queries = {}
    with open(folder / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                q = json.loads(line)
                queries[str(q["_id"])] = q["text"]
    rel = {}
    with open(folder / "qrels" / f"{split}.tsv", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if float(row["score"]) > 0 and str(row["corpus-id"]) in docs:
                rel.setdefault(str(row["query-id"]), []).append(str(row["corpus-id"]))
    cases = [{"query": queries[q], "relevant": ids} for q, ids in rel.items() if q in queries]
    return docs, cases
