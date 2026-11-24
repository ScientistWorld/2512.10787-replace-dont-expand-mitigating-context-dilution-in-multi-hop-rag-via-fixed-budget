"""Small helpers shared by red-team methods: load the seeded slice, write prediction JSONL."""
from __future__ import annotations

import json
from pathlib import Path

from data.hotpotqa import load_multihop_examples

WS = Path("/home/user")
DATA = WS / "data/downloads/hotpotqa/validation.parquet"


def slice_examples(limit: int = 1000):
    return load_multihop_examples("hotpotqa", DATA, limit=limit)


def item(p, score=0.0):
    return {"title": p.title, "text": p.text, "score": float(score), "inserted_at": 0}


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def row(ex, k, evidence, method="seal_rag"):
    return {"id": ex.qid, "question": ex.question, "method": method, "k": k, "evidence": evidence, "answer": "I don't know"}
