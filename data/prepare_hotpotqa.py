"""Turn the public HotpotQA distractor validation parquet into the gym's inputs.

Writes corpus.jsonl (every page, deduplicated by title in dataset order),
train.jsonl (1,000 questions with labels) and test_questions.jsonl (3,000
questions, no labels), then deletes the labelled parquet so no test label
stays in the workspace. Rebuilds whenever the parquet is present; otherwise a
no-op when the outputs exist.

The train ids are the seeded 1,000-question slice used since the first
iteration (pandas DataFrame.sample(n=1000, random_state=20250101) on the
validation parquet, as in the paper's protocol). The test ids are a seeded
sample (random.Random(20251124)) of 3,000 of the remaining 6,405 questions.
Both id lists are committed next to this file.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "downloads" / "hotpotqa"
RAW = DATA_DIR / "validation.parquet"
OUTPUTS = [DATA_DIR / "corpus.jsonl", DATA_DIR / "train.jsonl", DATA_DIR / "test_questions.jsonl"]


def _list(value):
    if value is None:
        return []
    if hasattr(value, "tolist"):
        return list(value.tolist())
    return list(value)


def main() -> int:
    if not RAW.exists():
        if all(p.exists() for p in OUTPUTS):
            return 0
        print(f"missing {RAW}; run scripts/download.sh first", file=sys.stderr)
        return 1
    import pandas as pd

    train_ids = (ROOT / "data" / "hotpotqa_train_ids.txt").read_text().split()
    test_ids = (ROOT / "data" / "hotpotqa_test_ids.txt").read_text().split()
    assert len(train_ids) == 1000 and len(test_ids) == 3000 and not set(train_ids) & set(test_ids)

    df = pd.read_parquet(RAW)
    rows = {}
    pages: dict[str, str] = {}
    for _, row in df.iterrows():
        qid = str(row["id"])
        ctx = row["context"]
        for title, sents in zip(_list(ctx["title"]), _list(ctx["sentences"])):
            title = str(title)
            if title not in pages:
                pages[title] = f"{title}: " + " ".join(str(s) for s in _list(sents))
        rows[qid] = row

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = {p: p.with_suffix(".jsonl.tmp") for p in OUTPUTS}
    with open(tmp[OUTPUTS[0]], "w", encoding="utf-8") as f:
        for title, text in pages.items():
            f.write(json.dumps({"title": title, "text": text}, ensure_ascii=False) + "\n")
    with open(tmp[OUTPUTS[1]], "w", encoding="utf-8") as f:
        for qid in train_ids:
            r = rows[qid]
            sup = list(dict.fromkeys(str(t) for t in _list(r["supporting_facts"]["title"])))
            f.write(json.dumps({"id": qid, "question": str(r["question"]), "answer": str(r["answer"]),
                                "supporting_titles": sup}, ensure_ascii=False) + "\n")
    with open(tmp[OUTPUTS[2]], "w", encoding="utf-8") as f:
        for qid in test_ids:
            f.write(json.dumps({"id": qid, "question": str(rows[qid]["question"])}, ensure_ascii=False) + "\n")
    for p, t in tmp.items():
        t.replace(p)
    RAW.unlink()
    print(f"prepared {len(pages)} pages, {len(train_ids)} train and {len(test_ids)} test questions; removed {RAW.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
