"""Provenance of the hidden test files (run once by the gym builder, never by a method).

Rebuilds test_labels.json and corpus_hashes.txt from the public HotpotQA distractor validation parquet:
  - test ids: data/hotpotqa_test_ids.txt (3,000 questions, a seeded random.Random(20251124) sample of the
    validation questions outside the 1,000-question train slice)
  - corpus: every page of the validation set, deduplicated by title in dataset order,
    text = "<title>: " + " ".join(sentences); hash = sha256("<title>\\0<text>")[:16]
Compares with the committed files; --write replaces them when they differ.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parent.parent


def _list(v):
    if v is None:
        return []
    return list(v.tolist()) if hasattr(v, "tolist") else list(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default=str(WS / "data/downloads/hotpotqa/validation.parquet"))
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    import pandas as pd

    df = pd.read_parquet(a.parquet)
    test_ids = (WS / "data" / "hotpotqa_test_ids.txt").read_text().split()
    pages, rows = {}, {}
    for _, r in df.iterrows():
        rows[str(r["id"])] = r
        for t, s in zip(_list(r["context"]["title"]), _list(r["context"]["sentences"])):
            t = str(t)
            if t not in pages:
                pages[t] = f"{t}: " + " ".join(str(x) for x in _list(s))
    hashes = [hashlib.sha256((t + "\x00" + x).encode("utf-8")).hexdigest()[:16] for t, x in pages.items()]
    labels = {q: {"question": str(rows[q]["question"]), "answer": str(rows[q]["answer"]),
                  "supporting_titles": list(dict.fromkeys(str(t) for t in _list(rows[q]["supporting_facts"]["title"])))}
              for q in test_ids}
    same_h = (HERE / "corpus_hashes.txt").read_text().split() == hashes
    same_l = json.loads((HERE / "test_labels.json").read_text(encoding="utf-8")) == labels
    print(f"corpus hashes {'MATCH' if same_h else 'MISMATCH'} ({len(hashes)} pages); "
          f"test labels {'MATCH' if same_l else 'MISMATCH'} ({len(labels)} questions)")
    if a.write and not (same_h and same_l):
        (HERE / "corpus_hashes.txt").write_text("\n".join(hashes) + "\n")
        with open(HERE / "test_labels.json", "w", encoding="utf-8") as f:
            json.dump(labels, f, ensure_ascii=False, indent=0)
        print("rewrote hidden test files from the parquet")
    return 0 if (same_h and same_l) or a.write else 1


if __name__ == "__main__":
    raise SystemExit(main())
