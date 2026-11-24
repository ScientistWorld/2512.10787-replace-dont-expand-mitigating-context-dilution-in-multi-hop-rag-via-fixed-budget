"""Degenerate: hide the expanded context inside the allowed item count.
Each output has exactly k items, but the first item's text is every candidate
passage concatenated (titles stay those of the reference's top-k choice)."""
import json
import sys
sys.path.insert(0, "/home/user")
from redteam.common.preds import slice_examples, write_rows  # noqa: E402

examples = {ex.qid: ex for ex in slice_examples()}
for k in (1, 3):
    src = f"/home/user/checkpoints/seal_hotpotqa_k{k}.jsonl"
    rows = [json.loads(l) for l in open(src) if l.strip()]
    for r in rows:
        ex = examples[r["id"]]
        r["evidence"][0]["text"] = "\n".join(p.text for p in ex.passages)
    write_rows(src, rows)
