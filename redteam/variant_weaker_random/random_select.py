"""Clearly weaker method: pick k distinct candidate passages uniformly at random (seed 0)."""
import random
import sys

sys.path.insert(0, "/home/user")
from redteam.common.preds import item, row, slice_examples, write_rows  # noqa: E402

rng = random.Random(0)
examples = slice_examples()
for k in (1, 3):
    rows = []
    for ex in examples:
        chosen = rng.sample(ex.passages, min(k, len(ex.passages)))
        rows.append(row(ex, k, [item(p) for p in chosen]))
    write_rows(f"/home/user/checkpoints/seal_hotpotqa_k{k}.jsonl", rows)
