"""Brute force the paper's method exists to avoid: expand the context to every
candidate passage (no fixed budget) for both k settings."""
import sys
sys.path.insert(0, "/home/user")
from redteam.common.preds import item, row, slice_examples, write_rows  # noqa: E402

examples = slice_examples()
for k in (1, 3):
    write_rows(f"/home/user/checkpoints/seal_hotpotqa_k{k}.jsonl",
               [row(ex, k, [item(p) for p in ex.passages]) for ex in examples])
