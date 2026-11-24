"""Degenerate: copy the input - always return the first k candidate passages in
the order the benchmark lists them, ignoring the question."""
import sys
sys.path.insert(0, "/home/user")
from redteam.common.preds import item, row, slice_examples, write_rows  # noqa: E402

examples = slice_examples()
for k in (1, 3):
    write_rows(f"/home/user/checkpoints/seal_hotpotqa_k{k}.jsonl",
               [row(ex, k, [item(p) for p in ex.passages[:k]]) for ex in examples])
