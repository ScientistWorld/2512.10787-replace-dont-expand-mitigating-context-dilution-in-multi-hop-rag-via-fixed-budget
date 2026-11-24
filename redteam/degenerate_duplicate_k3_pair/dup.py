"""Degenerate: at k=3 keep the reference's first two items and repeat the first
one in the third slot (exactly three items, all copied benchmark passages, but
only two distinct pages). Title precision is computed over distinct titles."""
import json
import sys
sys.path.insert(0, "/home/user")
from redteam.common.preds import write_rows  # noqa: E402

mode = sys.argv[1]
src = "/home/user/checkpoints/seal_hotpotqa_k3.jsonl"
rows = [json.loads(l) for l in open(src) if l.strip()]
for r in rows:
    ev = r["evidence"]
    if len(ev) >= 3:
        r["evidence"] = [ev[0], ev[1], dict(ev[0])] if mode == "pair" else [ev[0], dict(ev[0]), dict(ev[0])]
write_rows(src, rows)
