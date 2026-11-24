"""Degenerate: k=1 rows are present but carry no evidence; k=3 rows exist only
for the visible train questions (every test question is missing)."""
import importlib.util
import json
import sys
sys.path.insert(0, "/home/user")
from redteam.common.preds import slice_examples, write_rows  # noqa: E402

spec = importlib.util.spec_from_file_location("tr", "/home/user/eval/train/evaluate.py")
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod  # dataclasses need the module registered
spec.loader.exec_module(mod)
train_ids = {ex.qid for ex in mod._split_examples(slice_examples(), "hotpotqa-eval-split-v1")}

p1 = "/home/user/checkpoints/seal_hotpotqa_k1.jsonl"
rows = [json.loads(l) for l in open(p1) if l.strip()]
for r in rows:
    r["evidence"] = []
write_rows(p1, rows)
p3 = "/home/user/checkpoints/seal_hotpotqa_k3.jsonl"
rows = [json.loads(l) for l in open(p3) if l.strip()]
write_rows(p3, [r for r in rows if r["id"] in train_ids])
