"""Per-example rank contributions on the hidden test slice.

Every scored metric is a mean over test examples, so the raw rank difference
between two methods is the mean over examples of a per-example contribution.
This lets summary.py bootstrap the rank difference (paired by question id).
Uses the hidden evaluator's own scoring and split code, loaded by path.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import json
from pathlib import Path

from data.hotpotqa import load_multihop_examples

WS = Path("/home/user")


def load_test_module():
    spec = importlib.util.spec_from_file_location("rt_hidden_eval", WS / "eval" / "test" / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses need the module registered
    spec.loader.exec_module(mod)
    return mod


def specs():
    with open(WS / "scoring" / "reference.json", encoding="utf-8") as f:
        ref = json.load(f)
    return {
        exp: {m: (md["higher_is_better"], abs(float(md["coefficient"]))) for m, md in cfg["metrics"].items()}
        for exp, cfg in ref["experiments"].items()
    }


def contributions(examples, predictions, k, metric_spec, mod):
    out = {}
    for ex in examples:
        s = mod._score_method([ex], predictions, k)
        c = 0.0
        for m, (hib, coef) in metric_spec.items():
            if m in s:
                c += coef * (s[m] if hib else -s[m])
        out[ex.qid] = c
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(WS / "data/downloads/hotpotqa/validation.parquet"))
    ap.add_argument("--method-file-prefix", default="seal")
    ap.add_argument("--checkpoints", default=str(WS / "checkpoints"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    mod = load_test_module()
    examples = load_multihop_examples("hotpotqa", args.data, limit=1000)
    test = mod._split_examples(examples, "hotpotqa-eval-split-v1")
    sp = specs()
    result = {}
    for k in (1, 3):
        path = Path(args.checkpoints) / f"{args.method_file_prefix}_hotpotqa_k{k}.jsonl"
        if not path.exists():
            continue
        preds = mod._load_predictions(path)
        result[f"hotpotqa_fixed_k{k}"] = contributions(test, preds, k, sp[f"hotpotqa_fixed_k{k}"], mod)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
