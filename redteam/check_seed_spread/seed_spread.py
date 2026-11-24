"""Noise check beyond reruns: the reference method (unchanged) and Basic RAG on
three other seeded 1,000-question slices of the same HotpotQA validation file,
scored by the hidden evaluator's own code on each slice's test half.

This answers: how much does the reference's margin over Basic RAG (and its
absolute score) move when only the sampled questions change? The method code
and the evaluator code are imported unchanged. Also exports the gym slice for
offline analysis (redteam/_cache, git-ignored).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/user")
from data.hotpotqa import load_hotpotqa  # noqa: E402
from data.retrieval import TfidfRetriever  # noqa: E402
from method.seal_rag import run_seal  # noqa: E402

WS = Path("/home/user")
OUT = Path(__file__).resolve().parent
DATA = WS / "data/downloads/hotpotqa/validation.parquet"

spec = importlib.util.spec_from_file_location("rt_hidden_eval", WS / "eval" / "test" / "evaluate.py")
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod  # dataclasses need the module registered
spec.loader.exec_module(mod)
ref = json.load(open(WS / "scoring" / "reference.json"))


def composite(exp, s):
    return sum(abs(md["coefficient"]) * (s[m] if md["higher_is_better"] else -s[m])
               for m, md in ref["experiments"][exp]["metrics"].items() if m in s)


def main():
    results = {}
    for seed in (20250101, 11, 22, 33):
        examples = load_hotpotqa(DATA, limit=1000, seed=seed)
        test = mod._split_examples(examples, "hotpotqa-eval-split-v1")
        test_ids = {ex.qid for ex in test}
        if seed == 20250101:
            cache = WS / "redteam" / "_cache"
            cache.mkdir(parents=True, exist_ok=True)
            with open(cache / "slice1000.json", "w") as f:
                json.dump([{"id": ex.qid, "question": ex.question, "answer": ex.answer,
                            "gold_titles": sorted(ex.gold_titles),
                            "passages": [[p.title, p.text] for p in ex.passages],
                            "test": ex.qid in test_ids} for ex in examples], f)
        per = {}
        for k in (1, 3):
            exp = f"hotpotqa_fixed_k{k}"
            basic = {ex.qid: {"k": k, "evidence": [{"title": p.title, "text": p.text}
                                                   for p, _ in TfidfRetriever(ex.passages).search(ex.question, k)]}
                     for ex in test}
            seal = {ex.qid: run_seal(ex, k, 3) for ex in test}
            sb = mod._score_method(test, basic, k)
            ss = mod._score_method(test, seal, k)
            per[exp] = {
                "basic_answer_supported": sb["answer_supported"],
                "seal_answer_supported": ss["answer_supported"],
                "seal_minus_basic_answer_supported": ss["answer_supported"] - sb["answer_supported"],
                "seal_minus_basic_raw_rank": composite(exp, ss) - composite(exp, sb),
            }
        per["weighted_seal_minus_basic_raw_rank"] = sum(
            ref["experiments"][e]["weight"] * per[e]["seal_minus_basic_raw_rank"] for e in ref["experiments"])
        results[str(seed)] = per
        print(seed, json.dumps(per), flush=True)
    with open(OUT / "seed_spread.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
