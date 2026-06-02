from __future__ import annotations

import argparse
import json
from pathlib import Path

from data.hotpotqa import answer_in_text, load_multihop_examples, normalize_title


def _load_predictions(path: Path) -> dict[str, dict]:
    rows = {}
    if not path.exists():
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[str(row["id"])] = row
    return rows


def _score_method(examples, predictions: dict[str, dict]) -> dict[str, float]:
    precisions = []
    recalls = []
    f1s = []
    answer_supported = []
    fixed_k_ok = []
    for ex in examples:
        row = predictions.get(ex.qid)
        if row is None:
            continue
        evidence = row.get("evidence", [])
        pred_titles = {normalize_title(e.get("title", "")) for e in evidence}
        hits = len(pred_titles & ex.gold_titles)
        precision = hits / max(1, len(pred_titles))
        recall = hits / max(1, len(ex.gold_titles))
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        context = "\n".join(e.get("text", "") for e in evidence)
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        answer_supported.append(1.0 if answer_in_text(ex.answer, context) else 0.0)
        expected_k = min(int(row.get("k", len(evidence))), len(ex.passages))
        fixed_k_ok.append(1.0 if len(evidence) == expected_k else 0.0)
    n = max(1, len(precisions))
    return {
        "answer_supported": 100.0 * sum(answer_supported) / n,
        "gold_title_precision": 100.0 * sum(precisions) / n,
        "gold_title_recall": 100.0 * sum(recalls) / n,
        "gold_title_f1": 100.0 * sum(f1s) / n,
        "fixed_k_compliance": 100.0 * sum(fixed_k_ok) / n,
    }


def _fixed_k_experiment(examples, name: str, basic_path: Path, seal_path: Path) -> tuple[str, dict] | None:
    results = {}
    if basic_path.exists():
        results["basic_rag"] = _score_method(examples, _load_predictions(basic_path))
    if seal_path.exists():
        results["seal_rag"] = _score_method(examples, _load_predictions(seal_path))
    if not results:
        return None
    return name, {"results": results}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/downloads/hotpotqa/validation.parquet")
    parser.add_argument("--twiki-data", default="data/downloads/2wikimultihopqa/dev.json")
    parser.add_argument("--basic", default="checkpoints/basic_hotpotqa_k1.jsonl")
    parser.add_argument("--seal", default="checkpoints/seal_hotpotqa_k1.jsonl")
    parser.add_argument("--basic-k3", default="checkpoints/basic_hotpotqa_k3.jsonl")
    parser.add_argument("--seal-k3", default="checkpoints/seal_hotpotqa_k3.jsonl")
    parser.add_argument("--twiki-basic-k1", default="checkpoints/basic_2wiki_k1.jsonl")
    parser.add_argument("--twiki-seal-k1", default="checkpoints/seal_2wiki_k1.jsonl")
    parser.add_argument("--twiki-basic-k3", default="checkpoints/basic_2wiki_k3.jsonl")
    parser.add_argument("--twiki-seal-k3", default="checkpoints/seal_2wiki_k3.jsonl")
    parser.add_argument("--twiki-basic-k5", default="checkpoints/basic_2wiki_k5.jsonl")
    parser.add_argument("--twiki-seal-k5", default="checkpoints/seal_2wiki_k5.jsonl")
    parser.add_argument(
        "--include-2wiki",
        action="store_true",
        help="Score optional exploratory 2WikiMultiHopQA artifacts. Disabled by default because the accepted benchmark contract is HotpotQA-only.",
    )
    parser.add_argument("--seal-l0", default="checkpoints/seal_hotpotqa_k1_L0.jsonl")
    parser.add_argument("--seal-l1", default="checkpoints/seal_hotpotqa_k1_L1.jsonl")
    parser.add_argument("--seal-l3", default="checkpoints/seal_hotpotqa_k1_L3.jsonl")
    parser.add_argument("--seal-l5", default="checkpoints/seal_hotpotqa_k1_L5.jsonl")
    parser.add_argument(
        "--include-loop-budget",
        action="store_true",
        help="Score the exploratory HotpotQA loop-budget artifacts. Disabled by default because the accepted benchmark contract is fixed-budget k=1/k=3.",
    )
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--output", default="scoring/scores.json")
    args = parser.parse_args()

    examples = load_multihop_examples("hotpotqa", args.data, limit=args.limit)
    experiments = {}
    for name, basic_path, seal_path in [
        ("hotpotqa_fixed_k1", Path(args.basic), Path(args.seal)),
        ("hotpotqa_fixed_k3", Path(args.basic_k3), Path(args.seal_k3)),
    ]:
        experiment = _fixed_k_experiment(examples, name, basic_path, seal_path)
        if experiment is not None:
            experiments[experiment[0]] = experiment[1]
    if args.include_loop_budget:
        loop_results = {}
        for loops, path in [
            (0, Path(args.seal_l0)),
            (1, Path(args.seal_l1)),
            (3, Path(args.seal_l3)),
            (5, Path(args.seal_l5)),
        ]:
            if path.exists():
                loop_results[f"seal_rag_L{loops}"] = _score_method(examples, _load_predictions(path))
        if loop_results:
            experiments["hotpotqa_loop_budget_k1"] = {"results": loop_results}
    twiki_data = Path(args.twiki_data)
    if args.include_2wiki and twiki_data.exists():
        twiki_examples = load_multihop_examples("2wiki", twiki_data, limit=200)
        for name, basic_path, seal_path in [
            ("2wiki_fixed_k1", Path(args.twiki_basic_k1), Path(args.twiki_seal_k1)),
            ("2wiki_fixed_k3", Path(args.twiki_basic_k3), Path(args.twiki_seal_k3)),
            ("2wiki_fixed_k5", Path(args.twiki_basic_k5), Path(args.twiki_seal_k5)),
        ]:
            experiment = _fixed_k_experiment(twiki_examples, name, basic_path, seal_path)
            if experiment is not None:
                experiments[experiment[0]] = experiment[1]
    scores = {"experiments": experiments}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2)
        f.write("\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
