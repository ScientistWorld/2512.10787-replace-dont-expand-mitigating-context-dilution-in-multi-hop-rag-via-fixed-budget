from __future__ import annotations

import argparse
import glob
import json
import re
from dataclasses import dataclass
from pathlib import Path

from data.hotpotqa import answer_in_text, load_multihop_examples, normalize_title


FIXED_RE = re.compile(r"(?P<prefix>.+)_hotpotqa_k(?P<k>[13])\.jsonl$")


@dataclass(frozen=True)
class Artifact:
    experiment: str
    method_key: str
    path: Path
    expected_k: int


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


def _declares_expected_k(row: dict, expected_k: int) -> bool:
    try:
        return int(row.get("k", -1)) == expected_k
    except (TypeError, ValueError):
        return False


def _method_name(path: Path, fallback_prefix: str) -> str:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                return str(row.get("method") or fallback_prefix)
    return fallback_prefix


def _discover_artifacts(prediction_glob: str) -> list[Artifact]:
    artifacts: list[Artifact] = []
    for path_str in sorted(glob.glob(prediction_glob)):
        path = Path(path_str)
        if not path.is_file():
            continue
        fixed_match = FIXED_RE.fullmatch(path.name)
        if fixed_match is None:
            continue
        k = int(fixed_match.group("k"))
        artifacts.append(
            Artifact(
                experiment=f"hotpotqa_fixed_k{k}",
                method_key=_method_name(path, fixed_match.group("prefix")),
                path=path,
                expected_k=k,
            )
        )
    return artifacts


def _score_method(examples, predictions: dict[str, dict], expected_k: int) -> dict[str, float]:
    answer_supported = []
    answer_in_gold_evidence = []
    source_budgeted_answer_supported = []
    answer_leakage_rate = []
    precisions = []
    recalls = []
    f1s = []
    full_gold_coverage = []
    fixed_k_ok = []
    declared_k_ok = []
    source_passage_ok = []
    diversity = []
    for ex in examples:
        row = predictions.get(ex.qid)
        if row is None:
            answer_supported.append(0.0)
            answer_in_gold_evidence.append(0.0)
            source_budgeted_answer_supported.append(0.0)
            answer_leakage_rate.append(0.0)
            precisions.append(0.0)
            recalls.append(0.0)
            f1s.append(0.0)
            full_gold_coverage.append(0.0)
            fixed_k_ok.append(0.0)
            declared_k_ok.append(0.0)
            source_passage_ok.append(0.0)
            diversity.append(0.0)
            continue

        evidence = row.get("evidence", [])
        pred_titles = [normalize_title(e.get("title", "")) for e in evidence]
        pred_title_set = set(pred_titles)
        hits = len(pred_title_set & ex.gold_titles)
        precision = hits / max(1, len(pred_title_set))
        recall = hits / max(1, len(ex.gold_titles))
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        context = "\n".join(e.get("text", "") for e in evidence)
        gold_context = "\n".join(
            e.get("text", "") for e in evidence if normalize_title(e.get("title", "")) in ex.gold_titles
        )
        source_passages = {(normalize_title(p.title), p.text) for p in ex.passages}
        required_k = min(expected_k, len(ex.passages))
        valid_source_budget = len(evidence) == required_k and all(
            (normalize_title(e.get("title", "")), e.get("text", "")) in source_passages for e in evidence
        )
        has_answer = answer_in_text(ex.answer, context)
        has_gold_answer = answer_in_text(ex.answer, gold_context)

        answer_supported.append(1.0 if has_answer else 0.0)
        answer_in_gold_evidence.append(1.0 if has_gold_answer else 0.0)
        source_budgeted_answer_supported.append(1.0 if has_answer and valid_source_budget else 0.0)
        answer_leakage_rate.append(1.0 if has_answer and not has_gold_answer else 0.0)
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        full_gold_coverage.append(1.0 if ex.gold_titles <= pred_title_set else 0.0)
        fixed_k_ok.append(1.0 if len(evidence) == required_k else 0.0)
        declared_k_ok.append(1.0 if _declares_expected_k(row, expected_k) else 0.0)
        source_passage_ok.append(1.0 if valid_source_budget else 0.0)
        diversity.append(len(pred_title_set) / max(1, len(evidence)))

    n = max(1, len(examples))
    scores = {
        "answer_supported": 100.0 * sum(answer_supported) / n,
        "answer_in_gold_evidence": 100.0 * sum(answer_in_gold_evidence) / n,
        "source_budgeted_answer_supported": 100.0 * sum(source_budgeted_answer_supported) / n,
        "answer_leakage_rate": 100.0 * sum(answer_leakage_rate) / n,
        "gold_title_precision": 100.0 * sum(precisions) / n,
        "gold_title_recall": 100.0 * sum(recalls) / n,
        "gold_title_f1": 100.0 * sum(f1s) / n,
        "fixed_k_compliance": 100.0 * sum(fixed_k_ok) / n,
        "declared_k_compliance": 100.0 * sum(declared_k_ok) / n,
        "source_passage_compliance": 100.0 * sum(source_passage_ok) / n,
        "evidence_diversity": 100.0 * sum(diversity) / n,
    }
    if expected_k > 1:
        scores["full_gold_coverage"] = 100.0 * sum(full_gold_coverage) / n
    return scores


def _build_scores(examples, artifacts: list[Artifact]) -> dict:
    experiments: dict[str, dict] = {}
    for artifact in artifacts:
        experiment = experiments.setdefault(artifact.experiment, {"results": {}})
        if artifact.method_key in experiment["results"]:
            raise ValueError(
                f"duplicate artifact for {artifact.experiment}/{artifact.method_key}: {artifact.path}"
            )
        experiment["results"][artifact.method_key] = _score_method(
            examples,
            _load_predictions(artifact.path),
            artifact.expected_k,
        )
    return experiments


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/downloads/hotpotqa/validation.parquet")
    parser.add_argument("--twiki-data", default="data/downloads/2wikimultihopqa/dev.json")
    parser.add_argument(
        "--prediction-glob",
        default="checkpoints/*_hotpotqa_k*.jsonl",
        help="Prediction artifacts to score. Files must be named <prefix>_hotpotqa_k1.jsonl or <prefix>_hotpotqa_k3.jsonl.",
    )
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
    experiments = _build_scores(examples, _discover_artifacts(args.prediction_glob))
    if args.include_loop_budget:
        loop_results = {}
        for loops, path in [
            (0, Path(args.seal_l0)),
            (1, Path(args.seal_l1)),
            (3, Path(args.seal_l3)),
            (5, Path(args.seal_l5)),
        ]:
            if path.exists():
                loop_results[f"seal_rag_L{loops}"] = _score_method(examples, _load_predictions(path), 1)
        if loop_results:
            experiments["hotpotqa_loop_budget_k1"] = {"results": loop_results}
    twiki_data = Path(args.twiki_data)
    if args.include_2wiki and twiki_data.exists():
        twiki_examples = load_multihop_examples("2wiki", twiki_data, limit=200)
        for name, basic_path, seal_path, expected_k in [
            ("2wiki_fixed_k1", Path(args.twiki_basic_k1), Path(args.twiki_seal_k1), 1),
            ("2wiki_fixed_k3", Path(args.twiki_basic_k3), Path(args.twiki_seal_k3), 3),
            ("2wiki_fixed_k5", Path(args.twiki_basic_k5), Path(args.twiki_seal_k5), 5),
        ]:
            experiment = _fixed_k_experiment(twiki_examples, name, basic_path, seal_path, expected_k)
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
