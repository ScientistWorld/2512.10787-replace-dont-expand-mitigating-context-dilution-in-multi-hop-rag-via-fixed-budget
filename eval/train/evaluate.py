from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from data.hotpotqa import answer_in_text, load_multihop_examples, normalize_title


SLICE_NAME = "train"
FIXED_RE = re.compile(r"(?P<prefix>.+)_hotpotqa_k(?P<k>[13])\.jsonl$")
LOOP_RE = re.compile(r"(?P<prefix>.+)_hotpotqa_k1_L(?P<loops>\d+)\.jsonl$")


@dataclass(frozen=True)
class Artifact:
    experiment: str
    method_key: str
    path: Path
    expected_k: int


def _load_predictions(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[str(row["id"])] = row
    return rows


def _method_name(path: Path, fallback_prefix: str) -> str:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                return str(row.get("method") or fallback_prefix)
    return fallback_prefix


def _split_examples(examples, seed: str):
    ranked = sorted(
        examples,
        key=lambda ex: hashlib.sha256(f"{seed}:{ex.qid}".encode("utf-8")).hexdigest(),
    )
    midpoint = len(ranked) // 2
    return ranked[:midpoint]


def _discover_artifacts(prediction_glob: str) -> list[Artifact]:
    artifacts: list[Artifact] = []
    for path_str in sorted(glob.glob(prediction_glob)):
        path = Path(path_str)
        if not path.is_file():
            continue
        loop_match = LOOP_RE.fullmatch(path.name)
        if loop_match:
            method = _method_name(path, loop_match.group("prefix"))
            loops = int(loop_match.group("loops"))
            artifacts.append(
                Artifact(
                    experiment="hotpotqa_loop_budget_k1",
                    method_key=f"{method}_L{loops}",
                    path=path,
                    expected_k=1,
                )
            )
            continue

        fixed_match = FIXED_RE.fullmatch(path.name)
        if fixed_match:
            k = int(fixed_match.group("k"))
            method = _method_name(path, fixed_match.group("prefix"))
            artifacts.append(
                Artifact(
                    experiment=f"hotpotqa_fixed_k{k}",
                    method_key=method,
                    path=path,
                    expected_k=k,
                )
            )
    return artifacts


def _score_method(examples, predictions: dict[str, dict], expected_k: int) -> dict[str, float]:
    answer_supported = []
    precisions = []
    recalls = []
    f1s = []
    fixed_k_ok = []

    for ex in examples:
        row = predictions.get(ex.qid)
        if row is None:
            answer_supported.append(0.0)
            precisions.append(0.0)
            recalls.append(0.0)
            f1s.append(0.0)
            fixed_k_ok.append(0.0)
            continue

        evidence = row.get("evidence", [])
        pred_titles = {normalize_title(e.get("title", "")) for e in evidence}
        hits = len(pred_titles & ex.gold_titles)
        precision = hits / max(1, len(pred_titles))
        recall = hits / max(1, len(ex.gold_titles))
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        context = "\n".join(e.get("text", "") for e in evidence)
        required_k = min(expected_k, len(ex.passages))

        answer_supported.append(1.0 if answer_in_text(ex.answer, context) else 0.0)
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        fixed_k_ok.append(1.0 if len(evidence) == required_k else 0.0)

    n = max(1, len(examples))
    return {
        "answer_supported": 100.0 * sum(answer_supported) / n,
        "gold_title_precision": 100.0 * sum(precisions) / n,
        "gold_title_recall": 100.0 * sum(recalls) / n,
        "gold_title_f1": 100.0 * sum(f1s) / n,
        "fixed_k_compliance": 100.0 * sum(fixed_k_ok) / n,
    }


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
    return {"experiments": experiments}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/downloads/hotpotqa/validation.parquet")
    parser.add_argument("--prediction-glob", default="checkpoints/*_hotpotqa_k*.jsonl")
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--split-seed", default="hotpotqa-eval-split-v1")
    parser.add_argument("--output", default="scoring/scores_train.json")
    args = parser.parse_args()

    examples = load_multihop_examples("hotpotqa", args.data, limit=args.limit)
    slice_examples = _split_examples(examples, args.split_seed)
    scores = _build_scores(slice_examples, _discover_artifacts(args.prediction_glob))

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2)
        f.write("\n")
    print(f"{SLICE_NAME} examples: {len(slice_examples)}")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
