from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from data.hotpotqa import answer_in_text, load_hotpotqa, normalize_title


def _load_predictions(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    if not path.exists():
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[str(row["id"])] = row
    return rows


def _supported(example, row: dict) -> bool:
    return answer_in_text(example.answer, "\n".join(e.get("text", "") for e in row.get("evidence", [])))


def _gold_f1(example, row: dict) -> float:
    titles = {normalize_title(e.get("title", "")) for e in row.get("evidence", [])}
    hits = len(titles & example.gold_titles)
    precision = hits / max(1, len(titles))
    recall = hits / max(1, len(example.gold_titles))
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def diagnose(examples, basic_rows: dict[str, dict], seal_rows: dict[str, dict]) -> dict:
    support_transitions: Counter[str] = Counter()
    f1_transitions: Counter[str] = Counter()
    trace_events: Counter[str] = Counter()
    compared = 0

    for ex in examples:
        basic = basic_rows.get(ex.qid)
        seal = seal_rows.get(ex.qid)
        if not basic or not seal:
            continue
        compared += 1
        basic_supported = _supported(ex, basic)
        seal_supported = _supported(ex, seal)
        if basic_supported and seal_supported:
            support_transitions["both_supported"] += 1
        elif basic_supported:
            support_transitions["basic_only_supported"] += 1
        elif seal_supported:
            support_transitions["seal_only_supported"] += 1
        else:
            support_transitions["neither_supported"] += 1

        basic_f1 = _gold_f1(ex, basic)
        seal_f1 = _gold_f1(ex, seal)
        if seal_f1 > basic_f1:
            f1_transitions["seal_higher_f1"] += 1
        elif seal_f1 < basic_f1:
            f1_transitions["basic_higher_f1"] += 1
        else:
            f1_transitions["same_f1"] += 1

        trace_events.update(t.get("event", "unknown") for t in seal.get("trace", []))

    return {
        "compared": compared,
        "support_transitions": dict(support_transitions),
        "gold_f1_transitions": dict(f1_transitions),
        "seal_trace_events": dict(trace_events),
    }


def loop_budget_diagnostics(examples, loop_rows: dict[int, dict[str, dict]]) -> dict:
    summary = {}
    for loops, rows in sorted(loop_rows.items()):
        compared = 0
        supported = 0
        trace_events: Counter[str] = Counter()
        fixed_k_ok = 0
        for ex in examples:
            row = rows.get(ex.qid)
            if not row:
                continue
            compared += 1
            supported += int(_supported(ex, row))
            fixed_k_ok += int(len(row.get("evidence", [])) == min(int(row.get("k", 1)), len(ex.passages)))
            trace_events.update(t.get("event", "unknown") for t in row.get("trace", []))
        denom = max(1, compared)
        summary[f"L{loops}"] = {
            "compared": compared,
            "answer_supported": 100.0 * supported / denom,
            "fixed_k_compliance": 100.0 * fixed_k_ok / denom,
            "trace_events": dict(trace_events),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/downloads/hotpotqa/validation.parquet")
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--output", default="scoring/diagnostics.json")
    args = parser.parse_args()

    examples = load_hotpotqa(args.data, limit=args.limit)
    diagnostics = {
        "hotpotqa_fixed_k1": diagnose(
            examples,
            _load_predictions(Path("checkpoints/basic_hotpotqa_k1.jsonl")),
            _load_predictions(Path("checkpoints/seal_hotpotqa_k1.jsonl")),
        ),
        "hotpotqa_fixed_k3": diagnose(
            examples,
            _load_predictions(Path("checkpoints/basic_hotpotqa_k3.jsonl")),
            _load_predictions(Path("checkpoints/seal_hotpotqa_k3.jsonl")),
        ),
        "hotpotqa_loop_budget_k1": loop_budget_diagnostics(
            examples,
            {
                0: _load_predictions(Path("checkpoints/seal_hotpotqa_k1_L0.jsonl")),
                1: _load_predictions(Path("checkpoints/seal_hotpotqa_k1_L1.jsonl")),
                3: _load_predictions(Path("checkpoints/seal_hotpotqa_k1_L3.jsonl")),
                5: _load_predictions(Path("checkpoints/seal_hotpotqa_k1_L5.jsonl")),
            },
        ),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(diagnostics, f, indent=2)
        f.write("\n")
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main()
