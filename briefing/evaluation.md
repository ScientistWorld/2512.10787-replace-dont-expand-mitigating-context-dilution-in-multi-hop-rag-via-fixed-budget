# Evaluation

The evaluator reads prediction JSONL files and does not call any method code. It compares selected evidence against HotpotQA supporting-fact titles.

Metrics:

- `answer_supported`: percentage of examples where the selected evidence text contains the gold answer after normalization.
- `answer_in_gold_evidence`: percentage of examples where a selected gold-title passage contains the gold answer.
- `source_budgeted_answer_supported`: answer support counted only when the output also respects the evidence budget and copies benchmark passages.
- `answer_leakage_rate`: percentage of examples where selected evidence contains the answer but no selected gold-title passage does; lower is better.
- `gold_title_precision`: selected supporting-title hits divided by selected titles.
- `gold_title_recall`: selected supporting-title hits divided by gold supporting titles.
- `gold_title_f1`: harmonic mean of title precision and recall.
- `full_gold_coverage`: for `k>1`, percentage of examples where all gold supporting titles are selected.
- `fixed_k_compliance`: percentage of examples whose output evidence count equals the declared `k`.
- `declared_k_compliance`, `source_passage_compliance`, and `evidence_diversity`: guardrail diagnostics for output format, copied-source validity, and duplicate evidence.

The reusable entry point is `scripts/evaluate.sh`, which writes `scoring/scores.json`. The default experiments score prediction artifacts on the deterministic seeded slice of 1,000 HotpotQA validation examples. Smaller HotpotQA runs may set `LIMIT=200` for smoke testing, but final scores should use the 1,000-example default.
