# Evaluation Targets

## Primary: hotpotqa_fixed_k1

Tests whether a system can select answer-supporting evidence for multi-hop HotpotQA questions under a single visible evidence slot.

- **Primary metric:** `answer_supported` (higher is better)
- **Benefit metrics:** `answer_in_gold_evidence`, `source_budgeted_answer_supported`, `gold_title_precision`, `gold_title_recall`, `gold_title_f1` (higher is better)
- **Constraint and guardrail metrics:** `fixed_k_compliance`, `declared_k_compliance`, `source_passage_compliance`, `evidence_diversity` (higher is better), and `answer_leakage_rate` (lower is better)
- **How to run:** `bash scripts/evaluate.sh`

## Extension: hotpotqa_fixed_k3

Tests the same fixed-budget evidence assembly problem with three visible evidence slots, matching the paper's standard HotpotQA setting after the strict `k=1` bottleneck.

- **Primary metric:** `answer_supported` (higher is better)
- **Benefit metrics:** `answer_in_gold_evidence`, `source_budgeted_answer_supported`, `gold_title_precision`, `gold_title_recall`, `gold_title_f1`, `full_gold_coverage` (higher is better)
- **Constraint and guardrail metrics:** `fixed_k_compliance`, `declared_k_compliance`, `source_passage_compliance`, `evidence_diversity` (higher is better), and `answer_leakage_rate` (lower is better)
- **How to run:** `K_VALUES="1 3" bash scripts/reproduce.sh`
