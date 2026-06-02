# Evaluation Targets

## Primary: hotpotqa_fixed_k1

Tests whether a system can select answer-supporting evidence for multi-hop HotpotQA questions under a single visible evidence slot.

- **Primary metric:** `answer_supported` (higher is better)
- **Benefit metrics:** `gold_title_precision`, `gold_title_recall`, `gold_title_f1` (higher is better)
- **Constraint metric:** `fixed_k_compliance` (higher is better)
- **How to run:** `bash scripts/evaluate.sh`
