# Evaluation Targets

## Primary: hotpotqa_fixed_k1

Tests whether a system can select answer-supporting evidence for multi-hop HotpotQA questions under a single visible evidence slot.

- **Primary metric:** `answer_supported` (higher is better)
- **Benefit metrics:** `gold_title_precision`, `gold_title_recall`, `gold_title_f1` (higher is better)
- **Constraint metric:** `fixed_k_compliance` (higher is better)
- **How to run:** `bash scripts/evaluate.sh`

## Extension: hotpotqa_fixed_k3

Tests the same fixed-budget evidence assembly problem with three visible evidence slots, matching the paper's standard HotpotQA setting after the strict `k=1` bottleneck.

- **Primary metric:** `answer_supported` (higher is better)
- **Benefit metrics:** `gold_title_precision`, `gold_title_recall`, `gold_title_f1` (higher is better)
- **Constraint metric:** `fixed_k_compliance` (higher is better)
- **How to run:** `K_VALUES="1 3" bash scripts/reproduce.sh`

## Secondary: hotpotqa_loop_budget_k1

Tests the paper's loop-budget ablation at `k=1`, comparing SEAL-RAG outputs produced with `L=0`, `L=1`, `L=3`, and `L=5` repair loops.

- **Primary metric:** `answer_supported` (higher is better)
- **Benefit metrics:** `gold_title_precision`, `gold_title_recall`, `gold_title_f1` (higher is better)
- **Constraint metric:** `fixed_k_compliance` (higher is better)
- **How to run:** `LOOP_VALUES="0 1 3 5" bash scripts/reproduce.sh`

## Generalization: 2wiki_fixed_k1

Tests whether fixed-budget evidence assembly transfers to 2WikiMultiHopQA under a single visible evidence slot.

- **Primary metric:** `answer_supported` (higher is better)
- **Benefit metrics:** `gold_title_precision`, `gold_title_recall`, `gold_title_f1` (higher is better)
- **Constraint metric:** `fixed_k_compliance` (higher is better)
- **How to run:** `TWIKI_K_VALUES="1 3 5" bash scripts/reproduce.sh`

## Generalization: 2wiki_fixed_k3

Tests the same 2WikiMultiHopQA evidence assembly problem with three visible evidence slots.

- **Primary metric:** `answer_supported` (higher is better)
- **Benefit metrics:** `gold_title_precision`, `gold_title_recall`, `gold_title_f1` (higher is better)
- **Constraint metric:** `fixed_k_compliance` (higher is better)
- **How to run:** `TWIKI_K_VALUES="1 3 5" bash scripts/reproduce.sh`

## Context Dilution: 2wiki_fixed_k5

Tests the paper's larger-budget 2WikiMultiHopQA setting where distractor accumulation can reduce evidence precision.

- **Primary metric:** `answer_supported` (higher is better)
- **Benefit metrics:** `gold_title_precision`, `gold_title_recall`, `gold_title_f1` (higher is better)
- **Constraint metric:** `fixed_k_compliance` (higher is better)
- **How to run:** `TWIKI_K_VALUES="1 3 5" bash scripts/reproduce.sh`
