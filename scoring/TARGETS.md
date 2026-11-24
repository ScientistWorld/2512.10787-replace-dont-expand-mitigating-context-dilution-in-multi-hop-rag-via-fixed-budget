# Evaluation Targets

Scored by `bash scripts/evaluate_test.sh` (hidden, 6,405 questions) and, on the visible 1,000-question paper slice, by `bash scripts/evaluate_train.sh` / `bash scripts/evaluate.sh`.

## Primary: hotpotqa_fixed_k1

Answer-supporting evidence for multi-hop HotpotQA questions with a single visible evidence page.

- **Primary metric:** `answer_supported` (higher is better)
- **Benefit metrics:** `answer_in_gold_evidence`, `gold_title_precision`, `gold_title_recall`, `gold_title_f1` (higher is better)
- **Constraint (pass/fail gate):** exactly one page per question, declared `k=1`, copied verbatim from the corpus. Any violation or missing row scores every metric 0.
- **How to run:** `bash scripts/method.sh` then `bash scripts/evaluate_train.sh`

## Secondary: hotpotqa_fixed_k3

The same problem with three visible pages per question (the paper's standard setting).

- **Primary metric:** `answer_supported` (higher is better)
- **Benefit metrics:** `answer_in_gold_evidence`, `gold_title_precision`, `gold_title_recall`, `gold_title_f1`, `full_gold_coverage` (higher is better)
- **Constraint (pass/fail gate):** exactly three distinct pages per question, declared `k=3`, copied verbatim from the corpus. Any violation or missing row scores every metric 0.
- **How to run:** `bash scripts/method.sh` then `bash scripts/evaluate_train.sh`

The paper's other experiments (2WikiMultiHopQA, Self-RAG / CRAG / Adaptive-k baselines, loop-budget ablation, LLM judge) are not scored; see `scoring/reference.json` notes.
