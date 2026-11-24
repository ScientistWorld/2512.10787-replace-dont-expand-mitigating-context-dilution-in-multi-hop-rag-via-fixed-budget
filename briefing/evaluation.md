# Evaluation

The scorers read prediction files only; they never run or import method code (`eval/` imports nothing from `data/` or `method/`).

- `bash scripts/evaluate_train.sh` scores the 1,000 visible train questions and writes `scoring/scores_train.json`.
- `bash scripts/evaluate.sh` writes the same train-slice scores to `scoring/scores.json`.
- `bash scripts/evaluate_test.sh` (no arguments) is the hidden test: the 3,000 test questions, labels held only by the evaluator. It writes `scoring/scores_test.json`, the only file that is ranked.

Every `checkpoints/<method>_hotpotqa_k{1,3}.jsonl` on disk is scored, with no list of methods to register. The reference method `seal_rag` is always expected. The Basic RAG baseline (`basic_rag`: BM25 top-`k` from the shared index) is computed by the scorer itself.

## Fixed-budget gate (pass/fail, per method and experiment)

Every question of the slice must have exactly one row that:
- declares the experiment's `k` in its `"k"` field,
- returns exactly `k` distinct evidence pages (no page repeated),
- copies every item verbatim from the corpus (title and text are checked against a hash of every corpus page).

If any row breaks a rule, if any question has no row, or if the file is missing or unreadable, the experiment **fails** for that method. Every scored metric is then 0, the worst value. A method that writes only its `k=1` file therefore scores 0 on `k=3`. `scores_*.json` lists the status of each method under `_diagnostics`, with a few example violations.

## Scored metrics (percentages, higher is better)

| metric | meaning |
|---|---|
| `answer_supported` (primary) | the returned pages contain the gold answer: the normalised answer tokens (lower-case, accents and punctuation removed, articles dropped) appear as a contiguous token sequence. A yes/no answer counts as supported only when every supporting page is returned. Offline proxy for the paper's answer correctness. |
| `answer_in_gold_evidence` | as above, counting only returned pages that are gold supporting pages |
| `gold_title_precision` | gold supporting titles among the `k` returned pages, divided by `k` |
| `gold_title_recall` | gold supporting titles returned, divided by the number of gold titles (2 in HotpotQA) |
| `gold_title_f1` | per-question harmonic mean of the two |
| `full_gold_coverage` (`k=3` only) | all supporting pages returned |

Weights and coefficients are in `scoring/reference.json`: `hotpotqa_fixed_k1` 0.6, `hotpotqa_fixed_k3` 0.4. Within each experiment the coefficients are answer support 1.0, answer in gold evidence 0.5, precision 0.3, recall 0.15, F1 0.15, full coverage 0.15.

With 3,000 test questions, a paired difference of about 1.5 points in answer support between two methods is the 95% noise level.
