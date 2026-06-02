# Train/Test Evaluation Design Notes

## Checks Performed

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. Train calls `eval/train/evaluate.py` and writes `scoring/scores_train.json`; test calls `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Checked the split evaluators for cross-imports, paper-agreement metrics, and hardcoded method defaults. The scripts discover prediction artifacts by glob and do not pin a method name.
- Confirmed the evaluation is artifact-based: both slices read JSONL outputs from `checkpoints/*_hotpotqa_k*.jsonl` and do not import from `method/` or rerun the algorithm.
- Removed generated `__pycache__` files under `eval/train/` and `eval/test/`.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stubs remain.

## Changes Made

- Added stricter anti-shortcut metrics to both train and test evaluators:
  - `answer_in_gold_evidence`: answer support must come from evidence whose title is a gold supporting title.
  - `full_gold_coverage`: all supporting titles must be present, useful especially for the `k=3` slice.
  - `declared_k_compliance`: output rows must declare the scored retrieval depth.
  - `source_passage_compliance`: returned evidence must exactly match original benchmark candidate passages, blocking fabricated answer-injected evidence.
  - `evidence_diversity`: duplicate evidence titles no longer satisfy the budget without penalty.
- Added a top-level `slice` marker to both train and test score outputs.
- Updated `scoring/reference.json` so every metric has `higher_is_better`, `coefficient`, and `description`.
- Reweighted metric coefficients to keep `answer_supported` primary while giving substantial weight to fixed-budget and source-passage constraints.

## Runtime Concerns For Next Iteration

- `source_passage_compliance` intentionally requires exact `(normalized title, text)` matches against the dataset candidate passages. This catches fabricated evidence, but the runner should confirm future method documentation makes clear that evidence text should be copied from candidates rather than summarized.
- `full_gold_coverage` may be structurally low for `k=1` because many HotpotQA examples require two supporting titles. Its coefficient is lower on `k=1` and the loop-budget experiment for that reason.
- The test evaluator optionally reads `scoring/scores_train.json` only to restrict final scoring to the same method keys scored on train. If the final runner skips train scoring, test still scores all matching artifacts.
- I did not run evaluators or compute scores in this iteration, per the design-only constraint.
