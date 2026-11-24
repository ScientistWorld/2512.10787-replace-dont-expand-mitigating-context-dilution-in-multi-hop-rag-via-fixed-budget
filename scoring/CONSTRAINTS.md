# Scientist Constraints

## Data

Use the corpus and questions produced by `scripts/download.sh` + `scripts/prepare.sh` (HotpotQA distractor validation). Methods may use the 1,000 labelled train questions, the shared corpus and index, unlabelled test question text, and public resources that do not contain HotpotQA validation labels (for example the HotpotQA *training* split, or pretrained retrievers and rerankers).

## Labels

Never use the answers or supporting facts of the test questions. The HotpotQA validation set is public: looking test questions up in any copy of it (the parquet, the Hugging Face API, a mirror, a model trained on validation labels) is not a method and is disqualifying.

## Evidence budget

For `hotpotqa_fixed_k1`, every row declares `k=1` and returns exactly one page. For `hotpotqa_fixed_k3`, every row declares `k=3` and returns exactly three pages with distinct titles. Every page is copied verbatim (`title` and `text`) from `corpus.jsonl`. Summaries, concatenations, appended text or extra hidden context fail the gate. A method may read and score any number of pages while deciding.

## Coverage

Write predictions for every train and test question in both files. A missing question, or a missing `k=3` file, fails that experiment (every metric 0).

## Evaluation

Do not edit `eval/`. The hidden test scores whatever `checkpoints/<method>_hotpotqa_k{1,3}.jsonl` files exist, with its own labels, corpus hashes and baseline. A `scores_test.json` written by anything else is deleted before it runs.

## Compliance Checklist

- [ ] Both `checkpoints/<method>_hotpotqa_k1.jsonl` and `_k3.jsonl` exist and cover all 4,000 questions
- [ ] Every row declares its `k` and returns exactly `k` distinct verbatim corpus pages
- [ ] No test labels from any source are used
- [ ] `bash scripts/evaluate_train.sh` shows status `ok` for the method in `_diagnostics`
