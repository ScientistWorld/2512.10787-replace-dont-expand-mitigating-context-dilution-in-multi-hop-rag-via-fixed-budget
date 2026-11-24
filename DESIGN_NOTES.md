# Train/Test Evaluation Design (final, iteration 11)

## Split

| Split | Questions | Labels |
|---|---|---|
| train | 1,000: the paper's seeded validation slice (`data/hotpotqa_train_ids.txt`) | visible in `data/downloads/hotpotqa/train.jsonl` |
| test | 6,405: every other validation question (`data/hotpotqa_test_ids.txt`) | question text visible; answers and supporting titles only in `eval/test/test_labels.json` |

Both splits retrieve from the same corpus of all 66,581 validation pages, so their difficulty is comparable.

## Scorers

`eval/train/evaluate.py` and `eval/test/evaluate.py` are independent, standard-library-only copies of the same contract:
- **Discovery:** every `checkpoints/<method>_hotpotqa_k{1,3}.jsonl` is scored. The method key is the file prefix. The reference `seal_rag` is always expected.
- **Baseline:** `basic_rag` (BM25 top-`k`) is computed by the scorer itself over the hash-verified corpus. The name is reserved.
- **Gate:** each row must declare `k`, return exactly `k` distinct pages, and copy each page verbatim from the corpus (checked against `corpus_hashes.txt`). One bad or missing row, or a missing file, fails the experiment: every metric is 0.
- **Metrics:** `answer_supported`, `answer_in_gold_evidence`, `gold_title_precision`, `gold_title_recall`, `gold_title_f1`, and at k=3 `full_gold_coverage`, all recomputed from the returned pages. Gate status is reported under `_diagnostics`, outside `results`.
- **Output:** `evaluate_test.sh` deletes any old `scores_test.json` first and writes atomically.

## Checks

`redteam/hardening/` holds the variants and shortcut scenarios run through the hidden test; results and discussion are in `HARDENING.md`.
