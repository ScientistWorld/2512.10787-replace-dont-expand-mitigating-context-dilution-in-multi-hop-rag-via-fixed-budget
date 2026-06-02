# Evaluation

The evaluator reads prediction JSONL files and does not call any method code. It compares selected evidence against HotpotQA supporting-fact titles.

Metrics:

- `answer_supported`: percentage of examples where the selected evidence text contains the gold answer after normalization.
- `gold_title_precision`: selected supporting-title hits divided by selected titles.
- `gold_title_recall`: selected supporting-title hits divided by gold supporting titles.
- `gold_title_f1`: harmonic mean of title precision and recall.
- `fixed_k_compliance`: percentage of examples whose output evidence count equals the declared `k`.

The reusable entry point is `scripts/evaluate.sh`, which writes `scoring/scores.json`. The current default scores Basic RAG and the proposed method on a deterministic seeded slice of 200 HotpotQA validation examples.
