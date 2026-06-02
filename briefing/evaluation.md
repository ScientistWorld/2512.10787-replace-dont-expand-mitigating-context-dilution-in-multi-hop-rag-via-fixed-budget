# Evaluation

The evaluator reads prediction JSONL files and does not call any method code. It compares selected evidence against supporting-fact titles for HotpotQA and 2WikiMultiHopQA.

Metrics:

- `answer_supported`: percentage of examples where the selected evidence text contains the gold answer after normalization.
- `gold_title_precision`: selected supporting-title hits divided by selected titles.
- `gold_title_recall`: selected supporting-title hits divided by gold supporting titles.
- `gold_title_f1`: harmonic mean of title precision and recall.
- `fixed_k_compliance`: percentage of examples whose output evidence count equals the declared `k`.

The reusable entry point is `scripts/evaluate.sh`, which writes `scoring/scores.json`. The default HotpotQA experiments score Basic RAG and the proposed method on the paper's deterministic seeded slice of 1,000 validation examples. The 2Wiki experiments use the paper's deterministic seeded slice of 200 validation examples. Smaller HotpotQA runs may set `LIMIT=200` for smoke testing, but final HotpotQA scores should use the 1,000-example default.
