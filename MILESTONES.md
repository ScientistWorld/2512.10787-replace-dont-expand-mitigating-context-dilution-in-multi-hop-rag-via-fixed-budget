# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-02 15:55] - none
- Read paper and linked code release.
- Implemented local fixed-k SEAL-RAG controller, Basic RAG baseline, and evaluator.
- Prepared first CPU job; no run has completed yet, so no higher milestone is claimed.

### [2026-06-02 16:02] - none
- Reviewed failed job `027597f7-bf1`.
- Fixed container import path failure in scripts and package layout.
- Resubmitting the same CPU reproduction job; no method run has completed yet.

### [2026-06-02 16:05] - none
- Reviewed failed job `df715b23-261`.
- Fixed HotpotQA parquet loader handling for array-like nested fields.
- Resubmitting the CPU reproduction job; no method run has completed yet.

### [2026-06-02 16:18] - method_runs
- Reviewed job `ba7d8ac7-c92`; Basic RAG, SEAL-RAG, and evaluation executed on 200 HotpotQA examples.
- Validation failed only because `scores.json` included undeclared sample-count field `n`.
- Fixed the evaluator metric contract and tuned the replacement controller after observing that the first policy over-replaced strong evidence.

## Stop Justification
