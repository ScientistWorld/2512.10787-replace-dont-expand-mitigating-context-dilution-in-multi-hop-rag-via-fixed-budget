# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-02 00:00] - none
- Started from a partial SEAL-RAG reproduction workspace.
- Reviewed the paper and existing implementation artifacts.

### [2026-06-02 00:00] - method_runs
- Implemented and ran the paper's fixed-budget controller loop on HotpotQA artifacts.
- Basic RAG and SEAL-RAG JSONL outputs are produced through reusable scripts.

### [2026-06-02 00:00] - core_claim
- SEAL-RAG improves the offline answer-support proxy over Basic RAG under the fixed `k=1` evidence budget.
- The evaluator confirms fixed-budget compliance and reads method outputs without importing `method/`.

### [2026-06-02 00:00] - core_claim_plus
- Extended the same HotpotQA protocol to `k=3`.
- SEAL-RAG improves the primary support proxy over Basic RAG at both `k=1` and `k=3` on the 1,000-example validation slice while maintaining `fixed_k_compliance=100.0`.

### [2026-06-02 00:00] - core_claim_plus
- Continuation audit found the implementation is a recognizable SEAL-RAG controller rather than a surrogate.
- Added scaffolding for the paper's HotpotQA `k=1` loop-budget ablation before submitting a CPU validation job.

## Stop Justification
- Completed at milestone `core_claim_plus`.
