# Reproduction Milestones

**Current: secondary_claims**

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

### [2026-06-02 16:36] - secondary_claims
- Job `3a339cfe-b08` reran the fixed-budget and loop-budget experiments after fixing dwell-guard behavior.
- The final HotpotQA 1,000-example scores preserve fixed evidence budgets at `k=1` and `k=3` while SEAL-RAG improves answer support and evidence-title metrics over Basic RAG.
- The loop-budget ablation now shows the expected first-repair effect at `k=1`: `L=1` improves answer support from `35.6` to `36.8` with `fixed_k_compliance=100.0`; deeper-loop gains are positive but not monotonic in this scaled local reproduction.

## Stop Justification
- Completed at milestone `secondary_claims`.
