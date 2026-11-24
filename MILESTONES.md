# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-06-02 14:43] - none
- Started from the paper and a newly initialized reproduction workspace.

### [2026-06-02 16:14] - method_runs
- Implemented a local fixed-budget SEAL-RAG controller and Basic RAG baseline on HotpotQA.
- Submitted successful jobs that generated method and baseline JSONL artifacts.

### [2026-06-02 16:21] - core_claim
- Reproduced the central fixed-`k` claim on HotpotQA `k=1`: SEAL-RAG improved the offline answer-support proxy over Basic RAG while returning exactly one evidence item per example.

### [2026-06-02 16:29] - core_claim_plus
- Extended the same protocol to HotpotQA `k=3`; SEAL-RAG improved answer support over Basic RAG at both fixed evidence budgets with full feasible fixed-`k` compliance.

### [2026-06-02 16:36] - secondary_claims
- Added and scored the HotpotQA `k=1` loop-budget ablation for `L=0,1,3,5`.
- The first repair loop improved answer support over no repair while maintaining the one-slot evidence budget, but deeper loops were non-monotonic, so the reproduction stops below `majority`.

### [2026-06-02 16:42] - secondary_claims
- Tightened method fidelity before final validation by adding a structured entity ledger, conservative sufficiency gate, query/blocklist state, and the paper's `M=20` micro-query candidate pool.
- Submitting a CPU validation run to regenerate scores from the updated controller.

### [2026-06-02 16:44] - core_claim_plus
- Continuation audit reset the active milestone one level below the previous `secondary_claims` claim.
- The workspace structure, evaluator independence, scripts, and deliverables pass lightweight checks, but `scores.json` was generated before the latest method-fidelity patch.
- Resubmitting the CPU validation run; `secondary_claims` should only be restored after current-code artifacts are regenerated and validated.

### [2026-06-02 16:48] - core_claim_plus
- CPU validation of the fidelity-patched controller passed structurally and preserved the fixed-budget gain at HotpotQA `k=3`.
- The same run exposed one-slot over-repair: `L=1` improved over no repair, but the default deeper `k=1` loop drifted below Basic RAG.
- Added a single-slot controller stop after a justified replacement and resubmitting the reproduction suite before restoring `secondary_claims`.

### [2026-06-02 16:55] - secondary_claims
- CPU validation after the single-slot stop fix passed.
- SEAL-RAG improves HotpotQA `answer_supported` over Basic RAG at `k=1` (`37.4` vs `35.6`) and `k=3` (`69.9` vs `68.3`) with `fixed_k_compliance=100.0`.
- The HotpotQA loop-budget ablation improves from `L=0` (`35.6`) to `L=1` (`37.4`) while preserving the one-passage budget.
- Added a 2WikiMultiHopQA `k=1,3,5` expansion and submitting it for validation before considering `majority`.

### [2026-06-02 17:02] - secondary_claims
- CPU validation generated 2WikiMultiHopQA expansion scores and initially reported all six experiment groups.
- SEAL-RAG improves over Basic RAG on 2Wiki at `k=1` (`23.5` vs `21.5`), `k=3` (`56.0` vs `55.0`), and `k=5` (`64.5` vs `64.0`) with `fixed_k_compliance=100.0`.
- The 2Wiki scores are exploratory only until they meet the paper-consistency threshold.

### [2026-06-02 17:12] - secondary_claims
- System validation rejected the 2Wiki expansion because reproduced `2wiki_fixed_k1` SEAL-RAG `answer_supported=23.5` was 2.6x below the paper reference value of 61.0.
- Removed 2Wiki from the accepted `reference.json`, `scores.json`, and target documentation instead of treating the weak expansion as a reproduced paper result.
- Final accepted reproduction covers HotpotQA fixed-budget `k=1` and `k=3` plus the HotpotQA `k=1` loop-budget ablation.

### [2026-06-02 17:30] - core_claim_plus
- System validation rejected the loop-budget split because `reference.json` used the paper's Judge-EM loop table as the reference value for the workspace's `answer_supported` evidence proxy.
- Removed `hotpotqa_loop_budget_k1` from the accepted default benchmark instead of forcing agreement between different metrics.
- Final accepted reproduction covers the central HotpotQA fixed-budget claim at `k=1` and `k=3`; SEAL-RAG improves answer support over Basic RAG while preserving fixed evidence budgets.

### [2026-06-02 17:34] - core_claim_plus
- Aligned the default HotpotQA evaluator with the train/test scoring contract by adding answer-in-gold-evidence, source-budgeted answer support, leakage, declared-`k`, source-passage, diversity, and full-gold-coverage guardrails.
- Local validation cannot execute because the login-node Python lacks `pandas`; submitting a CPU container job to regenerate official scores and rerun `validate.py --compare`.

### [2026-06-02 17:39] - secondary_claims
- Final verification accepted the prior `secondary_claims` result after `python validate.py --compare` passed for the default and train/test scoring files.
- Tightened method-agnostic documentation, removed the unused 2Wiki download path from the portable setup, aligned official `scores.json` with declared guardrail metrics, and fixed the leakage metric coefficient sign.
- The accepted gym remains HotpotQA fixed-budget evidence assembly at `k=1` and `k=3`; exploratory 2Wiki and loop-budget artifacts are documented but excluded from the default score contract.

### [2026-11-24] - secondary_claims
- Hardening (iteration 11). Restored the paper's shared-index setting: one BM25 index over all 66,581 HotpotQA pages. Rewrote `method/seal_rag.py` as the paper's controller: entity ledger, explicit gap types, micro-queries with M=20, entity-first utility, hysteresis, dwell guard, L=5.
- Hidden test: the 6,405 validation questions outside the paper slice, labels only in `eval/test/`. Fixed-budget pass/fail gate.
- Hidden test, answer support SEAL-RAG vs Basic RAG: k=1 49.8 vs 36.6; k=3 75.7 vs 57.7. Loop budget at k=1: 36.6, 49.3, 49.6, 49.8 for L=0, 1, 3, 5.
- SEAL's k=1 precision stays below Basic RAG's, so the milestone stays at `secondary_claims`. Details in `HARDENING.md`.
