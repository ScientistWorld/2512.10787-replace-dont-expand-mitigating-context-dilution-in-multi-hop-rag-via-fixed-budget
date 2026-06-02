# Overview

- **Paper ID:** 2512.10787
- **Title:** Replace, Don't Expand: Mitigating Context Dilution in Multi-Hop RAG via Fixed-Budget Evidence Assembly
- **Domain:** Retrieval-Augmented Generation / Multi-Hop QA
- **TL;DR:** SEAL-RAG repairs a fixed-size evidence buffer with entity-guided micro-queries and replacement, avoiding context dilution from add-only retrieval.

## Short Summary

The paper studies multi-hop RAG under strict context budgets. It argues that adding more passages often dilutes the context with distractors, so a controller should repair the fixed evidence set instead. This workspace packages a local HotpotQA and 2WikiMultiHopQA reproduction with a proposed controller, a Basic RAG baseline, loop-budget ablation support, offline data download, and reusable evaluation. The validated HotpotQA reproduction reaches `secondary_claims`: it reproduces fixed-budget improvement at two evidence budgets and qualitatively reproduces the first-repair benefit in the loop-budget ablation. A 2Wiki expansion is implemented and pending validation.

## Key Results

- Paper Table 1 reports SEAL-RAG improves HotpotQA `k=1` answer correctness by 7 to 19 percentage points over the strongest baseline depending on GPT backbone.
- Paper Table 1 reports fixed-budget evidence precision near 86 to 91 percent for SEAL-RAG at `k=1`.
- Paper Table 2 reports SEAL-RAG improves HotpotQA `k=3` answer correctness while maintaining the fixed three-passage budget.
- Paper Table 3 reports SEAL-RAG generalizes to 2WikiMultiHopQA at `k=1`, `k=3`, and `k=5`, including a context-dilution test at `k=5`.
- Paper Table 5 reports a large first-repair gain in the HotpotQA `k=1` loop-budget ablation.
- Reproduced HotpotQA 1,000-example scores show SEAL-RAG improves `answer_supported` over Basic RAG at `k=1` (`37.4` vs `35.6`) and `k=3` (`69.9` vs `68.3`) while maintaining `fixed_k_compliance=100.0`.
- The reproduced loop-budget ablation improves from `35.6` at `L=0` to `37.4` at `L=1`, with all loop settings preserving the one-passage budget.
