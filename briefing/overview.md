# Overview

- **Paper ID:** 2512.10787
- **Title:** Replace, Don't Expand: Mitigating Context Dilution in Multi-Hop RAG via Fixed-Budget Evidence Assembly
- **Domain:** Retrieval-Augmented Generation / Multi-Hop QA
- **TL;DR:** SEAL-RAG repairs a fixed-size evidence buffer with entity-guided micro-queries and replacement, avoiding context dilution from add-only retrieval.

## Short Summary

The paper studies multi-hop RAG under strict context budgets. Adding passages dilutes the context with distractors, so the paper's controller keeps exactly `k` evidence slots and repairs them instead.

This workspace packages a HotpotQA reproduction in the paper's shared-index setting: one BM25 index over all 66,581 benchmark pages. It contains:
- the SEAL-RAG controller (`method/seal_rag.py`) and a Basic RAG baseline;
- a visible train slice: the paper's seeded 1,000 validation questions;
- a hidden test of the other 6,405 validation questions, whose labels only the evaluator holds;
- a pass/fail fixed-budget gate.

The red-team audit and the hardening that followed are documented in `REDTEAM.md` and `HARDENING.md`.

## Key Results

- **Paper, k=1 (Table 1):** SEAL-RAG improves HotpotQA answer correctness (Judge-EM) by +7 to +19 points over the strongest baseline and by about +21 to +34 points over Basic RAG.
- **Paper, k=3 (Table 2):** SEAL-RAG improves answer correctness and evidence precision while keeping three slots.
- **Paper, loop budget (Table 5):** most of the gain comes from the first repair loop.
- **Reproduced, hidden test (6,405 questions), answer support SEAL-RAG vs Basic RAG:**
  - k=1: **49.8 vs 36.6**.
  - k=3: **75.7 vs 57.7**, with gold-title precision 52.3 vs 41.1 and recall 78.4 vs 61.6.
  - Rank difference: +26.3 [+24.7, +28.1].
- **Reproduced, visible paper slice (1,000 questions):** k=1 49.0 vs 34.5; k=3 73.3 vs 55.1.
- **Reproduced loop budget at k=1:** 36.6 (L=0), 49.3 (L=1), 49.6 (L=3), 49.8 (L=5). That is a large first-repair jump with diminishing returns.
- **Deviation:** SEAL's k=1 gold-title precision (73.1) stays below Basic RAG's (78.7), unlike the paper.
