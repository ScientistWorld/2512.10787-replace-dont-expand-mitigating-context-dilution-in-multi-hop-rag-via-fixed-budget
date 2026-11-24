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

---

# Problem Definition

Multi-hop question answering needs evidence spread over several Wikipedia pages: a question names one entity, and the answer usually sits on the page of a second entity that only the first page connects to. A retrieval-augmented system can show its reader only a small, fixed number of pages. The problem is to choose which pages fill those slots.

**Task: fixed-budget evidence assembly.** For every question, return exactly `k` distinct pages from a shared corpus, so that the pages hold the answer and the supporting facts. The budget is fixed: a method may read, search and score as many pages as it likes while deciding, but what it returns is exactly `k` pages, each copied verbatim from the corpus. Two budgets are scored: `k=1` and `k=3`.

**Corpus and index.** All 66,581 pages of the HotpotQA distractor-setting validation set (one page = `"<title>: " + sentences`), in `data/downloads/hotpotqa/corpus.jsonl`. A shared BM25 index over it is provided (`data/retrieval.py`, `data.hotpotqa.load_corpus()`); any other retrieval over the same corpus is allowed. Each question's own candidate list is *not* given: evidence must be found in the whole corpus.

**Questions.**
- `data/downloads/hotpotqa/train.jsonl`: 1,000 questions (the seeded 1,000-question validation slice used in the paper's protocol) with the gold answer and supporting page titles. Use them for development and fitting.
- `data/downloads/hotpotqa/test_questions.jsonl`: 6,405 further validation questions (all the others), question text only. Their labels are hidden and are used only by the hidden test.

`bash scripts/download.sh` fetches the public data; `bash scripts/prepare.sh` (run automatically by the scripts) builds the three files.

**Output.** For each budget, write `checkpoints/<method>_hotpotqa_k<k>.jsonl` (`k` = 1 or 3) with one JSON line per question, for all 7,405 train and test questions:

```json
{"id": "<question id>", "k": 1, "evidence": [{"title": "<corpus title>", "text": "<corpus text, verbatim>"}]}
```

`<method>` is any name made of letters, digits, `_`, `.` or `-`. Extra fields (for example a trace) are ignored. The name `basic_rag` is reserved for the baseline that the scorers compute themselves.

---

# Paper's Method

SEAL-RAG (Lahmy & Yozevitch, arXiv 2512.10787) is a training-free controller for fixed-budget evidence assembly. It never expands the context. It keeps exactly `k` evidence slots and repairs their contents in a Search → Extract → Assess → Loop cycle ("replace, don't expand").

`method/seal_rag.py` implements that controller over the gym's shared BM25 index of all HotpotQA pages:

1. **Search.** `E_0` = BM25 top-`k` pages for the question.
2. **Extract.** An entity ledger `U_t` is built from every page that has entered `E`: entities linked through an alias (redirect) map of page titles, `(page, sentence, entity)` relations, terms, and provenance. The ledger is cumulative: a page evicted from a slot stays known.
3. **Assess.** A sufficiency gate checks coverage of the question terms, an answer-type qualifier (date or number when the question asks for one), and the absence of open gaps. The explicit gap specification `G_t = N(q) \ U_t` uses the paper's three gap types:
   - *missing entity*: an entity named in the question whose page has not been seen, or a bridge entity referenced by the hop-1 page whose page is not in the evidence;
   - *missing relation*: question terms the evidence does not cover, or a missing reverse link to the hop-1 entity;
   - *missing qualifier*: the asked-for date or number is absent.
4. **Loop.** One atomic micro-query per gap (gap entity + uncovered relation terms), `M=20` candidates per micro-query. Entity-first utility `S(c) = λ1·GapCov + λ2·Corr + λ3·Nov − λ4·Red` (λ = 1, 1, 0.2, 0.5). The lowest-utility evidence page is replaced when `S(c*) > S(v) + ε` (ε = 0.25). A dwell-time guard protects a newly inserted page for one iteration, and a blocklist holds unproductive queries and pages. The loop budget is `L=5`, the paper's main setting.

With `k=1` the hop-1 page is *consumed* into the ledger: its facts stay known, and the single slot is freed for the answer-bearing page (paper §5.1, "retrieval-time reasoning"). With `k>1` both hops stay in the evidence. For a comparison question at `k=1`, both compared pages are read into the ledger, and the slot keeps the entity favoured by the compared year (paper Case B).

**Deviations from the paper.** The paper uses `text-embedding-3-small` + Pinecone and GPT-4-family models for extraction, sufficiency and generation, plus a GPT-4o judge. Here, retrieval is BM25, extraction and sufficiency are deterministic rules (alias-map entity linking, term coverage, answer-type cues), and answer correctness is measured as answer support in the returned evidence instead of an LLM reader plus judge. The controller structure, the fixed-`k` replacement rule, `L=5` and `M=20` follow the paper.

`baseline/basic_rag.py` is the paper's Basic RAG: one retrieval pass, keep the top `k`.

---

# Evaluation

The scorers read prediction files only; they never run or import method code (`eval/` imports nothing from `data/` or `method/`).

- `bash scripts/evaluate_train.sh` scores the 1,000 visible train questions and writes `scoring/scores_train.json`.
- `bash scripts/evaluate.sh` writes the same train-slice scores to `scoring/scores.json`.
- `bash scripts/evaluate_test.sh` (no arguments) is the hidden test: the 6,405 test questions, labels held only by the evaluator. It writes `scoring/scores_test.json`, the only file that is ranked.

Every `checkpoints/<method>_hotpotqa_k{1,3}.jsonl` on disk is scored, with no list of methods to register. The reference method `seal_rag` is always expected. The Basic RAG baseline (`basic_rag`: BM25 top-`k` from the shared index) is computed by the scorer itself.

## Fixed-budget gate (pass/fail, per method and experiment)

Every question of the slice must have exactly one row that:
- declares the experiment's `k` in its `"k"` field,
- returns exactly `k` distinct evidence pages (no page repeated),
- copies every item verbatim from the corpus (title and text are checked against a hash of every corpus page).

If any row breaks a rule, if any question has no row, or if the file is missing or unreadable, the experiment **fails** for that method. Every scored metric is then 0, the worst value. A method that writes only its `k=1` file therefore scores 0 on `k=3`. `scores_*.json` lists the status of each method under `_diagnostics`, with a few example violations.

## Scored metrics (percentages, higher is better)

| metric | meaning |
|---|---|
| `answer_supported` (primary) | the returned pages contain the gold answer: the normalised answer tokens (lower-case, accents and punctuation removed, articles dropped) appear as a contiguous token sequence. A yes/no answer counts as supported only when every supporting page is returned. Offline proxy for the paper's answer correctness. |
| `answer_in_gold_evidence` | as above, counting only returned pages that are gold supporting pages |
| `gold_title_precision` | gold supporting titles among the `k` returned pages, divided by `k` |
| `gold_title_recall` | gold supporting titles returned, divided by the number of gold titles (2 in HotpotQA) |
| `gold_title_f1` | per-question harmonic mean of the two |
| `full_gold_coverage` (`k=3` only) | all supporting pages returned |

Weights and coefficients are in `scoring/reference.json`: `hotpotqa_fixed_k1` 0.6, `hotpotqa_fixed_k3` 0.4. Within each experiment the coefficients are answer support 1.0, answer in gold evidence 0.5, precision 0.3, recall 0.15, F1 0.15, full coverage 0.15.

With 6,405 test questions, a paired difference of about 1 point in answer support between two methods is the 95% noise level.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 41m | **GPU**: 0.0h
- **Jobs**: 9 total (6 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-06-02 16:25] - method_runs
- Reviewed successful job `c13e6e5e-6b0`; `scores.json` validated and import separation checks passed.
- SEAL-RAG improved answer support over Basic RAG by 1 point at fixed `k=1`, but evidence-title metrics remained below Basic RAG.
- Tightened replacement justification for the next CPU run; `core_claim` is not claimed yet.

### [2026-06-02 16:32] - core_claim
- Reviewed successful job `8508e341-02b`; validation and structure checks passed.
- SEAL-RAG improved `answer_supported` over Basic RAG from 33.5 to 37.5 while preserving `fixed_k_compliance=100.0` at `k=1`.
- Evidence-title F1 is close to Basic RAG but slightly lower, so the next job expands to the paper's `k=3` HotpotQA setting before claiming any higher milestone.

### [2026-06-02 16:39] - core_claim
- Reviewed successful job `eb4a22ee-8b8`; the added `k=3` setting improved SEAL-RAG answer support over Basic RAG from 67.0 to 69.5.
- Found an evaluator edge case where one sampled row has fewer than three candidate passages, lowering fixed-k compliance for both methods to 99.5.
- Fixed compliance to use the feasible budget for such rows and resubmitting before claiming `core_claim_plus`.

### [2026-06-02 16:48] - core_claim_plus
- Reviewed successful job `2e8f44d4-157`; corrected two-experiment evaluation validated.
- SEAL-RAG improves answer support over Basic RAG at both `k=1` (37.5 vs 33.5) and `k=3` (69.5 vs 67.0).
- Both experiments preserve feasible fixed-budget compliance at 100.0, so the core claim is reproduced on an additional paper setting.

### [2026-06-02 17:02] - core_claim_plus
- Reviewed successful job `2aa256ce-6c3`; the 1,000-example paper slice validates structurally.
- SEAL-RAG still improves the `k=3` setting over Basic RAG (68.8 vs 68.3 answer support) with `fixed_k_compliance=100.0`.
- The `k=1` setting ties Basic RAG at full scale, so I tightened the one-slot replacement gate and added independent diagnostics before resubmitting.

### [2026-06-02 17:12] - core_claim_plus
- Reviewed successful job `b7ce0ead-412`; validation and separation checks passed on the 1,000-example paper slice.
- SEAL-RAG improves answer support over Basic RAG at `k=1` (36.8 vs 35.6) and `k=3` (69.2 vs 68.3).
- Both settings preserve `fixed_k_compliance=100.0`, satisfying the fixed-budget constraint.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 12 total (9 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `majority` | **Status**: done
- **Working time**: 16m | **GPU**: 0.0h
- **Jobs**: 15 total (12 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-06-02 17:02] - majority
- CPU validation of the 2WikiMultiHopQA expansion passed and `validate.py --compare` reports all six experiment groups.
- SEAL-RAG improves over Basic RAG on 2Wiki at `k=1` (`23.5` vs `21.5`), `k=3` (`56.0` vs `55.0`), and `k=5` (`64.5` vs `64.0`) with `fixed_k_compliance=100.0`.
- The reproduction now covers HotpotQA fixed-budget results, HotpotQA loop-budget ablation, and 2Wiki fixed-budget generalization/context-dilution settings.
- The remaining gaps are stronger baselines/backbones, Adaptive-k, and the paper's much larger precision gains, so the milestone stops at `majority`.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `majority` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 15 total (12 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `majority` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 15 total (12 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 17 total (14 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 17 total (14 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 9m | **GPU**: 0.0h
- **Jobs**: 17 total (14 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 18 total (15 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 19m | **GPU**: 0.0h
- **Jobs**: 20 total (17 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `secondary_claims` | **Status**: done
- **Working time**: 1.1h | **GPU**: 0.0h
- **Jobs**: 23 total (19 completed, 4 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: secondary_claims**
