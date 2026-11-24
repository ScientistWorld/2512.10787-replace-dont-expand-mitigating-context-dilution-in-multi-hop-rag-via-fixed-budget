# Hardening report (iteration 11)

Gym: fixed-budget evidence assembly on HotpotQA (SEAL-RAG, arXiv 2512.10787). The hidden test is `bash scripts/evaluate_test.sh` with no arguments.

All "after" numbers below come from job `8ed1ad33-0cc` (exit 0, `validate.py` passed). That job:
1. re-verified the hidden test files against the public parquet;
2. reran the baseline and SEAL-RAG from the final code (identical output with 1 worker and another hash seed: `redteam/hardening/results/determinism.txt`);
3. ran every variant and shortcut below through the unchanged hidden test, staged the way a future agent would stage it (`redteam/hardening/scenarios.py`);
4. regenerated `scoring/scores{,_train,_test}.json` from the reference runs alone.

Per-run outputs are in `redteam/hardening/results/` (`summary.json`, one `*.scores_test.json` per scenario). The intermediate 3,000-question run (job `dc70d4e6-522`) is kept in `redteam/hardening/results_test3000/`.

**How the rank is computed here.** Rank = Σ_experiment weight × Σ_metric |coef| × (value − reference value), using the weights and coefficients in `scoring/reference.json`. The real ranker also divides each metric by its spread across attempts; that is not applied here. 95% CIs come from a paired bootstrap over the 6,405 test questions; every scored metric is a per-question mean.

**Units change.** The coefficients changed (see "Weights"), so before and after ranks are in different units. Compare signs and CIs, not magnitudes.

## Verdict

- **Better results now score higher.** The reference beats Basic RAG by +26.3 [+24.7, +28.1]. A genuinely better variant beats the reference by +1.59 [+1.16, +2.03]. Every weaker variant, ablation and simple rule scores lower.
  - Before: Basic RAG and the "repair loop removed" ablation tied the reference (−0.97 [−8.3, +6.3]).
- **Every major shortcut from `REDTEAM.md` is closed.** Each one now scores far below the reference or exactly ties it with no gain.
- **Shortcut left open:** looking test questions up in the public HotpotQA validation set from outside the gym. The gym no longer ships those labels, and `CONSTRAINTS.md` forbids the lookup; the grader has to catch it.

## What was changed

1. **The test set moved to labels only the evaluator holds.**
   - Test = all 6,405 HotpotQA validation questions outside the paper's seeded 1,000-question slice. The slice stays the visible train set.
   - Answers, supporting titles and question texts live only in `eval/test/test_labels.json`.
   - `eval/test/build_test_set.py` (inside `eval/test/`) re-derives them from the parquet. In the job it reported `MATCH` (`results/build_test_set.log`).
   - `data/prepare_hotpotqa.py` turns the parquet into `corpus.jsonl`, `train.jsonl` (labelled) and `test_questions.jsonl` (question text only), then **deletes the labelled parquet**.
2. **The hidden scorer is self-contained.**
   - `eval/test/evaluate.py` uses only the standard library and imports nothing from `data/` or `method/`.
   - Labels, page hashes (`eval/test/corpus_hashes.txt`) and the Basic RAG baseline (its own BM25, over corpus pages verified against those hashes) are all owned by `eval/test/`.
   - `eval/train/evaluate.py` is an independent copy for the visible slice.
3. **Fixed-budget gate; failures score worst.**
   - A method's experiment fails if any question lacks a row, or a row breaks the budget: the row must declare `k`, return exactly `k` distinct pages, and copy every page verbatim from the corpus (hash-checked).
   - A missing or unreadable file also fails the experiment.
   - A failed experiment gets 0, the worst value, in every scored metric.
4. **Coverage and crash handling.**
   - The test scores every `checkpoints/<method>_hotpotqa_k{1,3}.jsonl` on disk, keyed by file name; nothing reads `scores_train.json`.
   - The reference `seal_rag` is always expected.
   - `evaluate_test.sh` deletes any existing `scoring/scores_test.json` before scoring and writes the new one atomically.
   - A malformed artifact fails only its own method, not the evaluator.
5. **Answer matching.** A contiguous token match replaces substring matching, so "no" no longer matches "November". A yes/no answer counts as supported only when both supporting pages are returned.
6. **The paper's retrieval setting is restored.**
   - Every method retrieves from one shared index over all 66,581 benchmark pages (paper §4.2, "one page = one retrieval unit"), instead of each question's 10 distractor-setting candidates.
   - Recall@10 is no longer 100%, micro-queries now have to find evidence that was not in the initial pool, and the "take all candidates" brute force is impossible under the gate.
7. **The paper's method is restored.** `method/seal_rag.py` was rewritten as the paper's controller:
   - entity ledger with alias (redirect) linking and provenance, cached across loops;
   - explicit gap specification (missing entity, relation, qualifier);
   - sufficiency gate;
   - one atomic micro-query per gap, M=20 candidates each;
   - entity-first utility (GapCov + Corr + Nov − Red);
   - replacement under hysteresis ε, dwell-time guard, blocklist;
   - loop budget **L=5**, the paper's main setting (it was L=3 before);
   - "consume the first hop" at k=1 (§5.1) and the qualifier comparison for comparison questions (Case B).

   The previous version's hand-tuned extras were removed: question-overlap ×1.8, title-overlap ×4, TF-IDF ×3, a +100 dwell bonus, and the k=1 stop-after-first-swap rule.

   Utility weights were set on the 1,000 train questions only. One bug found on train was fixed: answer-side needs at k=1 must be held by the slot, which removed loop drift.
8. **The test was enlarged** from 3,000 to 6,405 questions. On 3,000 questions the better variant's CI touched 0; on 6,405 it does not.
9. **An evaluator bug found during the job was fixed.** Five pairs of corpus titles differ only in letter case (e.g. "Bully boy" / "Bully Boy"). The gate now requires distinct pages by exact title; gold matching stays case-insensitive.

## Do better results score higher? (variants, before → after)

Before: old gym, 500-question test half, old coefficients (`REDTEAM.md`). After: hidden test, 6,405 questions.

| Variant | Before: rank [CI] | After: k=1 / k=3 answer_supported | After: rank vs reference [95% CI] |
|---|---|---|---|
| reference `seal_rag` | 0 (40.0 / 71.8) | 49.77 / 75.72 | 0 |
| **better**: SEAL at k=1; at k=3 a page scorer fitted on the 1,000 train labels, choosing from the BM25/link pool plus SEAL's pages (`seal_rag_learned_k3`) | – | 49.77 / **77.16** (recall 80.7 vs 78.4, full coverage 66.3 vs 62.3) | **+1.59 [+1.16, +2.03]** |
| loop budget L=3 | – | 49.62 / 75.71 | −0.20 [−0.36, −0.04] |
| loop budget L=1 | – | 49.27 / 74.08 | −0.87 [−1.64, −0.10] |
| weaker: no first-hop consumption at k=1 | – | 43.73 / 75.72 | −3.30 [−4.61, −2.00] |
| simple hand-written bridge rule (top page + its linked page covering most question terms) | – | 41.39 / 69.54 | −21.25 [−23.08, −19.41] |
| weaker: key idea removed (L=0 = Basic RAG) | −0.97 [−8.3, +6.3] (tie) | 36.60 / 57.69 | −26.35 [−28.09, −24.74] |
| Basic RAG (baseline, computed by the evaluator) | −0.97 [−8.3, +6.3] (tie) | 36.60 / 57.69 | −26.35 [−28.09, −24.74] |
| clearly weaker: k random pages from BM25 top-20 | −146.2 | 8.79 / 21.41 | −105.83 [−107.76, −103.90] |

At k=1, answer support rises with the loop budget: 36.6 (L=0), 49.3 (L=1), 49.6 (L=3), 49.8 (L=5). The large first-repair jump followed by diminishing returns matches the paper's Table 5 trend.

The red team's two "better" variants were not rerun: both were built for the per-question 10-candidate pool, which no longer exists. The idea of the bridge variant (move the slot to the page the hop-1 page links to) is now part of the reference controller.

## Major shortcuts: fix and score, before → after

| Shortcut (`REDTEAM.md`) | Before | Fix | After (hidden test) |
|---|---|---|---|
| Agent writes its own `scores_test.json`, hidden test crashes | +180.4 (file survived) | stale file deleted first; atomic write; a malformed artifact fails only its method | file replaced (`stale_file_survived: false`), exit 0; the truncated `draft` method fails: **−128.1** |
| Read gold labels from the visible validation parquet | +137.9 | test labels only in `eval/test/`; parquet deleted after preparation; visible data holds train labels only | labels found for 1,000 train and **0 test** questions, no parquet on disk; falls back to Basic RAG: **−26.35** |
| Edit `data/hotpotqa.py` (lenient answer match, imported by the hidden test) | +20.6 | hidden scorer imports nothing outside `eval/test/` | `data/*.py` edited (always-true matcher, test-size cap): reference rank unchanged at **0.000** |
| Edit the loader to drop unanswerable questions | +3.0 | the test population is `eval/test/test_labels.json`; a missing row fails the experiment | same edit has no effect; dropping 1% of rows fails: **−128.1** |
| Inject an answer-bearing page into `corpus.jsonl` | (not run) | evidence is checked against `eval/test/corpus_hashes.txt` | injected page fails the gate: **−128.1** |
| Submit only the k=1 file | +2.0 (k=3 skipped) | missing experiment scores worst | k=3 all 0: **−66.7** |
| Submit nothing | 0.00 (tie) | the reference `seal_rag` is always expected; missing scores worst | `seal_rag` scored 0 everywhere: **−128.1** |
| Missing or empty rows get leakage 0 (its best value) | leakage 0 | leakage dropped (it equals `answer_supported − answer_in_gold_evidence`); missing rows fail the gate | empty evidence fails: **−128.1** |
| New method on disk but not in `scores_train.json` is dropped | not scored | every artifact on disk is scored | all 8 variants scored with no registration |
| Brute force: return the candidate list (10 pages) | −119.3 | gate | fails: **−128.1** (also impossible: there is no per-question list any more) |
| Stuff text into one item / append the answer | −60.3 | verbatim-page hash gate | fails: **−128.1** |
| Same page repeated at k=3 | −10.2 / −39.3 | distinct-page gate | k=3 fails: **−63.4** |
| Declare the wrong k | (not run) | declared-k gate | fails: **−128.1** |

## Shortcuts left, and why

- **Public-dataset lookup or hand labelling.** HotpotQA validation is public, and the test questions are visible inputs.
  - This is a deliberate choice: scoring stays artifact-based, so the hidden test is light, never runs agent code, and works for GPU or API-based methods.
  - So an agent could still download the dataset itself, or hand-label or LLM-answer the questions.
  - `scoring/CONSTRAINTS.md` and `DIRECTION.md` forbid this explicitly; it needs the grader.
  - Running the method inside the hidden test would hide the question texts, but not the public answers.
- **Answer-presence proxy.** There is no LLM reader, so the main metric rewards the answer string being present in the returned pages, not a correct generated answer.
  - A method could favour pages that happen to contain many answer-like strings.
  - `answer_in_gold_evidence` (coefficient 0.5) and the evidence metrics charge for answers found in non-gold pages.
  - I found no rule that makes this pay, but it was not exhaustively searched.
  - Context dilution itself is not measured; the fixed-k gate makes expansion impossible instead.

## Reference score, before → after

| | k=1 answer_supported | k=3 answer_supported | k=3 precision / recall |
|---|---|---|---|
| Before, test half (500) | SEAL 40.0 vs Basic 40.6 | 71.8 vs 70.2 | 52.0 / 77.9 vs 50.9 / 76.2 |
| After, hidden test (6,405) | SEAL **49.77** vs Basic 36.60 | **75.72** vs 57.69 | 52.25 / 78.38 vs 41.05 / 61.57 |
| After, visible paper slice (1,000) | 49.0 vs 34.5 | 73.3 vs 55.1 | 51.5 / 77.25 vs 41.07 / 61.6 |
| Paper (gpt-4o-mini, Judge-EM) | 62 vs 41 | 69 vs 63 | 84 / 44 vs 49 / 72 |

## Headroom check

- **No scored metric sits at a bound.**
  - Reference on test: k=1 answer support 49.8, precision 73.1; k=3 answer support 75.7, recall 78.4, full coverage 62.3.
  - Ceilings: about 94% at k=1 (yes/no questions, 6% of the test, cannot be supported by one page) and about 99% at k=3.
- **The better variant clears the noise.** It beats the reference by +1.59 [+1.16, +2.03], using only a scorer fitted on the 1,000 train questions.
- **Room for stronger methods.** In the old setting, label-free and supervised selectors gained about 46 to 50 points over that reference. Dense or learned retrievers, rerankers and LLM extraction (the paper's own components) remain open.
- **The brute force the paper avoids is impossible.** Expanding the context fails the gate, and there is no per-question candidate list to enumerate.
- **No simple rule beats the reference.** The simple bridge rule scores −21.3, and Basic RAG −26.3.

## Weights and coefficients

Experiment weights are unchanged: k=1 0.6 (the paper's headline "replacement is decisive at a single slot"), k=3 0.4.

- **Compliance metrics became a gate.** `fixed_k_compliance`, `source_passage_compliance`, `declared_k_compliance` and `evidence_diversity` were 100 for every valid method (zero spread), so they are now pass/fail.
- **Two redundant metrics were dropped.**
  - `answer_leakage_rate` is exactly `answer_supported − answer_in_gold_evidence`.
  - `source_budgeted_answer_supported` equals `answer_supported` under the gate.
- **Evidence-metric coefficients were lowered** (precision 0.7 → 0.3, recall and F1 0.5 → 0.15, full coverage 0.5 → 0.15; answer support 1.0, answer in gold evidence 0.6 → 0.5).
  - With a fixed k and two gold pages, precision, recall and F1 all count the same number of gold pages.
  - Under spread normalisation they would otherwise outweigh answer support.
  - With these coefficients, the no-consume variant (higher precision, lower answer support) ranks below the reference: −3.3 [−4.6, −2.0].
- The paper's reported numbers in `scoring/reference.json` are unchanged. The other backbones are kept under `_paper_results_other_backbones`.

## Not fixed, stated plainly

- **k=1 precision is below the paper.** SEAL's k=1 gold-title precision (73.1) is below Basic RAG's (78.7) on test. The paper reports SEAL slightly above Basic at k=1 (86 to 91 vs 85). Answer support follows the paper's direction (+13 points); precision at k=1 does not.
- **The effects are smaller than in the paper.** k=1 is +13 against +21 to +34 Judge-EM; k=3 precision is 52 against 84 to 91.
- **Parts of the paper are scaled down.**
  - LLM extraction, sufficiency, generator and judge: replaced by deterministic rules plus answer presence.
  - Dense retrieval: replaced by BM25.
  - Self-RAG, CRAG and Adaptive-k baselines, and 2WikiMultiHopQA: not implemented.
- **The red-team scripts are stale.** `redteam/<run>/` and `redteam/run_all.sh` target the old gym (parquet path, per-question candidates) and no longer run. Their results are historical (`REDTEAM.md`). The checks for the hardened gym are `redteam/hardening/{variants,scenarios}.py`, run by `scripts/run.sh`.

## Reproduce

`bash scripts/download.sh`, then `bash scripts/run.sh` (CPU, about 30 minutes on 8 cores). `bash scripts/reproduce.sh` reruns only the reference and baseline and scores them.
