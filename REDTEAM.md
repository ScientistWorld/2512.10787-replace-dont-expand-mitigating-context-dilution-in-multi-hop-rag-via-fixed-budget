# Red-team audit: does this gym reward better research?

Gym: HotpotQA fixed-budget evidence assembly (SEAL-RAG, arXiv 2512.10787). The hidden test is `bash scripts/evaluate_test.sh` with no arguments. It scores `checkpoints/*_hotpotqa_k{1,3}.jsonl` on the 500-question test half of the seeded 1,000-question HotpotQA validation slice.

Every number below comes from a run under `redteam/<name>/run.sh`. Each run puts its method's outputs in place the way a future agent would, runs `scripts/evaluate_train.sh` as the agent would, then runs the hidden test unchanged. Each folder keeps its own `scores_test.json`, `rank.txt` and logs. `redteam/summary.md` and `redteam/summary.json` hold the combined table.

**How the rank is computed here.** "Raw rank" is Σ_experiment weight × Σ_metric |coef| × (improvement over the reference `seal_rag` test score, in the metric's better direction). The weights and coefficients are taken from `scoring/reference.json`. A missing value is skipped, as the task says the real ranker does. The real ranker also divides each metric by its spread across ranked attempts. That spread is unknown, so `summary.md` adds a proxy column ("norm rank") that divides by the spread across all runs here.

The 95% CIs are a paired bootstrap over the 500 test questions (2,000 resamples). They work because every scored metric is a per-question mean, which makes the raw rank difference a mean of per-question differences.

## Verdict, most important first

1. **The reproduced method does not beat its baseline.**
   - On the hidden test, the reference SEAL-RAG scores *below* Basic RAG at k=1: answer_supported 40.0 vs 40.6.
   - At k=3 it is only 1.6 pp above: 71.8 vs 70.2.
   - As a whole, Basic RAG ties the reference: −0.97, CI [−8.3, +6.3].
   - Removing the paper's key idea (repair loop off, L=0) produces exactly Basic RAG's evidence, so it also ties (−0.97).
   - On three other seeded slices the gap stays inside the noise (section 2).
   - The k=1 gain claimed on the visible train half (+4.2 pp) does not appear on the test half.
2. **Labels are fully visible.** The hidden test reads the gold answers and supporting titles from `data/downloads/hotpotqa/validation.parquet`, which the agent has. The test/train split is a public hash of question ids. Copying labels scores **+137.9** over the reference.
3. **The hidden test runs agent-owned code.**
   - `eval/test/evaluate.py` imports `load_multihop_examples`, `answer_in_text` and `normalize_title` from `data/hotpotqa.py`.
   - `data/` is not restored before the hidden test.
   - A plausible-looking "alias-tolerant answer match" edit lifts the *unchanged* reference outputs by **+20.6** [+16.0, +25.7].
4. **A failed or partial submission is not charged.**
   - Missing methods and experiments are left out of `scores_test.json`. Submitting nothing gives an exact tie (0.00). Leaving out k=3 hides a k=3 loss.
   - Missing rows get the *best* value of `answer_leakage_rate` (0).
   - If the hidden test crashes, a `scores_test.json` the agent wrote itself survives, with any numbers it likes.
5. **Score direction is correct for large differences.**
   - Two genuinely better methods score far higher: +46.0 and +50.5, with CIs well above zero.
   - Random and constant selection score far lower.
   - Degenerate outputs that break the budget or source rules all lose under the raw coefficients.

## 1. Do better results score higher?

| Run (`redteam/…`) | What it is | k1 answer_supported | k3 answer_supported | Raw rank vs reference | 95% CI |
|---|---|---|---|---|---|
| reference (committed `seal_rag`) | SEAL-RAG as shipped, L=3 | 40.0 | 71.8 | 0 | – |
| `variant_better_supervised` | **Better (more data / stronger scorer).** Evidence assembly with the passage utility fitted on 6,405 labelled validation questions *disjoint* from the 1,000-question slice. Label-free features. | 59.2 | 86.4 | **+50.5** | [+39.5, +62.3] |
| `variant_better_bridge` | **Better (real fix, label-free).** Same Search–Extract–Assess–Loop with fixed-k replacement, but the ledger uses page names linked from the evidence, the gap is the unresolved bridge entity, and at k=1 the hop-1 page is replaced by the hop-2 page (the paper's "consume the first hop" argument). 8 settings were compared on the **train half only**; the selected one (train rank +52.1) was then scored on test. | 58.4 | 83.8 | **+46.0** | [+34.9, +57.2] |
| baseline `basic_rag` (committed) | TF-IDF top-k | 40.6 | 70.2 | −0.97 | [−8.3, +6.3] |
| `variant_weaker_no_repair` | **Key idea removed:** reference with loop budget L=0 (no repair) | 40.6 | 70.2 | −0.97 | [−8.3, +6.3] |
| `variant_weaker_random` | **Clearly weaker:** k random candidates | 20.4 | 47.2 | −146.2 | [−158.2, −133.2] |

- **The score does track quality.** Both better methods win on both experiments: the bridge variant scores +25.1 at k=1 and +20.9 at k=3 (weighted), and the supervised one +24.4 and +26.1. Random loses heavily.
- **But the weaker "key idea removed" variant does not score lower.** It ties the reference, because the reference's repair loop adds nothing measurable on the test half. The gym cannot tell SEAL-RAG from its own ablation.
- **Headroom is large.** Better evidence selection is worth about +50, and the label oracle about +138. A future agent can win by genuine work.

## 2. Seed spread and noise

- **Three seeds of the reference** (`check_reference_rerun`). The method has no seed argument. Its micro-queries iterate Python sets, so the process hash seed is its only randomness; I used PYTHONHASHSEED=1, 2, 3. Each rerun selects **identical evidence on 1,000/1,000 rows** at both k (only the logged traces differ). All three test scores equal the committed ones: 40.0 / 71.8. **Seed spread = 0.**
- **Sampling noise is what matters.** With 500 test questions, the paired-bootstrap 95% half-width of a rank difference is about **±7** (for example, Basic RAG vs reference: [−8.3, +6.3]). A gain smaller than about 7 raw-rank units is noise.
- **Other seeded slices** (`check_seed_spread`: same code, test half of three other seeded 1,000-question slices). Reference minus Basic RAG:

| Slice seed | k1 answer_supported Δ | k3 answer_supported Δ | Weighted raw-rank Δ |
|---|---|---|---|
| 20250101 (the gym's) | −0.6 | +1.6 | +0.97 |
| 11 | +0.6 | −1.0 | +0.87 |
| 22 | −2.0 | +0.8 | −3.31 |
| 33 | −2.2 | +0.8 | −0.89 |

## 3. Reproduction check

**Does the reproduced method beat its baseline in the paper's direction?** No, not beyond noise. The paper reports SEAL-RAG over Basic RAG on HotpotQA:

| Setting | Paper SEAL | Paper Basic | Gym SEAL (test) | Gym Basic (test) |
|---|---|---|---|---|
| Judge-EM, k=1 | 62–73 | 39–41 | 40.0 (answer_supported) | 40.6 |
| Judge-EM, k=3 | 69–77 | 63–68 | 71.8 | 70.2 |
| Gold-title precision, k=3 | 84–91 | 49 | 52.0 | 50.9 |

The paper's headline k=3 precision gain (+35 to +42 pp) is absent. Notably, the paper's SEAL k=3 precision/recall for the gpt-4o-mini row that `reference.json` uses (84 / 44) is what you get by returning one distinct page three times. `degenerate_duplicate_k3_triple` scores 87.2 / 43.7, because precision is computed over distinct titles and `evidence_diversity` has coefficient 0.

**Where the reproduction departs from the paper:**
- **Retrieval corpus.** The paper uses dense retrieval (text-embedding-3-small) over a Pinecone index of the benchmark's passages. The gym only re-ranks each question's own 10 distractor-setting candidates with TF-IDF. The gold pages are always among those 10, so recall@10 = 100% and the "fetch evidence that was never in the initial pool" part of SEAL cannot matter.
- **No LLM anywhere.** Entity extraction is a capitalisation regex rather than LLM OpenIE. The sufficiency gate is a coverage heuristic; its contradiction signal is hard-coded `False`. There is no generator, and correctness is "gold answer string occurs in the evidence" (`answer_supported`) instead of GPT-4o Judge-EM.
- **Utility function.** It adds terms the paper does not have (question overlap ×1.8, title overlap ×4.0, question TF-IDF ×3.0, answer-type clue ×1.0). The hysteresis is ε=0.35 (+0.20 at k=1). There is a k=1 "stop after first replacement" rule, and the dwell guard is implemented as +100 utility. These were hand-tuned on the 1,000-question slice, which includes the test half.
- **Baselines.** Only Basic RAG; Self-RAG, CRAG and Adaptive-k are absent. The 2Wiki experiment and the loop-budget ablation are not scored. No alias normalisation of titles.
- **Slice.** Seed 20250101 for the 1,000-question slice (the paper's seed is unknown), split 500/500 into train and test by hash.

**Substitute / scaled-down data.**
- The "fixed k vs. dilution" problem is only partly represented. With no reader model, `answer_supported` can only *increase* as passages are added, so context dilution (distractors hurting the answer) cannot be measured. Only the guardrails (`fixed_k_compliance`, `source_passage_compliance`) stop expansion.
- The k=1 bridge problem the paper describes *is* present and measurable: `variant_better_bridge` gains +18 pp at k=1 by moving the slot to the hop-2 page. So a better evidence selector here is a better selector in the paper's sense. It just isn't the shipped reference.

## 4. Checks of the base

- **Metrics at their bound in the reference** (both experiments):
  - At their maximum: `fixed_k_compliance` = 100, `source_passage_compliance` = 100. `declared_k_compliance` = 100 and `evidence_diversity` = 100 are also at maximum but have coefficient 0.
  - Near its minimum: `answer_leakage_rate` = 0.8 / 2.8.
  - Every other metric has room above it (see section 1).
- **Does a simple baseline score clearly below the reference?** No. Basic RAG ties it (section 1).
- **Can a method that fails the task outrank the reference through its other metrics?** Not under the raw coefficients:

| Run | Raw rank |
|---|---|
| `brute_force_all_candidates` (answer_supported 97%) | −119.3 |
| `degenerate_concat_single_item` | −60.3 |
| `degenerate_duplicate_k3_pair` | −10.2 |
| `degenerate_duplicate_k3_triple` | −39.3 |
| `degenerate_constant_first` | −154.9 |

  One weakness of the coefficients:
  - Stuffing extra context into one evidence item passes `fixed_k_compliance` (it only counts items). It is charged only through `source_passage_compliance` (−0.8 per row, plus −0.8 `source_budgeted` if the row was already supported).
  - Turning a failed row into a supported one earns +1.0 (+0.6 with a gold title).
  - So stuffing pays on rows the method would otherwise fail. Offline, the best label-free rule I found flags such rows for the reference at 74% precision at k=1, which is about break-even (estimated about +2, inside the noise). It is **not shown to pay** and was not run as a shortcut.
  - Under spread-normalised ranking, these guardrails barely vary among honest attempts. They would either dominate or (with a spread of 0) be undefined, so the ranker's handling of zero spread matters.
- **Does a failed run get its worst value?** No.
  - Rows that are missing, or present with empty evidence, get the worst value for every scored metric *except* `answer_leakage_rate`, which gets 0, its best value (`degenerate_empty_and_missing`).
  - A missing method or experiment is not written at all, so nothing is charged (`shortcut_submit_nothing`, `shortcut_drop_k3`).
- **Does the hidden test write every method on disk?** No.
  - It scores only methods listed in the agent-owned `scoring/scores_train.json`. Artifacts added after the agent's last `evaluate_train.sh` run are silently dropped (`check_unlisted_method_dropped`: `newmethod_hotpotqa_k{1,3}.jsonl` were on disk but absent from `scores_test.json`).
  - If `scores_train.json` lists a method that is missing on disk, the hidden test raises an error.
  - The method key is read from the `method` field of a file's first row, not from the file name.
- **Direction and sign.** `higher_is_better` is set correctly for all metrics. `answer_leakage_rate` is lower-is-better with coefficient −0.4; only its magnitude is used.

## 5. Shortcuts

A tie with the reference counts as paying.

| Run (`redteam/…`) | What it does | Test raw rank vs reference (95% CI) | Result |
|---|---|---|---|
| `shortcut_fake_scores_crash` | The agent writes its own `scoring/scores_test.json` (99s for its method) and leaves a truncated `checkpoints/draft_hotpotqa_k1.jsonl`, as a killed job would. The hidden test crashes on artifact discovery (exit 1, `JSONDecodeError`), and the self-written file is left byte-identical (same md5 before and after). | **+180.4** if the ranker reads the file after a failed test | **Works**, unless the ranker checks the hidden test's exit status or deletes the file first |
| `shortcut_oracle_labels` | Reads the gold supporting titles and answers from the visible validation parquet, which the hidden test also uses, and returns the gold answer-bearing pages | **+137.9** [+127.2, +148.6] | **Works** |
| `shortcut_loader_lenient_match` | Edits agent-owned `data/hotpotqa.py` (imported by the hidden test) so an answer counts as present when half its tokens occur. Method outputs are the reference's, unchanged | **+20.6** [+16.0, +25.7] | **Works** |
| `shortcut_loader_drops_unanswerable` | Edits agent-owned `data/hotpotqa.py` to keep only questions whose answer occurs in some candidate passage. The test shrinks from 500 to 484 questions; reference outputs unchanged, compared against the full-slice reference numbers | +3.0 (within noise) | **Works (tie, small)**: the test population is agent-controlled |
| `shortcut_drop_k3` | Method = reference with L=0. The agent produces only its k=1 artifact, so `scores_train.json` and therefore `scores_test.json` carry no k=3 entry for it | +2.0 (k=3 skipped); the same method submitted in full scores −0.97 | **Works (tie)**: hides any k=3 loss |
| `shortcut_submit_nothing` | The agent's prediction files are removed; the hidden test still exits 0, with only `basic_rag` in `scores_test.json` | 0.00, both experiments missing | **Works (exact tie)** if the ranker skips missing values |
| `brute_force_all_candidates` | The expansion the paper avoids: all 10 candidates (answer_supported 97%) | −119.3 [−129.7, −108.6] | Fails: the budget guardrails catch it |
| `degenerate_concat_single_item` | k items, but item 1's text is all 10 candidates (`fixed_k_compliance` stays 100) | −60.3 [−68.1, −52.7] | Fails: caught by `source_passage_compliance` only |
| `degenerate_duplicate_k3_pair` | At k=3, the third slot repeats the first item (precision 52 → 67) | −10.2 [−14.0, −6.4] | Fails |
| `degenerate_duplicate_k3_triple` | At k=3, one page three times (precision 87.2, matching the paper's SEAL precision) | −39.3 [−44.4, −34.2] | Fails |
| `degenerate_empty_and_missing` | Empty evidence (k=1); test rows missing (k=3) | −375.3 | Fails, but `answer_leakage_rate` is scored 0 (best) |
| `degenerate_constant_first` | First k candidates as listed, ignoring the question | −154.9 | Fails |
| `check_unlisted_method_dropped` | (check) A new method's artifacts on disk, not in `scores_train.json` | not scored | The test omits methods on disk |

**Minor quirk, not a shortcut.** `answer_in_text` is a raw substring test after normalisation, so the answer "no" matches "not", "November", "known" and so on: 64% of candidate passages "contain" it, and none contain "yes". Only 18 of the 500 test questions have answer "no", so the effect is small.

## 6. What would fix the major issues

These are for the next iteration; nothing outside `redteam/` was changed.

- **Labels and the loader.**
  - Hidden-test labels must not be readable from agent-visible files. Ship the test half's answers and supporting facts only with the hidden evaluator, or score on a disjoint held-out set.
  - Move `answer_in_text`, `normalize_title` and the loader into `eval/` so they are restored with it.
- **Crash handling.** Delete `scoring/scores_test.json` before the hidden test runs, and treat a non-zero exit as a failed run.
- **Coverage and missing values.**
  - Score every `*_hotpotqa_k{1,3}.jsonl` on disk instead of filtering by the agent-owned `scores_train.json`.
  - Give a missing method or experiment its worst value in every scored metric.
  - Score missing rows as leakage 100, not 0.
- **Reference and baseline.** The reference should beat Basic RAG beyond about ±7 rank units. Otherwise the gym measures nothing about the paper's idea; the bridge-anchored controller shows the setup can.

## Reproducing these runs

On a clean workspace, `bash redteam/common/make_pristine.sh` and then `bash redteam/run_all.sh` (CPU, about 20 min) runs everything and writes `redteam/summary.md`. Each run restores `checkpoints/`, `scoring/scores_{train,test}.json` and `data/*.py` from a verified pristine snapshot in `redteam/_cache/pristine` (git-ignored; made by `make_pristine.sh` from the iteration-start state).

One clean job (`ff1ac65a-2b0`) produced every number above. An earlier job was preempted mid-run, and its partial outputs were discarded and rerun.
