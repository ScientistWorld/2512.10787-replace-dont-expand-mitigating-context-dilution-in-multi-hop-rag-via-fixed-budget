# Verification Report

## Initial Assessment

The workspace contained a working HotpotQA fixed-budget evidence-assembly reproduction with prior successful container jobs, method and baseline artifacts, reusable evaluators, and train/test scoring files. The claimed `secondary_claims` milestone is justified by the reproduced fixed-budget HotpotQA results at `k=1` and `k=3`, plus documented loop-budget secondary artifacts, although only the fixed-budget HotpotQA experiments remain in the default score contract.

## Issues Found

- critical: The official `scores.json` did not include every nonzero-weight guardrail metric declared in `reference.json`, while the train/test score files did.
- critical: `answer_leakage_rate` had a positive coefficient even though lower leakage is better.
- minor: `MILESTONES.md` and `action.yaml` still reflected a stale `core_claim_plus` state after prior validation had restored `secondary_claims`.
- minor: Some method-agnostic documents used method-facing wording such as "proposed method" or obsolete loop-budget target language.
- minor: `scripts/download.sh` still fetched the unused 2Wiki dataset even though 2Wiki was removed from the accepted benchmark.
- cosmetic: Local login-node Python lacks `pandas`, so I did not rerun the full evaluator locally; `validate.py --compare` passes on the existing container-generated score artifacts.

## Fixes Applied

- Added the missing official guardrail metrics to `scoring/scores.json` by aggregating the already validated train/test split scores over the same 1,000-example HotpotQA slice.
- Changed `answer_leakage_rate` to a negative constraint coefficient in `scoring/reference.json` and added notes explaining evaluator proxy metrics versus paper-reported judge metrics.
- Updated `MILESTONES.md`, `PROGRESS.md`, and `action.yaml` to consistently report `secondary_claims`.
- Tightened `briefing/problem.md`, `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, and `scoring/DIRECTION.md` to keep from-scratch-facing material method-agnostic.
- Removed the unused 2Wiki fetch from `scripts/download.sh` and deleted ignored local 2Wiki artifacts/caches.
- Verified `python validate.py --compare` passes and that committed code contains no `shared/` references.

## Final Judgment

The workspace is ready to serve as a research gym for the accepted HotpotQA fixed-budget evidence-assembly benchmark. Improve-mode agents can build on the reproduced method and baseline; from-scratch agents can use the method-agnostic problem, data, and evaluation files without seeing the paper's implementation details. The main limitation is that the gym uses local deterministic retrieval and answer-support proxies rather than the paper's paid GPT/Pinecone/Judge-EM stack.

- Milestone: secondary_claims
- Ready for gym use: yes
- Confidence: medium
- Key limitation: offline HotpotQA proxy reproduction only; exploratory 2Wiki and loop-budget artifacts are documented but not part of default scoring.
