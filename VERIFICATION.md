# Verification Report

## Initial Assessment
The workspace entered final verification at `secondary_claims`. The reproduction artifacts were mostly complete: method and baseline outputs existed, default/train/test evaluation scripts were present, scoring files were populated, and the paper/problem/method documentation was filled in. The claimed milestone was justified after the final CPU smoke job `75573ceb-f9e` regenerated default, train, and test scores and passed `python validate.py --compare`.

## Issues Found
- critical: The default evaluator originally scored only hardcoded Basic and SEAL artifact paths, so a future method producing the documented output format would not be scored automatically.
- minor: The reference experiment weights were equal even though the target documentation identifies the fixed one-paragraph setting as the primary stress test.
- cosmetic: The externally reported job log paths were not accessible from this workspace path, but the same logs were available under `/home/user/jobs/75573ceb-f9e/`.

No method leaks were found in the strictly method-agnostic files checked: `briefing/problem.md`, `briefing/evaluation.md`, and `scoring/EXPERIMENTS.md`. The evaluation code does not import from `method/`, and the data/eval separation is clean.

## Fixes Applied
- Generalized `eval/evaluate_hotpotqa.py` and `scripts/evaluate.sh` so evaluation discovers any `checkpoints/*_hotpotqa_k*.jsonl` method artifacts and scores all compatible methods, while still supporting explicit artifact overrides.
- Adjusted `scoring/reference.json` weights to emphasize the primary fixed-k1 experiment while preserving the fixed-k3 secondary setting.
- Submitted CPU test job `75573ceb-f9e`; it completed with exit code 0, regenerated `scoring/scores.json`, `scoring/scores_train.json`, and `scoring/scores_test.json`, and reported `All checks passed.`

## Final Judgment
The workspace is ready to serve as a research gym in both improve and from-scratch modes. The visible scoring covers benefit and constraint metrics for the reproduced HotpotQA fixed-source experiments, evaluation reads method outputs rather than rerunning the method, train/test artifacts are complete and aligned, and `scripts/evaluate.sh` is reusable for arbitrary methods that emit the expected JSONL output format.

- Milestone: secondary_claims
- Ready for gym use: yes
- Confidence: medium
- Key limitation: The gym uses an offline HotpotQA proxy reproduction; 2Wiki and loop-budget exploratory results are documented but excluded from default scoring.

## Iteration 11 (hardening)

The gym was redesigned after the red-team audit; see `HARDENING.md`. Job `8ed1ad33-0cc` reran the reference and the baseline from the final code, checked variants and shortcuts through the hidden test, and regenerated `scores.json`, `scores_train.json` and `scores_test.json`. `python validate.py --compare --post-design` passed (`redteam/hardening/results/validate.log`).
