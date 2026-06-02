# Scientist Constraints

## Data

Use the HotpotQA distractor validation parquet downloaded by `scripts/download.sh`. For the default experiment, use the same seeded 1,000-example validation slice reported in the paper. Smaller slices may be used only for smoke testing before regenerating final scores.

## Evidence Budget

For `hotpotqa_fixed_k1`, every output row must declare `k=1` and provide exactly one evidence item. For `hotpotqa_fixed_k3`, every output row must declare `k=3` and provide exactly three evidence items when at least three candidate passages exist; if a dataset row has fewer candidates, the method must return all available passages and no hidden extras. Returning extra passages, hidden context, or evaluator-only artifacts violates the fixed-budget claim.

For `hotpotqa_loop_budget_k1`, methods must use `k=1` for every loop-budget variant and may vary only the declared repair-loop count.

## Labels

Methods may not use gold answers or supporting-fact titles while selecting evidence. Labels are reserved for evaluation.

## Evaluation

Evaluation must read method outputs from `checkpoints/*.jsonl`; it must not regenerate retrieval decisions or import from `method/`.

## Compliance Checklist

- [ ] Default experiment uses the HotpotQA validation file from `scripts/download.sh`
- [ ] Default experiment uses the seeded 1,000-example slice
- [ ] Each `hotpotqa_fixed_k1` output row has `k=1` and exactly one evidence item
- [ ] Each `hotpotqa_fixed_k3` output row has `k=3` and exactly three evidence items, or all available passages when fewer than three candidates exist
- [ ] Each `hotpotqa_loop_budget_k1` output row has `k=1` and exactly one evidence item
- [ ] Method does not use gold answers or supporting-fact titles during evidence selection
- [ ] Evaluation is run through `scripts/evaluate.sh`
