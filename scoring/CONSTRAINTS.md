# Scientist Constraints

## Data

Use the HotpotQA distractor validation parquet and 2WikiMultiHopQA dev JSON downloaded by `scripts/download.sh`. For the default HotpotQA experiments, use the seeded 1,000-example validation slice reported in the paper. For the 2Wiki experiments, use the seeded 200-example validation slice reported in the paper. Smaller slices may be used only for smoke testing before regenerating final scores.

## Evidence Budget

For `hotpotqa_fixed_k1`, every output row must declare `k=1` and provide exactly one evidence item. For `hotpotqa_fixed_k3`, every output row must declare `k=3` and provide exactly three evidence items when at least three candidate passages exist; if a dataset row has fewer candidates, the method must return all available passages and no hidden extras. Returning extra passages, hidden context, or evaluator-only artifacts violates the fixed-budget claim.

For `hotpotqa_loop_budget_k1`, methods must use `k=1` for every loop-budget variant and may vary only the declared repair-loop count.

For `2wiki_fixed_k1`, `2wiki_fixed_k3`, and `2wiki_fixed_k5`, every output row must declare the matching `k` and provide exactly that many evidence items when enough candidate passages exist. Returning hidden 2Wiki context outside the evidence list violates the fixed-budget claim.

## Labels

Methods may not use gold answers or supporting-fact titles while selecting evidence. Labels are reserved for evaluation.

## Evaluation

Evaluation must read method outputs from `checkpoints/*.jsonl`; it must not regenerate retrieval decisions or import from `method/`.

## Compliance Checklist

- [ ] Default experiment uses the HotpotQA validation file from `scripts/download.sh`
- [ ] Default experiment uses the seeded 1,000-example slice
- [ ] 2Wiki experiments use the 2Wiki dev file from `scripts/download.sh`
- [ ] 2Wiki experiments use the seeded 200-example slice
- [ ] Each `hotpotqa_fixed_k1` output row has `k=1` and exactly one evidence item
- [ ] Each `hotpotqa_fixed_k3` output row has `k=3` and exactly three evidence items, or all available passages when fewer than three candidates exist
- [ ] Each `hotpotqa_loop_budget_k1` output row has `k=1` and exactly one evidence item
- [ ] Each 2Wiki fixed-budget output row has the declared `k` and exactly that many evidence items, or all available passages when fewer candidates exist
- [ ] Method does not use gold answers or supporting-fact titles during evidence selection
- [ ] Evaluation is run through `scripts/evaluate.sh`
