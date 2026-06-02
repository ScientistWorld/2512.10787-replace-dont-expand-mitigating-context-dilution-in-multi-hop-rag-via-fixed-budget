# Scientist Constraints

## Data

Use the HotpotQA distractor validation parquet downloaded by `scripts/download.sh`. For the default experiment, use the same seeded 200-example validation slice. Additional experiments may use larger slices, but they must be reported under separate experiment names.

## Evidence Budget

For `hotpotqa_fixed_k1`, every output row must declare `k=1` and provide exactly one evidence item. Returning extra passages, hidden context, or evaluator-only artifacts violates the fixed-budget claim.

## Labels

Methods may not use gold answers or supporting-fact titles while selecting evidence. Labels are reserved for evaluation.

## Evaluation

Evaluation must read method outputs from `checkpoints/*.jsonl`; it must not regenerate retrieval decisions or import from `method/`.

## Compliance Checklist

- [ ] Default experiment uses the HotpotQA validation file from `scripts/download.sh`
- [ ] Default experiment uses the seeded 200-example slice
- [ ] Each default output row has `k=1`
- [ ] Each default output row contains exactly one evidence item
- [ ] Method does not use gold answers or supporting-fact titles during evidence selection
- [ ] Evaluation is run through `scripts/evaluate.sh`
