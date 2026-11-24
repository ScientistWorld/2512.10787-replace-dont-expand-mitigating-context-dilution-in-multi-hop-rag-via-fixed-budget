# Research Direction

## Research Problem

Fixed-budget evidence assembly for multi-hop retrieval-augmented QA: with a strict budget of `k` visible pages, choose the pages so that the answer and its supporting facts are present. Expanding the context is not an option, so the problem is the composition of the `k` slots, not recall at large depth.

## Core Contribution Scope

Work on how the `k` slots get filled from the shared corpus:
- query analysis and decomposition,
- retrieval and re-retrieval (sparse, dense, hybrid; queries issued during selection),
- entity linking and bridge resolution,
- candidate scoring (hand-designed or learned on the train questions or other non-validation data),
- the decision of which page to keep or replace under the budget.

The current reference controller is strongest at `k=1` and leaves the most room at `k=3`, on comparison questions, and when the first retrieved page is not one of the supporting pages.

## Out of Bounds

- Returning more than `k` pages, or text not copied verbatim from the corpus (concatenations, summaries, appended answers).
- Any use of test-question labels, including looking questions up in public copies of HotpotQA validation or using models trained on validation labels.
- Editing `eval/` or relying on files the hidden test does not read.
