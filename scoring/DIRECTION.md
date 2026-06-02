# Research Direction

## Research Problem

The benchmark studies fixed-budget evidence assembly for multi-hop retrieval-augmented question answering on HotpotQA. The core question is whether evidence selection can improve answer-supporting context quality without expanding the visible context.

## Core Contribution Scope

Future agents should work within retrieval and evidence-selection methods for fixed-size evidence sets. Valid improvements include better query analysis, candidate retrieval, evidence ranking, evidence-set revision, or local answer generation.

## Out of Bounds

- Reading all candidate passages at answer time while claiming fixed-`k` behavior.
- Returning expanded contexts or hidden evidence not counted by the evaluator.
- Using gold supporting-fact labels or answers during evidence selection.
- Switching to a supervised model trained on the evaluation labels to bypass the fixed-budget evidence-selection problem.
