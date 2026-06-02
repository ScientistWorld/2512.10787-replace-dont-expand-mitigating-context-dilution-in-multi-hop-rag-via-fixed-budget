# Research Direction

## Research Problem

The benchmark studies fixed-budget evidence assembly for multi-hop retrieval-augmented question answering on HotpotQA and 2WikiMultiHopQA. The core question is whether a controller can improve answer-supporting evidence quality without expanding the visible context.

## Core Contribution Scope

Future agents should work within retrieval-controller methods for fixed-size evidence sets. Valid improvements include better entity extraction, gap detection, micro-query generation, candidate ranking, replacement policies, or local answer generation.

## Out of Bounds

- Reading all candidate passages at answer time while claiming fixed-`k` behavior.
- Returning expanded contexts or hidden evidence not counted by the evaluator.
- Using gold supporting-fact labels or answers during evidence selection.
- Switching to a supervised model trained on the evaluation labels to bypass the controller problem.
