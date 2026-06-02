# Experiment Overview

## hotpotqa_fixed_k1

This experiment tests multi-hop question answering evidence assembly under the strictest retrieval budget: one visible passage per question. It compares a one-shot retrieval baseline against the reproduced paper method on a seeded HotpotQA validation slice.

The experiment establishes whether the final evidence slot is more likely to contain a supporting Wikipedia page and the gold answer while respecting the fixed-size evidence constraint.
