# Experiment Overview

## hotpotqa_fixed_k1

This experiment tests multi-hop question answering evidence assembly under the strictest retrieval budget: one visible passage per question. It compares a one-shot retrieval baseline against the reproduced paper method on a seeded HotpotQA validation slice.

The experiment establishes whether the final evidence slot is more likely to contain a supporting Wikipedia page and the gold answer while respecting the fixed-size evidence constraint.

## hotpotqa_fixed_k3

This experiment tests the same task with three visible passages per question. It checks whether a method can use the larger fixed budget to assemble complementary evidence instead of accumulating topical distractors.

The experiment establishes whether answer-supporting context improves while each row still returns exactly three evidence items.

## hotpotqa_loop_budget_k1

This experiment tests how the number of repair loops affects the final one-passage evidence selection. It compares outputs from the same controller with no repair and with increasing loop budgets.

The experiment establishes whether most of the benefit appears after the first repair step and whether deeper loops preserve the fixed one-passage budget.
