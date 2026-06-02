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

## 2wiki_fixed_k1

This experiment tests one-slot evidence assembly on a seeded 2WikiMultiHopQA validation slice. It uses the same output contract as the HotpotQA setting: each method must return exactly one visible evidence item per question.

The experiment establishes whether answer support and supporting-title quality transfer to a different multi-hop dataset while preserving the one-passage budget.

## 2wiki_fixed_k3

This experiment tests 2WikiMultiHopQA with three visible evidence slots per question. It checks whether a method can assemble complementary evidence across a broader compositional-reasoning benchmark.

The experiment establishes whether the final three-passage context improves answer support without returning hidden or extra evidence.

## 2wiki_fixed_k5

This experiment tests 2WikiMultiHopQA with five visible evidence slots, the paper's context-dilution setting. Larger budgets give retrieval more room but also admit more distractors.

The experiment establishes whether a method can keep supporting evidence quality high under the larger fixed budget instead of simply accumulating topical but irrelevant passages.
