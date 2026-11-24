# Experiment Overview

Both experiments use the same 66,581-page HotpotQA corpus and shared index, the same 6,405 hidden test questions (and 1,000 visible train questions), and the same pass/fail fixed-budget gate: exactly `k` distinct verbatim corpus pages for every question, or the experiment scores 0.

## hotpotqa_fixed_k1 (weight 0.6)

The strictest budget: one page per question. For multi-hop questions, the single slot usually has to hold a page the question does not name: the answer sits on the second page, reachable only through the first. This experiment establishes whether a method fills the one visible slot with the page that actually supports the answer, rather than the page that merely matches the question best.

## hotpotqa_fixed_k3 (weight 0.4)

The standard budget: three pages per question. This experiment establishes whether a method uses the three slots to hold complementary evidence (both hops of the question) instead of near-duplicates or topical distractors, raising answer support and evidence precision without returning more pages.
