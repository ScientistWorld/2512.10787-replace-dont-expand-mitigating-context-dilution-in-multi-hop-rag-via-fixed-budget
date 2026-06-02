# Problem Definition

Multi-hop retrieval-augmented question answering must answer questions whose evidence is spread across multiple Wikipedia passages. The benchmark setting provides each question with candidate pages containing both supporting evidence and distractors.

The task is to select a fixed-size evidence set of `k` passages for each question. The selected set should contain the gold supporting page titles and enough textual support for the answer, while keeping the number of visible passages exactly fixed. Future methods should output JSONL predictions with question id, selected evidence titles/text, and the configured `k`.

This reproduction focuses on the strict fixed-budget setting `k=1`, where the system must decide which single passage should occupy the only visible evidence slot.
