# Problem Definition

Multi-hop question answering needs evidence spread over several Wikipedia pages: a question names one entity, and the answer usually sits on the page of a second entity that only the first page connects to. A retrieval-augmented system can show its reader only a small, fixed number of pages. The problem is to choose which pages fill those slots.

**Task: fixed-budget evidence assembly.** For every question, return exactly `k` distinct pages from a shared corpus, so that the pages hold the answer and the supporting facts. The budget is fixed: a method may read, search and score as many pages as it likes while deciding, but what it returns is exactly `k` pages, each copied verbatim from the corpus. Two budgets are scored: `k=1` and `k=3`.

**Corpus and index.** All 66,581 pages of the HotpotQA distractor-setting validation set (one page = `"<title>: " + sentences`), in `data/downloads/hotpotqa/corpus.jsonl`. A shared BM25 index over it is provided (`data/retrieval.py`, `data.hotpotqa.load_corpus()`); any other retrieval over the same corpus is allowed. Each question's own candidate list is *not* given: evidence must be found in the whole corpus.

**Questions.**
- `data/downloads/hotpotqa/train.jsonl`: 1,000 questions (the seeded 1,000-question validation slice used in the paper's protocol) with the gold answer and supporting page titles. Use them for development and fitting.
- `data/downloads/hotpotqa/test_questions.jsonl`: 6,405 further validation questions (all the others), question text only. Their labels are hidden and are used only by the hidden test.

`bash scripts/download.sh` fetches the public data; `bash scripts/prepare.sh` (run automatically by the scripts) builds the three files.

**Output.** For each budget, write `checkpoints/<method>_hotpotqa_k<k>.jsonl` (`k` = 1 or 3) with one JSON line per question, for all 7,405 train and test questions:

```json
{"id": "<question id>", "k": 1, "evidence": [{"title": "<corpus title>", "text": "<corpus text, verbatim>"}]}
```

`<method>` is any name made of letters, digits, `_`, `.` or `-`. Extra fields (for example a trace) are ignored. The name `basic_rag` is reserved for the baseline that the scorers compute themselves.
