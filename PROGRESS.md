# Progress

## What Works

- Read the paper and identified the central claim: fixed-budget evidence repair should replace distractors instead of expanding context.
- Cloned and inspected the authors' GitHub release in `tmp/SEAL-RAG`; it depends on OpenAI and Pinecone.
- Implemented a local SEAL-RAG controller in `method/` with entity ledger extraction, gap specification, targeted micro-queries, entity-first utility scoring, fixed-`k` replacement, hysteresis, and a dwell guard.
- Implemented Basic RAG in `baseline/`.
- Implemented reusable evaluation in `eval/` that reads JSONL artifacts and writes `scoring/scores.json`.
- Downloaded the HotpotQA distractor validation parquet into `data/downloads/hotpotqa/`.

## Results

No compute job has completed yet. The next submitted CPU job will run Basic RAG, SEAL-RAG, evaluation, and `validate.py --compare` on 200 HotpotQA validation examples.

## Remaining

- Run the first job and inspect scores.
- If the method does not beat Basic RAG on answer support or evidence quality, tune the local gap and replacement heuristics without using gold labels.

## Issues

- The paper's original OpenAI/Pinecone stack cannot run on offline compute nodes and paid APIs are disallowed.
- Job `027597f7-bf1` failed before running experiments because Python script execution from `baseline/` did not include the workspace root on `sys.path`. Fixed by exporting `PYTHONPATH=/home/user` in all entry scripts and adding package `__init__.py` files.
- Job `df715b23-261` reached dataset loading but failed because pandas returned array-like nested fields whose truth value is ambiguous. Fixed the HotpotQA loader to explicitly convert nested Arrow/Numpy values to lists before iterating.

## Deviations from Paper

- The paper uses OpenAI embeddings, Pinecone, and GPT-4-family LLM calls. This reproduction uses local deterministic TF-IDF retrieval and heuristic entity extraction/query generation while preserving the paper's controller procedure.
- The first experiment uses HotpotQA only and a 200-example seeded validation slice rather than the full 1,000-example slice.
- `answer_supported` is an offline support proxy for Judge-EM; evidence precision/recall/F1 preserve the paper's main evidence-quality metrics.
