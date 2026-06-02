# Paper's Method

The paper proposes SEAL-RAG, a training-free fixed-budget RAG controller for multi-hop questions. Instead of appending more passages when retrieval is incomplete, the controller maintains exactly `k` evidence slots and iteratively repairs their contents.

The implemented loop mirrors the paper's Search, Extract, Assess, Loop cycle:

1. Retrieve an initial top-`k` evidence buffer.
2. Extract an entity ledger from the current evidence, including named entities and dates.
3. Build an explicit gap specification by comparing question needs with ledger coverage.
4. Issue a targeted micro-query for the missing entity, relation, or qualifier.
5. Score candidates with entity-first utility: gap coverage, corroboration, novelty, and redundancy penalty.
6. Replace the lowest-utility evidence item only when the candidate improves utility beyond a hysteresis threshold, while keeping the buffer size fixed.

The paper's original implementation used OpenAI embeddings, Pinecone, and GPT-4-family models. This environment preserves the controller computation but replaces external services with local deterministic retrieval over the provided HotpotQA and 2WikiMultiHopQA distractor contexts, because compute jobs have no internet and paid API calls are disallowed.
