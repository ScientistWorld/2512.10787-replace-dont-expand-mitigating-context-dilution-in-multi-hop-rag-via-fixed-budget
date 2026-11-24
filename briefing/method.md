# Paper's Method

SEAL-RAG (Lahmy & Yozevitch, arXiv 2512.10787) is a training-free controller for fixed-budget evidence assembly. It never expands the context. It keeps exactly `k` evidence slots and repairs their contents in a Search → Extract → Assess → Loop cycle ("replace, don't expand").

`method/seal_rag.py` implements that controller over the gym's shared BM25 index of all HotpotQA pages:

1. **Search.** `E_0` = BM25 top-`k` pages for the question.
2. **Extract.** An entity ledger `U_t` is built from every page that has entered `E`: entities linked through an alias (redirect) map of page titles, `(page, sentence, entity)` relations, terms, and provenance. The ledger is cumulative: a page evicted from a slot stays known.
3. **Assess.** A sufficiency gate checks coverage of the question terms, an answer-type qualifier (date or number when the question asks for one), and the absence of open gaps. The explicit gap specification `G_t = N(q) \ U_t` uses the paper's three gap types:
   - *missing entity*: an entity named in the question whose page has not been seen, or a bridge entity referenced by the hop-1 page whose page is not in the evidence;
   - *missing relation*: question terms the evidence does not cover, or a missing reverse link to the hop-1 entity;
   - *missing qualifier*: the asked-for date or number is absent.
4. **Loop.** One atomic micro-query per gap (gap entity + uncovered relation terms), `M=20` candidates per micro-query. Entity-first utility `S(c) = λ1·GapCov + λ2·Corr + λ3·Nov − λ4·Red` (λ = 1, 1, 0.2, 0.5). The lowest-utility evidence page is replaced when `S(c*) > S(v) + ε` (ε = 0.25). A dwell-time guard protects a newly inserted page for one iteration, and a blocklist holds unproductive queries and pages. The loop budget is `L=5`, the paper's main setting.

With `k=1` the hop-1 page is *consumed* into the ledger: its facts stay known, and the single slot is freed for the answer-bearing page (paper §5.1, "retrieval-time reasoning"). With `k>1` both hops stay in the evidence. For a comparison question at `k=1`, both compared pages are read into the ledger, and the slot keeps the entity favoured by the compared year (paper Case B).

**Deviations from the paper.** The paper uses `text-embedding-3-small` + Pinecone and GPT-4-family models for extraction, sufficiency and generation, plus a GPT-4o judge. Here, retrieval is BM25, extraction and sufficiency are deterministic rules (alias-map entity linking, term coverage, answer-type cues), and answer correctness is measured as answer support in the returned evidence instead of an LLM reader plus judge. The controller structure, the fixed-`k` replacement rule, `L=5` and `M=20` follow the paper.

`baseline/basic_rag.py` is the paper's Basic RAG: one retrieval pass, keep the top `k`.
