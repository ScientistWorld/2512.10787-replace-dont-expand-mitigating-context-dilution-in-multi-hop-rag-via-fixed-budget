"""SEAL-RAG (Search -> Extract -> Assess -> Loop) fixed-budget evidence controller.

Implements the controller of Lahmy & Yozevitch (arXiv 2512.10787, Sec. 3) over
the gym's shared BM25 index of HotpotQA pages:

  Search   E_0 = top-k pages for the question (fixed size k, never expanded).
  Extract  Entity ledger U_t: entities with aliases (alias map built from page
           titles, i.e. a redirect map), relations (head page, sentence, tail
           entity), qualifiers, provenance. The ledger caches every page that
           entered E (cached_entities_update), so a consumed hop stays known.
  Assess   Sufficiency gate over coverage, answerability (answer-type
           qualifier present), corroboration of the bridge, open gaps.
           Explicit gap specification G_t = N(q) \\ U_t with the paper's three
           gap types: missing entity (question anchor or bridge entity named
           by a relation of the hop-1 evidence), missing relation (question
           terms not covered; reverse links to the hop-1 entity), missing
           qualifier (answer type absent).
  Loop     Atomic micro-queries per gap (entity + uncovered relation terms),
           M=20 candidates per micro-query, entity-first utility
           S(c) = l1*GapCov + l2*Corr + l3*Nov - l4*Red, replace the
           lowest-utility victim when S(c*) > S(v) + eps (hysteresis),
           dwell-time guard (a page inserted at step t cannot be evicted at
           t+1), blocklist B_t of unproductive queries and pages, loop budget L.

  With k=1 the needs are met by the ledger ("the controller resolves the
  bridge entity into the ledger, effectively consuming the first hop"), so the
  single slot is freed for the answer-bearing page; with k>1 the needed pages
  must stay in E. For a comparison question at k=1 both entities are read into
  the ledger and the slot keeps the entity favoured by the compared qualifier
  (paper Case B).

LLM-based extraction / sufficiency of the paper are replaced by deterministic
rules (no API access on compute nodes); the controller structure, budgets and
hyperparameters (L=5, M=20) follow the paper.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.hotpotqa import Corpus, load_corpus, load_questions, write_predictions  # noqa: E402
from data.retrieval import STOPWORDS, fold, tokenize  # noqa: E402

PAREN = re.compile(r"\s*\([^)]*\)\s*$")
SEG = re.compile(r"[^,;:()\"\[\]!?“”]+")
WORD = re.compile(r"[^\W_][\w'’.&\-]*", re.UNICODE)
YEAR = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")
NUM = re.compile(r"\b\d[\d,\.]*\b")
MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december")
WH = frozenset("what which who whom whose where when why how is are was were did does do has have had can could "
               "will would in on at of the a an".split())
EARLY = re.compile(r"\b(older|oldest|born first|earlier|earliest|first|before|preceded|predates?|pre-dates?)\b")
LATE = re.compile(r"\b(younger|youngest|later|latest|most recent|newer|newest|last|after|more recent(ly)?)\b")
COMPARE = re.compile(r"\b(both|same|older|younger|first|earlier|later|larger|bigger|more|less|longer|higher|taller)\b")


# ----------------------------------------------------------------------------- extraction helpers
def alias_key(s: str) -> str:
    s = fold(s).replace("’", "'")
    s = re.sub(r"'s\b", "", s)
    s = re.sub(r"[^A-Za-z0-9]+", " ", s).strip().lower()
    return re.sub(r"\s+", " ", s)


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def answer_type(q: str) -> str:
    ql = q.lower().strip()
    first = ql.split()[0] if ql.split() else ""
    if first in {"is", "are", "was", "were", "did", "does", "do", "has", "have", "can", "could", "will", "would"}:
        return "YESNO"
    if re.search(r"\b(when|what year|which year|what date|in what year|what decade|what century)\b", ql):
        return "DATE"
    if re.search(r"\b(how many|how much|how long|how old|how tall|how far|how large|what is the population|"
                 r"what percentage)\b", ql):
        return "NUMBER"
    if re.search(r"\b(where|what city|which city|what country|which country|what state|which state|what town|"
                 r"which town|what county|which county|what region|located)\b", ql):
        return "LOCATION"
    if re.search(r"\b(who|whom|whose)\b", ql) or re.search(
            r"\b(which|what) (person|actor|actress|director|singer|man|woman|author|writer|player|musician|artist|"
            r"producer|band)\b", ql):
        return "PERSON"
    return "OTHER"


def type_signal(atype: str, text: str) -> float:
    """Qualifier signal: does a page carry the kind of value the question asks for."""
    tl = text.lower()
    if atype == "DATE":
        return 0.5 * bool(YEAR.search(text)) + 0.5 * any(m in tl for m in MONTHS)
    if atype == "NUMBER":
        return 1.0 if NUM.search(text) else 0.0
    if atype in ("PERSON", "LOCATION"):
        caps = {alias_key(m) for m in re.findall(r"(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)", text)}
        return min(1.0, len(caps) / 4.0)
    return 0.0


class AliasLinker:
    """Entity linking with an alias (redirect) map built from page titles: the full title, the title without
    its parenthetical qualifier, and the place name before a comma. Greedy longest match over capitalised
    spans, plus multi-word lowercase / plural spans."""

    def __init__(self, titles: list[str], doc_freq: dict[str, int], max_single_df: int = 150):
        alias: dict[str, list[int]] = defaultdict(list)
        for i, t in enumerate(titles):
            core = PAREN.sub("", t)
            keys = [alias_key(t), alias_key(core)]
            if "," in core:
                keys.append(alias_key(core.split(",")[0]))
            for key in dict.fromkeys(keys):
                if len(key) < 3 or key.replace(" ", "").isdigit():
                    continue
                if " " not in key and (key in STOPWORDS or key in WH or doc_freq.get(key, 0) > max_single_df):
                    continue
                alias[key].append(i)
        self.alias = dict(alias)

    def mentions(self, text: str, max_len: int = 7) -> list[tuple[str, list[int]]]:
        out = []
        for seg in SEG.findall(text):
            words = WORD.findall(seg)
            i = 0
            while i < len(words):
                cap = words[i][0].isupper() or words[i][0].isdigit()
                hit = None
                for n in range(min(max_len, len(words) - i), 0, -1):
                    if not cap and n < 2:
                        continue
                    key = alias_key(" ".join(words[i:i + n]))
                    if key in self.alias:
                        hit = (n, key)
                        break
                    if n >= 2 and key.endswith("s") and key[:-1] in self.alias:
                        hit = (n, key[:-1])
                        break
                if hit:
                    out.append((hit[1], self.alias[hit[1]]))
                    i += hit[0]
                else:
                    i += 1
        return out


class Env:
    """Read-only view of the shared corpus + index with per-page extraction caches."""

    def __init__(self, corpus: Corpus):
        self.corpus = corpus
        self.titles = corpus.titles
        self.texts = corpus.texts
        self.index = corpus.index
        self.linker = AliasLinker(self.titles, corpus.index.doc_freq)
        self._tok: dict[int, set] = {}
        self._ment: dict[int, list] = {}
        self._core: dict[int, str] = {}

    def toks(self, i: int) -> set:
        if i not in self._tok:
            self._tok[i] = set(tokenize(self.texts[i])) | set(tokenize(self.titles[i]))
        return self._tok[i]

    def body(self, i: int) -> str:
        t, txt = self.titles[i], self.texts[i]
        return txt[len(t) + 2:] if txt.startswith(t + ": ") else txt

    def core(self, i: int) -> str:
        if i not in self._core:
            self._core[i] = alias_key(PAREN.sub("", self.titles[i]))
        return self._core[i]

    def page_mentions(self, i: int) -> list:
        """Verbatim extraction for one page: (alias, linked page ids, sentence index, sentence terms)."""
        if i not in self._ment:
            per = []
            for si, s in enumerate(sentences(self.body(i))):
                stoks = set(tokenize(s))
                for key, ids in self.linker.mentions(s):
                    ids = [j for j in ids if j != i]
                    if ids:
                        per.append((key, ids, si, stoks))
            self._ment[i] = per
        return self._ment[i]

    def mentions_head(self, i: int, heads: list[int]) -> bool:
        txt = " " + alias_key(self.body(i)) + " "
        return any(" " + self.core(h) + " " in txt for h in heads if h != i and len(self.core(h)) >= 3)


class Ledger:
    """U_t: cached entities, relations and terms of every page that entered E (with provenance)."""

    def __init__(self):
        self.seen: list[int] = []
        self.entities: dict[str, set] = {}
        self.relations: list[tuple] = []
        self.terms: set = set()

    def add(self, env: Env, i: int) -> None:
        if i in self.seen:
            return
        self.seen.append(i)
        self.terms |= env.toks(i)
        for key, ids, si, stoks in env.page_mentions(i):
            self.entities.setdefault(key, set()).update(ids)
            self.relations.append((i, key, si, stoks))

    def links_to(self, i: int) -> bool:
        return any(i in ids for ids in self.entities.values())


# ----------------------------------------------------------------------------- question needs N(q)
def analyze(env: Env, q: str) -> dict:
    anchors: list[tuple[str, list[int]]] = []
    for key, ids in env.linker.mentions(q):
        if key not in [a[0] for a in anchors]:
            anchors.append((key, list(ids)))
    anchor_tokens = set()
    for key, _ in anchors:
        anchor_tokens |= set(tokenize(key))
    terms = [t for t in dict.fromkeys(tokenize(q)) if t not in anchor_tokens and t not in WH]
    atype = answer_type(q)
    ql = q.lower()
    comparison = len(anchors) >= 2 and (atype == "YESNO" or " or " in ql or COMPARE.search(ql) is not None)
    order = None
    if comparison:
        order = "early" if EARLY.search(ql) else ("late" if LATE.search(ql) else None)
    a_pages = set()
    for _, ids in anchors:
        a_pages.update(ids)
    return {"q": q, "anchors": anchors, "anchor_keys": {a[0] for a in anchors}, "anchor_pages": a_pages,
            "terms": terms, "atype": atype, "comparison": comparison, "order": order}


def hop1_pages(qa: dict, ledger: Ledger, first: int | None) -> list[int]:
    out = [i for i in ledger.seen if i in qa["anchor_pages"]]
    if not out and first is not None:
        out.append(first)
    return out


def bridge_candidates(env: Env, qa: dict, ledger: Ledger, first: int | None) -> dict:
    """Missing-entity candidates: entities referenced by relations of the hop-1 evidence."""
    qterms = set(qa["terms"])
    heads = set(hop1_pages(qa, ledger, first))
    out: dict[str, tuple[float, list[int]]] = {}
    for head, key, si, stoks in ledger.relations:
        if head not in heads:
            continue
        named = key in qa["anchor_keys"]
        ids = [j for j in ledger.entities[key]
               if j != head and (named or (j not in heads and j not in qa["anchor_pages"]))]
        if not ids:
            continue
        w = 0.5 + 0.25 * len(qterms & stoks) / max(1, len(qterms))
        if key not in out or w > out[key][0]:
            out[key] = (w, sorted(ids))
    return out


# ----------------------------------------------------------------------------- assess
def gap_spec(env: Env, qa: dict, ledger: Ledger, E: list[int], k: int, first: int | None, consume: bool) -> dict:
    """G_t = N(q) \\ U_t. consume=True (k=1): needs met by the ledger; otherwise needed pages must be in E."""
    held = set(ledger.seen) if consume else set(E)
    G = {"anchor": [], "bridge": {}, "relation": [], "qualifier": False, "reverse": False,
         "heads": hop1_pages(qa, ledger, first)}
    for key, ids in qa["anchors"]:
        if not any(j in held for j in ids):
            G["anchor"].append((key, ids))
    if not qa["comparison"]:
        cands = bridge_candidates(env, qa, ledger, first)
        head_terms = set().union(set(), *[env.toks(h) for h in G["heads"]])
        resid = set(t for t in qa["terms"] if t not in head_terms)

        def closes(j: int) -> bool:
            return not resid or len(resid & env.toks(j)) / len(resid) >= 0.5

        satisfied = any(any(j in E and closes(j) for j in ids) for w, ids in cands.values())
        strong = any(w > 0.5 for w, ids in cands.values())
        if not satisfied and not strong:
            satisfied = any(j not in G["heads"] and env.mentions_head(j, G["heads"]) for j in E)
            G["reverse"] = not satisfied
        if not satisfied and cands:
            G["bridge"] = cands
    # Missing relation. The answer-side needs (question terms the hop-1 evidence does not cover) must be
    # held by the evidence itself; with k=1 the hop-1 side is consumed into the ledger.
    covered = set().union(set(), *[env.toks(j) for j in E])
    if consume:
        head_terms = set().union(set(), *[env.toks(h) for h in G["heads"]])
        needs = [t for t in qa["terms"] if t not in head_terms] or qa["terms"]
    else:
        needs = qa["terms"]
    G["relation"] = [t for t in needs if t not in covered]
    if qa["atype"] in ("DATE", "NUMBER"):
        G["qualifier"] = max((type_signal(qa["atype"], env.texts[j]) for j in E), default=0) < 0.5
    return G


def sufficient(qa: dict, G: dict) -> bool:
    if G["anchor"] or G["bridge"] or G["reverse"]:
        return False
    coverage = 1 - len(G["relation"]) / max(1, len(qa["terms"]))
    return coverage >= 0.5 and not G["qualifier"]


def micro_queries(env: Env, qa: dict, G: dict, blocked: set) -> list[str]:
    rel = " ".join(G["relation"][:5])
    qs = [f"{key} {rel}".strip() for key, _ in G["anchor"]]
    for key, _ in sorted(G["bridge"].items(), key=lambda kv: (-kv[1][0], kv[0]))[:6]:
        qs.append(f"{key} {rel}".strip())
    if G["reverse"]:
        qs.extend(f"{env.core(h)} {rel}".strip() for h in G["heads"][:2])
    return [mq for mq in dict.fromkeys(qs) if mq not in blocked]


def gap_closure(env: Env, G: dict, i: int) -> float:
    gc = 0.0
    if G["reverse"] and i not in G["heads"] and env.mentions_head(i, G["heads"]):
        gc = 0.5
    for _, ids in G["anchor"]:
        if i in ids:
            gc = max(gc, 1.0)
    for _, (w, ids) in G["bridge"].items():
        if i in ids:
            gc = max(gc, w)
    return gc


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


def utility(env: Env, qa: dict, ledger: Ledger, G: dict, others: list[int], i: int, lam: tuple) -> float:
    """Entity-first utility S(c) = l1*GapCov + l2*Corr + l3*Nov - l4*Red (paper Eq. 1)."""
    toks = env.toks(i)
    gap_cov = gap_closure(env, G, i)
    if G["relation"]:
        gap_cov += 2.0 * len(set(G["relation"]) & toks) / len(G["relation"])
    if qa["atype"] != "YESNO" and (G["qualifier"] or qa["atype"] in ("PERSON", "LOCATION")):
        gap_cov += type_signal(qa["atype"], env.texts[i])
    ments = {key for key, *_ in env.page_mentions(i)}
    corr = 0.0
    if qa["anchors"]:
        corr += 0.25 * sum(1 for key, ids in qa["anchors"] if key in ments or i in ids) / len(qa["anchors"])
    if ledger.links_to(i):
        corr += 0.25
    if env.mentions_head(i, G["heads"]):
        corr += 0.25
    nov = len(ments - set(ledger.entities)) / max(1, len(ments)) if ments else 0.0
    red = max((_jaccard(toks, env.toks(j)) for j in others), default=0.0)
    return lam[0] * gap_cov + lam[1] * corr + lam[2] * nov - lam[3] * red


# ----------------------------------------------------------------------------- loop
DEFAULTS = {"loops": 5, "pool": 20, "epsilon": 0.25, "lam": (1.0, 1.0, 0.2, 0.5), "consume": True}


def run_seal(env: Env, q: str, k: int, loops: int = 5, pool: int = 20, epsilon: float = 0.25,
             lam: tuple = (1.0, 1.0, 0.2, 0.5), consume: bool = True) -> tuple[list[int], list]:
    consume = consume and k == 1
    qa = analyze(env, q)
    E = [i for i, _ in env.index.search(q, k)]
    first = E[0] if E else None
    ledger = Ledger()
    for i in E:
        ledger.add(env, i)
    inserted = {i: 0 for i in E}
    evicted: set = set()
    blocked_q: set = set()
    blocked_p: set = set()
    trace: list = []
    for t in range(1, loops + 1):
        G = gap_spec(env, qa, ledger, E, k, first, consume)
        if sufficient(qa, G):
            trace.append(["sufficient", t])
            break
        mqs = micro_queries(env, qa, G, blocked_q)
        if not mqs:
            trace.append(["no_query", t])
            break
        gap_pages = set()
        for _, ids in G["anchor"]:
            gap_pages.update(ids)
        for _, (w, ids) in G["bridge"].items():
            gap_pages.update(ids)
        exclude = set(E) | blocked_p | (evicted - gap_pages)
        cands: dict[int, float] = {}
        for mq in mqs:
            for i, s in env.index.search(mq, pool, exclude=exclude):
                cands[i] = max(cands.get(i, 0.0), s)
        if not cands:
            blocked_q.update(mqs)
            continue
        if consume and G["anchor"]:
            # one slot: the hop-1 page of a named entity is read into the ledger, not into the slot
            got = False
            for key, ids in G["anchor"]:
                hits = [i for i in ids if i in cands]
                if hits:
                    pick = max(hits, key=lambda i: (cands[i], -i))
                    ledger.add(env, pick)
                    got = True
                    trace.append(["consume", t, env.titles[pick]])
            if not got:
                blocked_q.update(mqs)
            continue
        movable = [i for i in E if not (t > 1 and inserted.get(i) == t - 1)]  # dwell-time guard
        if not movable:
            trace.append(["dwell", t])
            continue
        victims = []
        for v in movable:
            others = [j for j in E if j != v]
            Gv = gap_spec(env, qa, ledger, others, k, first, consume)
            victims.append((utility(env, qa, ledger, Gv, others, v, lam), v))
        s_v, v = min(victims, key=lambda x: (x[0], x[1]))
        rest = [j for j in E if j != v]
        scored = []
        for i in cands:
            anchored = gap_closure(env, G, i) > 0 or (k > 1 and (i in qa["anchor_pages"] or ledger.links_to(i)))
            if anchored:  # entity-first: only candidates tied to a gap entity or the ledger compete
                scored.append((utility(env, qa, ledger, G, rest, i, lam), i))
        if not scored:
            blocked_q.update(mqs)
            trace.append(["no_anchored_candidate", t])
            continue
        s_best, best = max(scored, key=lambda x: (x[0], -x[1]))
        if s_best > s_v + epsilon:
            E = [best if j == v else j for j in E]
            inserted[best] = t
            evicted.add(v)
            ledger.add(env, best)
            trace.append(["swap", t, env.titles[v], env.titles[best], round(s_v, 3), round(s_best, 3)])
        else:
            blocked_q.update(mqs)
            blocked_p.add(best)
            trace.append(["keep", t, env.titles[v], env.titles[best], round(s_v, 3), round(s_best, 3)])
    if consume and qa["comparison"]:
        seen_anchor = [j for j in ledger.seen if j in qa["anchor_pages"]]
        pick = None
        if qa["order"]:
            years = {}
            for j in seen_anchor:
                m = YEAR.search(env.body(j))
                if m:
                    years[j] = int(m.group(0))
            if len(years) >= 2:
                pick = (min if qa["order"] == "early" else max)(years, key=lambda j: (years[j], j))
        if pick is None and E and E[0] not in qa["anchor_pages"] and seen_anchor:
            pick = seen_anchor[0]
        if pick is not None and pick not in E:
            trace.append(["ledger_compare", env.titles[E[0]], env.titles[pick]])
            E = [pick]
    return E, trace


# ----------------------------------------------------------------------------- batch driver
_ENV: Env | None = None
_CFG: dict = {}


def _work(args):
    qid, question, k = args
    E, trace = run_seal(_ENV, question, k, **_CFG)
    return {"id": qid, "k": k, "evidence": [_ENV.corpus.page(i) for i in E], "trace": trace}


def run_all(env: Env, questions, k: int, cfg: dict, workers: int) -> list[dict]:
    global _ENV, _CFG
    _ENV, _CFG = env, cfg
    jobs = [(q.qid, q.question, k) for q in questions]
    if workers <= 1:
        return [_work(j) for j in jobs]
    with mp.get_context("fork").Pool(workers) as pool:
        return pool.map(_work, jobs, chunksize=16)


def default_workers() -> int:
    return max(1, min(8, (os.cpu_count() or 1)))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, nargs="+", default=[1, 3])
    p.add_argument("--loops", type=int, default=DEFAULTS["loops"])
    p.add_argument("--pool", type=int, default=DEFAULTS["pool"])
    p.add_argument("--epsilon", type=float, default=DEFAULTS["epsilon"])
    p.add_argument("--no-consume", action="store_true", help="ablation: keep consumed hops in the slot at k=1")
    p.add_argument("--split", default="all", choices=["train", "test", "all"])
    p.add_argument("--name", default="seal_rag", help="method key: writes checkpoints/<name>_hotpotqa_k<k>.jsonl")
    p.add_argument("--out-dir", default=str(ROOT / "checkpoints"))
    p.add_argument("--workers", type=int, default=default_workers())
    a = p.parse_args()
    env = Env(load_corpus())
    questions = load_questions(a.split)
    cfg = {"loops": a.loops, "pool": a.pool, "epsilon": a.epsilon, "consume": not a.no_consume}
    for k in a.k:
        rows = run_all(env, questions, k, cfg, a.workers)
        out = Path(a.out_dir) / f"{a.name}_hotpotqa_k{k}.jsonl"
        write_predictions(out, rows)
        print(f"wrote {len(rows)} rows to {out}", flush=True)


if __name__ == "__main__":
    main()
