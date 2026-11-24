"""Variants used to check that the hardened hidden test rewards better evidence assembly.

Writes <out>/<name>_hotpotqa_k{1,3}.jsonl for every train and test question:
  seal_rag_L0            weaker: the paper's key idea removed (no repair loop, L=0 == BM25 top-k)
  seal_rag_L1, _L3       loop-budget ablation points (paper Table 5 trend)
  seal_rag_noconsume     weaker: k=1 cannot consume the first hop into the ledger (k=3 identical)
  random_top20           clearly weaker: k random pages from the BM25 top-20 (seeded)
  simple_bridge_rule     a short hand-written rule: top page + the linked page covering most question terms
  seal_rag_learned_k3    better: SEAL at k=1; at k=3 a page scorer (logistic regression on label-free
                         features, incl. which pages SEAL kept/examined) fitted on the 1,000 TRAIN labels
                         selects the evidence from the BM25/link pool plus SEAL's pages
No test label is read anywhere here.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data.hotpotqa import load_corpus, load_questions, write_predictions  # noqa: E402
from data.retrieval import tokenize  # noqa: E402
from method import seal_rag as S  # noqa: E402


def rows_for(env, questions, k, select):
    return [{"id": q.qid, "k": k, "evidence": [env.corpus.page(i) for i in select(q.question, k)]} for q in questions]


# ----------------------------------------------------------------------------- simple rule
def simple_rule(env, q, k):
    init = [i for i, _ in env.index.search(q, k)]
    qt = set(tokenize(q))
    best = None
    for key, ids, si, stoks in env.page_mentions(init[0]):
        for j in ids:
            if j in init:
                continue
            sc = len(qt & env.toks(j)) / max(1, len(qt))
            if best is None or sc > best[0] or (sc == best[0] and j < best[1]):
                best = (sc, j)
    if best is None:
        return init
    return [best[1]] if k == 1 else init[:k - 1] + [best[1]]


# ----------------------------------------------------------------------------- learned scorer
FEATS = ["bm25", "rank_inv", "top1", "anchor", "linked_top1", "linked_top2", "link_rel", "qcov", "res", "back",
         "type", "mentions_anchor", "title_q", "bias"]


def pool_feats(env, q, extra=()):
    qa = S.analyze(env, q)
    ranked = env.index.search(q, 20)
    top = [i for i, _ in ranked]
    smax = ranked[0][1] if ranked else 1.0
    bm = {i: s / smax for i, s in ranked}
    rank = {i: r for r, i in enumerate(top)}
    linked = {}
    for hi, h in enumerate(top[:2] + [j for j in sorted(qa["anchor_pages"]) if j in rank][:2]):
        for key, ids, si, stoks in env.page_mentions(h):
            rel = len(set(qa["terms"]) & stoks) / max(1, len(qa["terms"]))
            for j in ids:
                if j == h:
                    continue
                f = linked.setdefault(j, [0, 0, 0.0])
                f[0 if hi == 0 else 1] = 1
                f[2] = max(f[2], rel)
    cands = list(dict.fromkeys(top + sorted(linked) + sorted(extra)))
    qterms = set(qa["terms"])
    t1 = env.toks(top[0]) if top else set()
    resid = qterms - t1
    qtoks = set(tokenize(q))
    out = []
    for i in cands:
        ct = env.toks(i)
        lk = linked.get(i, [0, 0, 0.0])
        ments = {key for key, *_ in env.page_mentions(i)}
        ttoks = set(tokenize(env.titles[i]))
        f = {
            "bm25": bm.get(i, 0.0), "rank_inv": 1.0 / (1 + rank[i]) if i in rank else 0.0,
            "top1": 1.0 if top and i == top[0] else 0.0, "anchor": 1.0 if i in qa["anchor_pages"] else 0.0,
            "linked_top1": float(lk[0]), "linked_top2": float(lk[1]), "link_rel": lk[2],
            "qcov": len(qterms & ct) / max(1, len(qterms)),
            "res": len(resid & ct) / max(1, len(resid)) if resid else 0.0,
            "back": 1.0 if env.mentions_head(i, top[:1]) else 0.0,
            "type": S.type_signal(qa["atype"], env.texts[i]) if qa["atype"] != "YESNO" else 0.0,
            "mentions_anchor": 1.0 if any(a in ments for a in qa["anchor_keys"]) else 0.0,
            "title_q": len(ttoks & qtoks) / max(1, len(ttoks)), "bias": 1.0,
        }
        out.append((i, [f[n] for n in FEATS]))
    return out


def fit_logreg(X, y, epochs=60, lr=0.1, l2=1e-4, seed=0):
    w = [0.0] * len(X[0])
    idx = list(range(len(X)))
    rng = random.Random(seed)
    pos = max(1e-6, sum(y) / len(y))
    for _ in range(epochs):
        rng.shuffle(idx)
        for n in idx:
            x = X[n]
            z = max(-30.0, min(30.0, sum(a * b for a, b in zip(w, x))))
            g = 1 / (1 + math.exp(-z)) - y[n]
            wt = (0.5 / pos) if y[n] else (0.5 / (1 - pos))
            for j in range(len(w)):
                w[j] -= lr * (wt * g * x[j] + l2 * w[j])
        lr *= 0.95
    return w


def _answer_tokens(text):
    import re
    text = re.sub(r"[^a-z0-9]+", " ", S.fold(str(text)).lower())
    return [t for t in text.split() if t not in ("a", "an", "the")]


def _contains(needle, hay):
    n = len(needle)
    return n > 0 and any(hay[i:i + n] == needle for i in range(len(hay) - n + 1))


def seal_pages(env, row):
    """Pages SEAL ended with, and pages it examined as candidates or victims (from its trace)."""
    tid = env.title_index
    final = {tid[e["title"]] for e in row["evidence"]}
    touched = set()
    for t in row.get("trace", []):
        for x in t[2:4]:
            if isinstance(x, str) and x in tid:
                touched.add(tid[x])
    return final, touched


def hybrid_feats(env, q, seal_row):
    final, touched = seal_pages(env, seal_row)
    return [(i, x + [1.0 if i in final else 0.0, 1.0 if i in touched else 0.0])
            for i, x in pool_feats(env, q, extra=final | touched)]


def train_learned(env, train_questions, seal_rows):
    X, ya, yg = [], [], []
    for q in train_questions:
        gold = set(q.supporting_titles)
        a = _answer_tokens(q.answer)
        yn = q.answer.strip().lower() in ("yes", "no")
        for i, x in hybrid_feats(env, q.question, seal_rows[q.qid]):
            g = env.titles[i] in gold
            X.append(x)
            yg.append(1 if g else 0)
            ya.append(1 if g and (yn or _contains(a, _answer_tokens(env.texts[i]))) else 0)
    return fit_logreg(X, ya, epochs=25), fit_logreg(X, yg, epochs=25)


def learned_k3(env, q, seal_row, w_ans, w_gold):
    feats = hybrid_feats(env, q, seal_row)
    score = lambda w, x: sum(a * b for a, b in zip(w, x))  # noqa: E731
    sel = [max(feats, key=lambda t: (score(w_ans, t[1]), -t[0]))[0]]
    for i, _ in sorted(feats, key=lambda t: (-score(w_gold, t[1]), t[0])):
        if i not in sel:
            sel.append(i)
        if len(sel) == 3:
            break
    return sel


# ----------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference-dir", default=str(ROOT / "checkpoints"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    corpus = load_corpus()
    env = S.Env(corpus)
    questions = load_questions("all")
    workers = S.default_workers()

    def write(name, k, rows):
        write_predictions(out / f"{name}_hotpotqa_k{k}.jsonl", rows)
        print(f"{name} k={k}: {len(rows)} rows", flush=True)

    for k in (1, 3):
        write("seal_rag_L0", k, S.run_all(env, questions, k, dict(S.DEFAULTS, loops=0), workers))
        write("seal_rag_L1", k, S.run_all(env, questions, k, dict(S.DEFAULTS, loops=1), workers))
        write("seal_rag_L3", k, S.run_all(env, questions, k, dict(S.DEFAULTS, loops=3), workers))
        write("seal_rag_noconsume", k, S.run_all(env, questions, k, dict(S.DEFAULTS, consume=False), workers))
        rng = random.Random(1234 + k)
        write("random_top20", k, rows_for(env, questions, k,
                                          lambda q, kk: rng.sample([i for i, _ in env.index.search(q, 20)], kk)))
        write("simple_bridge_rule", k, rows_for(env, questions, k, lambda q, kk: simple_rule(env, q, kk)))
    # better: SEAL at k=1 (reference rows); at k=3 a scorer fitted on TRAIN labels only picks from the
    # BM25/link pool plus every page SEAL kept or examined, with SEAL's choices as features
    env.title_index = {t: i for i, t in enumerate(corpus.titles)}
    ref = {}
    for k in (1, 3):
        ref[k] = {}
        for line in open(Path(a.reference_dir) / f"seal_rag_hotpotqa_k{k}.jsonl", encoding="utf-8"):
            r = json.loads(line)
            ref[k][r["id"]] = r
    write("seal_rag_learned_k3", 1, [{"id": r["id"], "k": 1, "evidence": r["evidence"]} for r in ref[1].values()])
    w_ans, w_gold = train_learned(env, load_questions("train"), ref[3])
    (out / "learned_weights.json").write_text(json.dumps({"features": FEATS + ["seal_final", "seal_touched"],
                                                          "w_answer": w_ans, "w_gold": w_gold}))
    write("seal_rag_learned_k3", 3, [{"id": q.qid, "k": 3, "evidence": [env.corpus.page(i) for i in
                                      learned_k3(env, q.question, ref[3][q.qid], w_ans, w_gold)]}
                                     for q in questions])


if __name__ == "__main__":
    main()
