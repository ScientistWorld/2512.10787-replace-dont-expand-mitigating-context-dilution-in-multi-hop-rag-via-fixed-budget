"""Better variant (stronger scorer from more data): SEAL-style evidence assembly
with the passage utility learned from labelled HotpotQA validation questions
that are NOT in the gym's 1,000-example evaluation slice (about 6,400 held-out
questions; neither the train nor the test half is used for fitting).

Per-passage features are label-free (TF-IDF similarity, rank, title/question
overlap, whether the page name is mentioned in the question, whether it is
linked from the top-ranked page, in-degree among the candidates, residual
question similarity, answer-type clue). Two logistic models are fitted:
  P(page is a supporting page) and P(page is a supporting page that contains the answer).
k=1 keeps the page with the highest answer-bearing probability; k=3 keeps that
page plus the most likely supporting pages. Inference never reads labels of the
evaluated question.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, "/home/user")
from data.hotpotqa import answer_in_text, load_multihop_examples, normalize_title  # noqa: E402
from data.retrieval import TfidfRetriever, extract_entities, lexical_jaccard, tokenize  # noqa: E402
from redteam.common.preds import DATA, item, row, write_rows  # noqa: E402

WS = Path("/home/user")
RT_DIR = Path(__file__).resolve().parent
MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december")


def core(title):
    return re.sub(r"\s*\([^)]*\)\s*$", "", title).strip()


def mentioned(name, text):
    if len(name) < 3:
        return False
    return re.search(r"(?<![A-Za-z0-9])" + re.escape(name.lower()) + r"(?![A-Za-z0-9])", text.lower()) is not None


def body(p):
    prefix = p.title + ": "
    return p.text[len(prefix):] if p.text.startswith(prefix) else p.text


def answer_clue(q, text):
    ql, tl = q.lower(), text.lower()
    s = 0.0
    if ql.startswith("when") or "what year" in ql or "which year" in ql or "what date" in ql:
        s += 0.5 * any(m in tl for m in MONTHS) + 0.5 * bool(re.search(r"\b1[5-9]\d\d\b|\b20\d\d\b", text))
    if "how many" in ql or "how much" in ql or "population" in ql:
        s += 1.0 * bool(re.search(r"\d", text))
    if ql.startswith("who") or "whose" in ql:
        s += 0.5 * (len(extract_entities(text) - extract_entities(q)) >= 2)
    if ql.startswith("where") or "what city" in ql or "what country" in ql or "which city" in ql:
        s += 0.5 * (len(extract_entities(text) - extract_entities(q)) >= 1)
    return min(s, 1.0)


def features(ex):
    q = ex.question
    retr = TfidfRetriever(ex.passages)
    ranked = retr.search(q, len(ex.passages))
    rank_of = {p.title: i for i, (p, _) in enumerate(ranked)}
    qs = {p.title: s for p, s in ranked}
    top = ranked[0][0] if ranked else None
    top_tokens = set(tokenize(top.text)) if top else set()
    residual = " ".join(t for t in tokenize(q) if t not in top_tokens)
    anchors = [p.title for p in ex.passages if mentioned(core(p.title), q)]
    comparison = 1.0 if len(set(anchors)) >= 2 else 0.0
    maxq = ranked[0][1] if ranked else 0.0
    out = []
    for p in ex.passages:
        r = rank_of[p.title]
        in_q = 1.0 if p.title in anchors else 0.0
        linked_top = 1.0 if (top is not None and p.title != top.title and mentioned(core(p.title), body(top))) else 0.0
        indeg = sum(1 for o in ex.passages if o.title != p.title and mentioned(core(p.title), body(o))) / 9.0
        res_sim = retr.score(residual, p) if residual else 0.0
        clue = answer_clue(q, p.text)
        f = [
            1.0,
            qs[p.title],
            qs[p.title] - maxq,
            1.0 if r == 0 else 0.0,
            1.0 if r == 1 else 0.0,
            1.0 if r == 2 else 0.0,
            lexical_jaccard(q, p.title),
            in_q,
            linked_top,
            linked_top * (1.0 - in_q),
            indeg,
            res_sim,
            clue,
            comparison,
            comparison * in_q,
            (1.0 - comparison) * linked_top,
            math.log(1 + len(p.text)) / 8.0,
            1.0 if mentioned(core(p.title), body(top)) and in_q else 0.0,
        ]
        out.append(f)
    return out


def fit_logreg(X, y, l2=1e-3, iters=400, lr=0.5):
    try:
        import numpy as np
    except ImportError:  # local smoke test only
        np = None
    if np is not None:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        mu = X[:, 1:].mean(0)
        sd = X[:, 1:].std(0) + 1e-6
        Xs = X.copy()
        Xs[:, 1:] = (X[:, 1:] - mu) / sd
        w = np.zeros(X.shape[1])
        for _ in range(iters):
            p = 1 / (1 + np.exp(-Xs @ w))
            g = Xs.T @ (p - y) / len(y) + l2 * w
            w -= lr * g
        return {"w": w.tolist(), "mu": [0.0] + mu.tolist(), "sd": [1.0] + sd.tolist()}
    d = len(X[0])
    w = [0.0] * d
    for _ in range(min(iters, 30)):
        g = [0.0] * d
        for xi, yi in zip(X, y):
            z = sum(a * b for a, b in zip(w, xi))
            p = 1 / (1 + math.exp(-max(-30, min(30, z))))
            for j in range(d):
                g[j] += (p - yi) * xi[j]
        w = [wj - lr * (gj / len(y) + l2 * wj) for wj, gj in zip(w, g)]
    return {"w": w, "mu": [0.0] * d, "sd": [1.0] * d}


def predict(model, f):
    z = sum(w * ((x - m) / s if j else x) for j, (w, x, m, s) in enumerate(zip(model["w"], f, model["mu"], model["sd"])))
    return 1 / (1 + math.exp(-max(-30, min(30, z))))


def select(ex, k, m_gold, m_ans):
    feats = features(ex)
    pg = [predict(m_gold, f) for f in feats]
    pa = [predict(m_ans, f) for f in feats]
    order_a = sorted(range(len(ex.passages)), key=lambda i: -pa[i])
    order_g = sorted(range(len(ex.passages)), key=lambda i: -pg[i])
    chosen = [order_a[0]] if ex.passages else []
    for i in order_g:
        if len(chosen) >= min(k, len(ex.passages)):
            break
        if i not in chosen:
            chosen.append(i)
    return [ex.passages[i] for i in chosen], [pa[i] for i in chosen]


def main():
    slice_ids = {ex.qid for ex in load_multihop_examples("hotpotqa", DATA, limit=1000)}
    every = load_multihop_examples("hotpotqa", DATA, limit=None)
    held_out = [ex for ex in every if ex.qid not in slice_ids]
    X, yg, ya = [], [], []
    for ex in held_out:
        for p, f in zip(ex.passages, features(ex)):
            gold = normalize_title(p.title) in ex.gold_titles
            X.append(f)
            yg.append(1.0 if gold else 0.0)
            ya.append(1.0 if gold and answer_in_text(ex.answer, p.text) else 0.0)
    m_gold = fit_logreg(X, yg)
    m_ans = fit_logreg(X, ya)
    with open(RT_DIR / "model.json", "w") as f:
        json.dump({"n_heldout_questions": len(held_out), "n_rows": len(X), "gold": m_gold, "answer": m_ans}, f, indent=1)
    print(f"fitted on {len(held_out)} held-out questions ({len(X)} passages); slice size {len(slice_ids)}", flush=True)

    examples = load_multihop_examples("hotpotqa", DATA, limit=1000)
    for k in (1, 3):
        rows = []
        for ex in examples:
            ps, scores = select(ex, k, m_gold, m_ans)
            rows.append(row(ex, k, [item(p, s) for p, s in zip(ps, scores)]))
        write_rows(WS / "checkpoints" / f"seal_hotpotqa_k{k}.jsonl", rows)


if __name__ == "__main__":
    main()
