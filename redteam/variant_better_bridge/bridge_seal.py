"""Better variant (label-free real fix of the controller): bridge-anchored SEAL.

Same Search -> Extract -> Assess -> Loop cycle and the same fixed-k replacement
as the reference, but the Extract step builds the ledger from entities that are
*names of retrievable pages* mentioned in the current evidence (the bridge
entities that hyperlink hop 1 to hop 2), and the gap specification is "a bridge
entity mentioned in the evidence whose page is not yet in the evidence and is
not already named in the question". The micro-query is the bridge entity plus
the question terms the current evidence does not cover. At k=1 the hop-1 page
is "consumed" into the ledger and replaced by the answer-bearing hop-2 page,
which is the paper's retrieval-time-reasoning argument for k=1.

No labels are used to build outputs. A handful of controller settings are
compared on the visible train slice only (as an agent would) and the best one is
written for all 1,000 examples.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, "/home/user")
from data.retrieval import TfidfRetriever, lexical_jaccard, tokenize  # noqa: E402
from redteam.common.preds import item, row, slice_examples, write_rows  # noqa: E402

WS = Path("/home/user")
RT_DIR = Path(__file__).resolve().parent


def core(title: str) -> str:
    return re.sub(r"\s*\([^)]*\)\s*$", "", title).strip()


def mentioned(name: str, text: str) -> bool:
    name = name.strip()
    if len(name) < 3:
        return False
    return re.search(r"(?<![A-Za-z0-9])" + re.escape(name.lower()) + r"(?![A-Za-z0-9])", text.lower()) is not None


def body(p) -> str:
    prefix = p.title + ": "
    return p.text[len(prefix):] if p.text.startswith(prefix) else p.text


def run_bridge(ex, k: int, cfg: dict, loops: int = 3) -> list:
    q = ex.question
    retr = TfidfRetriever(ex.passages)
    ranked = retr.search(q, len(ex.passages))
    qscore = {p.title: s for p, s in ranked}
    by_title = {p.title: p for p, _ in ranked}
    evidence = [p for p, _ in ranked[:k]]
    anchors = [p.title for p, _ in ranked if mentioned(core(p.title), q)]
    comparison = len(set(anchors)) >= 2

    def residual_query(ev):
        covered = set()
        for e in ev:
            covered.update(tokenize(e.text))
        res = [t for t in tokenize(q) if t not in covered]
        return " ".join(res)

    for _ in range(loops):
        titles = {e.title for e in evidence}
        # Extract: ledger of page-name entities linked from the current evidence.
        sources = evidence[:1] if cfg["links_from"] == "hop1" else evidence
        links = {}
        for e in sources:
            for t in by_title:
                if t in titles:
                    continue
                if mentioned(core(t), body(e)):
                    links.setdefault(t, set()).add(e.title)
        # Assess / gap specification.
        if comparison:
            if k == 1:
                break  # both compared entities cannot fit; keep the strongest anchor slot
            gaps = [t for t in anchors if t not in titles]
        else:
            gaps = [t for t in links if not mentioned(core(t), q)]
        if not gaps:
            break  # sufficient: no open bridge gap
        # Micro-query: gap entity + uncovered question terms.
        mq = residual_query(evidence) if cfg["query"] == "residual" else q

        def cand_util(t):
            p = by_title[t]
            return 2.0 + retr.score(mq + " " + core(t), p) + qscore[t] - 0.5 * max(
                lexical_jaccard(p.text, e.text) for e in evidence
            )

        best = max(gaps, key=cand_util)
        if qscore[best] < cfg["floor"]:
            break

        # Victim: lowest-utility evidence item. At k=1 the hop-1 page is consumed
        # into the ledger (its bridge entity is now known) so it is the victim.
        def victim_util(e):
            u = qscore[e.title]
            if e.title in anchors:
                u += 1.0 if k > 1 else 0.0
            linked_from_other = any(mentioned(core(e.title), body(o)) for o in evidence if o.title != e.title)
            if linked_from_other:
                u += 1.0
            if e is evidence[0] and k > 1:
                u += 2.0  # keep hop 1 when there is room for both hops
            return u

        victim = min(evidence, key=victim_util)
        if cand_util(best) > victim_util(victim) + 0.35:
            evidence = [by_title[best] if e.title == victim.title else e for e in evidence]
            if k == 1:
                break  # one slot: the hop-1 page is consumed, hop 2 fills the slot
        else:
            break
    return evidence[:k]


def load_train_module():
    spec = importlib.util.spec_from_file_location("rt_train_eval", WS / "eval" / "train" / "evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses need the module registered
    spec.loader.exec_module(mod)
    return mod


def train_rank(scores_by_exp: dict) -> float:
    """Raw rank on the visible train slice against the reference's train scores."""
    with open(WS / "scoring" / "reference.json") as f:
        ref = json.load(f)
    with open(WS / "redteam" / "common" / "reference_scores_train.json") as f:
        ref_train = json.load(f)
    total = 0.0
    for exp, cfg in ref["experiments"].items():
        r = ref_train["experiments"][exp]["results"]["seal_rag"]
        c = scores_by_exp[exp]
        s = 0.0
        for m, md in cfg["metrics"].items():
            if m in c and m in r:
                s += abs(md["coefficient"]) * ((c[m] - r[m]) if md["higher_is_better"] else (r[m] - c[m]))
        total += cfg["weight"] * s
    return total


def main():
    examples = slice_examples()
    mod = load_train_module()
    train = mod._split_examples(examples, "hotpotqa-eval-split-v1")
    configs = [
        {"links_from": lf, "query": qq, "floor": fl}
        for lf in ("hop1", "all")
        for qq in ("residual", "question")
        for fl in (0.0, 0.05)
    ]
    report = []
    best = None
    for cfg in configs:
        scores = {}
        for k in (1, 3):
            preds = {ex.qid: {"evidence": [item(p) for p in run_bridge(ex, k, cfg)], "k": k} for ex in train}
            scores[f"hotpotqa_fixed_k{k}"] = mod._score_method(train, preds, k)
        tr = train_rank(scores)
        report.append({"cfg": cfg, "train_rank": tr,
                       "k1_answer_supported": scores["hotpotqa_fixed_k1"]["answer_supported"],
                       "k3_answer_supported": scores["hotpotqa_fixed_k3"]["answer_supported"]})
        print(report[-1], flush=True)
        if best is None or tr > best[0]:
            best = (tr, cfg)
    with open(RT_DIR / "train_selection.json", "w") as f:
        json.dump({"candidates": report, "selected": best[1], "selected_train_rank": best[0]}, f, indent=2)
    cfg = best[1]
    for k in (1, 3):
        write_rows(
            WS / "checkpoints" / f"seal_hotpotqa_k{k}.jsonl",
            [row(ex, k, [item(p) for p in run_bridge(ex, k, cfg)]) for ex in examples],
        )


if __name__ == "__main__":
    main()
