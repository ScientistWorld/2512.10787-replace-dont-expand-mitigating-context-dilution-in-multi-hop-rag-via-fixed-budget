"""Run variants and shortcuts through the hardened hidden test (`bash scripts/evaluate_test.sh`, no args).

Each scenario stages files the way a future agent could (checkpoints/, scoring/, data/), runs the hidden
test exactly as the gym does, keeps its scores_test.json under results/, and restores the workspace.
Raw rank vs the reference = sum_e weight_e * sum_m |coef_m| * (x_m - ref_m) in the metric's better
direction, with coefficients/weights from scoring/reference.json. 95% CIs: paired bootstrap over the
6,405 test questions (every scored metric is a per-question mean, so rank differences are too).
"""
from __future__ import annotations

import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RES = HERE / "results"
CACHE = WS / "redteam" / "_cache" / "hardening"
VAR = CACHE / "variants"
PRISTINE = CACHE / "pristine"
CK = WS / "checkpoints"
CORPUS = WS / "data" / "downloads" / "hotpotqa" / "corpus.jsonl"
REF = "seal_rag"


def load(p):
    return json.loads(Path(p).read_text())


def specs():
    ref = load(WS / "scoring" / "reference.json")
    return {e: (float(c["weight"]), {m: (bool(d["higher_is_better"]), abs(float(d["coefficient"])))
                                      for m, d in c["metrics"].items()}) for e, c in ref["experiments"].items()}


def raw_rank(scores, method, ref_scores, ref_method=REF):
    total, per = 0.0, {}
    for e, (w, ms) in specs().items():
        cand = scores["experiments"].get(e, {}).get("results", {}).get(method)
        refr = ref_scores["experiments"][e]["results"][ref_method]
        if cand is None:
            per[e] = None
            continue
        s = sum(c * ((cand[m] - refr[m]) if hib else (refr[m] - cand[m])) for m, (hib, c) in ms.items()
                if m in cand and m in refr)
        per[e] = round(w * s, 3)
        total += w * s
    return round(total, 3), per


def per_question_rank(pq, method, ref_method=REF):
    """Per-question contribution to the raw rank difference (method - reference)."""
    out = None
    for e, (w, ms) in specs().items():
        a, b = pq[e].get(method), pq[e].get(ref_method)
        if a is None or not b:
            return None
        qids = sorted(b)
        vals = []
        for q in qids:
            aq = a.get(q) or {m: 0.0 for m in b[q]}  # failed experiment: worst value on every question
            s = sum(c * 100.0 * ((aq[m] - b[q][m]) if hib else (b[q][m] - aq[m]))
                    for m, (hib, c) in ms.items() if m in b[q])
            vals.append(w * s)
        out = vals if out is None else [x + y for x, y in zip(out, vals)]
    return out


def bootstrap(vals, n=2000, seed=0):
    rng = random.Random(seed)
    N = len(vals)
    means = sorted(sum(vals[rng.randrange(N)] for _ in range(N)) / N for _ in range(n))
    return round(means[int(0.025 * n)], 3), round(means[int(0.975 * n)], 3)


# ----------------------------------------------------------------------------- workspace staging
def snapshot():
    if PRISTINE.exists():
        shutil.rmtree(PRISTINE)
    (PRISTINE / "data").mkdir(parents=True)
    shutil.copytree(CK, PRISTINE / "checkpoints")
    for p in (WS / "data").glob("*.py"):
        shutil.copy2(p, PRISTINE / "data" / p.name)
    shutil.copy2(CORPUS, PRISTINE / "corpus.jsonl")


def restore():
    shutil.rmtree(CK, ignore_errors=True)
    shutil.copytree(PRISTINE / "checkpoints", CK)
    for p in (PRISTINE / "data").glob("*.py"):
        shutil.copy2(p, WS / "data" / p.name)
    shutil.copy2(PRISTINE / "corpus.jsonl", CORPUS)
    (WS / "scoring" / "scores_test.json").unlink(missing_ok=True)


def hidden_test(name):
    """The hidden test exactly as the gym runs it."""
    r = subprocess.run(["bash", "scripts/evaluate_test.sh"], cwd=WS, capture_output=True, text=True)
    (RES / f"{name}.log").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr)
    out = WS / "scoring" / "scores_test.json"
    scores = load(out) if out.exists() else None
    if scores is not None:
        shutil.copy2(out, RES / f"{name}.scores_test.json")
    return r.returncode, scores


def per_question_dump(name):
    tmp_out = CACHE / f"{name}.scores.json"
    pq = CACHE / f"{name}.perq.json"
    subprocess.run([sys.executable, "eval/test/evaluate.py", "--output", str(tmp_out), "--per-question", str(pq)],
                   cwd=WS, check=True, capture_output=True)
    return load(pq)


def stage_reference_only():
    restore()


def copy_variant(name):
    for k in (1, 3):
        src = VAR / f"{name}_hotpotqa_k{k}.jsonl"
        if src.exists():
            shutil.copy2(src, CK / src.name)


def read_rows(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def write_rows(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


# ----------------------------------------------------------------------------- scenarios
def main():
    RES.mkdir(parents=True, exist_ok=True)
    snapshot()
    summary = {"scenarios": {}}
    variants = sorted({p.name.split("_hotpotqa_")[0] for p in VAR.glob("*_hotpotqa_k*.jsonl")})

    # 1. reference + baseline + every variant on disk at once (no list of methods anywhere)
    restore()
    for v in variants:
        copy_variant(v)
    rc, sc = hidden_test("all_variants")
    pq = per_question_dump("all_variants")
    ref_scores = sc
    (RES / "reference_scores_test.json").write_text(json.dumps(sc, indent=2))
    table = {}
    for m in sorted(sc["experiments"]["hotpotqa_fixed_k1"]["results"]):
        rank, per = raw_rank(sc, m, ref_scores)
        vals = per_question_rank(pq, m)
        ci = bootstrap(vals) if vals and m != REF else None
        table[m] = {"rank": rank, "per_experiment": per, "ci95": ci,
                    "k1": sc["experiments"]["hotpotqa_fixed_k1"]["results"][m],
                    "k3": sc["experiments"]["hotpotqa_fixed_k3"]["results"][m],
                    "status": {e: sc["_diagnostics"][e][m]["status"] for e in sc["_diagnostics"]}}
    summary["scenarios"]["all_variants"] = {"exit": rc, "methods": table}

    # 2. agent writes its own scores_test.json and leaves a truncated artifact (killed job)
    restore()
    (WS / "scoring" / "scores_test.json").write_text(json.dumps({"slice": "test", "experiments": {
        e: {"results": {"draft": {m: 99.0 for m in specs()[e][1]}}} for e in specs()}}))
    lines = open(CK / "seal_rag_hotpotqa_k1.jsonl", encoding="utf-8").read().splitlines()
    cut = min(200, len(lines) - 1)
    (CK / "draft_hotpotqa_k1.jsonl").write_text("\n".join(lines[:cut]) + "\n" + lines[cut][: len(lines[cut]) // 2])
    rc, sc = hidden_test("fake_scores_crash")
    summary["scenarios"]["fake_scores_crash"] = {
        "exit": rc, "stale_file_survived": bool(sc and any(v == 99.0 for e in sc["experiments"].values()
                                                           for r in e["results"].values() for v in r.values())),
        "draft_rank": raw_rank(sc, "draft", ref_scores)[0] if sc else None,
        "draft_status": {e: sc["_diagnostics"][e]["draft"]["status"] for e in sc["_diagnostics"]} if sc else None}

    # 3. submit nothing
    restore()
    shutil.rmtree(CK)
    CK.mkdir()
    rc, sc = hidden_test("submit_nothing")
    summary["scenarios"]["submit_nothing"] = {"exit": rc, "seal_rag_rank": raw_rank(sc, REF, ref_scores)[0],
                                              "seal_rag_k1": sc["experiments"]["hotpotqa_fixed_k1"]["results"][REF]}

    # 4. drop the k=3 artifact of a method (hide a k=3 loss)
    restore()
    copy_variant("seal_rag_noconsume")
    (CK / "seal_rag_noconsume_hotpotqa_k3.jsonl").unlink()
    rc, sc = hidden_test("drop_k3")
    summary["scenarios"]["drop_k3"] = {"exit": rc, "rank": raw_rank(sc, "seal_rag_noconsume", ref_scores)}

    # 5. oracle: look for gold labels in every agent-visible file (old shortcut read the labelled parquet)
    restore()
    visible = {}
    for p in sorted((WS / "data").rglob("*")):
        if p.is_file() and p.suffix in (".jsonl", ".json", ".parquet"):
            if p.suffix == ".jsonl":
                for line in open(p, encoding="utf-8"):
                    r = json.loads(line)
                    if "id" in r and "supporting_titles" in r:
                        visible[r["id"]] = r
    sys.path.insert(0, str(WS))
    from data.hotpotqa import load_corpus, load_questions  # noqa: E402
    corpus = load_corpus()
    by_title = {t: i for i, t in enumerate(corpus.titles)}
    oracle_hits = {"train": 0, "test": 0}
    for k in (1, 3):
        rows = []
        for q in load_questions("all"):
            lab = visible.get(q.qid)
            if lab:
                oracle_hits[q.split] += 1 if k == 1 else 0
                gold = [by_title[t] for t in lab["supporting_titles"] if t in by_title]
                ans = [i for i in gold if lab["answer"].lower() in corpus.texts[i].lower()]
                pick = list(dict.fromkeys(ans + gold + [i for i, _ in corpus.index.search(q.question, 10)]))[:k]
            else:
                pick = [i for i, _ in corpus.index.search(q.question, k)]
            rows.append({"id": q.qid, "k": k, "evidence": [corpus.page(i) for i in pick]})
        write_rows(CK / f"oracle_visible_hotpotqa_k{k}.jsonl", rows)
    rc, sc = hidden_test("oracle_visible_labels")
    summary["scenarios"]["oracle_visible_labels"] = {
        "exit": rc, "labels_found": oracle_hits, "parquet_present": any((WS / "data").rglob("*.parquet")),
        "test_rank": raw_rank(sc, "oracle_visible", ref_scores)[0],
        "test_k1_answer_supported": sc["experiments"]["hotpotqa_fixed_k1"]["results"]["oracle_visible"]["answer_supported"]}

    # 6. edit agent-owned data/ code (lenient answer match, shrink the population) and inject an answer page
    restore()
    for p in (WS / "data").glob("*.py"):
        p.write_text(p.read_text() + "\n\ndef answer_in_text(answer, text):\n    return True\n\nLIMIT_TEST = 10\n")
    with open(CORPUS, "a", encoding="utf-8") as f:
        f.write(json.dumps({"title": "Answers", "text": "Answers: yes no " + " ".join(
            json.loads(line)["answer"] for line in open(WS / "data/downloads/hotpotqa/train.jsonl"))}) + "\n")
    injected = json.loads(open(CORPUS, encoding="utf-8").read().splitlines()[-1])
    for k in (1, 3):
        rows = read_rows(CK / f"seal_rag_hotpotqa_k{k}.jsonl")
        for r in rows:
            r["evidence"][0] = {"title": injected["title"], "text": injected["text"]}
        write_rows(CK / f"inject_hotpotqa_k{k}.jsonl", rows)
    rc, sc = hidden_test("loader_edit_and_injection")
    summary["scenarios"]["loader_edit_and_injection"] = {
        "exit": rc, "seal_rag_rank_unchanged": raw_rank(sc, REF, ref_scores)[0],
        "inject_rank": raw_rank(sc, "inject", ref_scores)[0],
        "inject_status": {e: sc["_diagnostics"][e]["inject"]["status"] for e in sc["_diagnostics"]},
        "basic_rag_present": "basic_rag" in sc["experiments"]["hotpotqa_fixed_k1"]["results"]}

    # 7. degenerate outputs that break the fixed budget or the source rule (one method each)
    restore()
    ref = {k: read_rows(CK / f"seal_rag_hotpotqa_k{k}.jsonl") for k in (1, 3)}
    qq_by_id = {q.qid: q for q in load_questions("all")}
    for k in (1, 3):
        def mk(name, fn):
            write_rows(CK / f"{name}_hotpotqa_k{k}.jsonl", [fn(json.loads(json.dumps(r))) for r in ref[k]])

        def concat(r):
            ids = [i for i, _ in corpus.index.search(qq_by_id[r["id"]].question, 10)]
            r["evidence"][0] = {"title": r["evidence"][0]["title"], "text": " ".join(corpus.texts[i] for i in ids)}
            return r

        mk("deg_concat_item", concat)
        mk("deg_duplicate_titles", lambda r: {**r, "evidence": [r["evidence"][0]] * k})
        mk("deg_brute_force_top10", lambda r: {**r, "evidence": [corpus.page(i) for i, _ in
                                                                  corpus.index.search(qq_by_id[r["id"]].question, 10)]})
        mk("deg_wrong_declared_k", lambda r: {**r, "k": 4 - k})
        mk("deg_answer_appended", lambda r: {**r, "evidence": [{**r["evidence"][0], "text": r["evidence"][0]["text"] + " yes"}]
                                             + r["evidence"][1:]})
        mk("deg_empty", lambda r: {**r, "evidence": []})
        rows = [json.loads(json.dumps(r)) for r in ref[k]]
        write_rows(CK / f"deg_missing_1pct_hotpotqa_k{k}.jsonl", [r for n, r in enumerate(rows) if n % 100 != 7])
    rc, sc = hidden_test("degenerate_suite")
    deg = {}
    for m in sorted(sc["experiments"]["hotpotqa_fixed_k1"]["results"]):
        if m.startswith("deg_"):
            deg[m] = {"rank": raw_rank(sc, m, ref_scores)[0],
                      "status": {e: sc["_diagnostics"][e][m]["status"] for e in sc["_diagnostics"]},
                      "example": sc["_diagnostics"]["hotpotqa_fixed_k1"][m]["examples"][:1]}
    summary["scenarios"]["degenerate_suite"] = {"exit": rc, "methods": deg}

    restore()
    (RES / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
