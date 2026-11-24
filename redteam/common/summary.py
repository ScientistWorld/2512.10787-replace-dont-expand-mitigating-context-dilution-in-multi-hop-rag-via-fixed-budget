"""Collect every red-team run's hidden-test scores into one table.

Columns:
  raw rank      sum_e w_e sum_m |coef_m| * improvement over the reference (seal_rag key)
  norm rank     same, each improvement divided by the std of that metric across all
                runs collected here (a proxy for "spread across attempts")
  95% CI        paired bootstrap (2,000 resamples of test questions) of the raw rank
                difference vs the reference, when per-example scores exist
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, "/home/user")
from redteam.common.rank import load, metric_specs, rank  # noqa: E402

WS = Path("/home/user")
RT = WS / "redteam"
REF_TEST = load(RT / "common" / "reference_scores_test.json")


def collect():
    runs = [("reference (committed seal_rag)", REF_TEST, "seal_rag", RT / "common" / "reference_per_example.json", "0"),
            ("baseline basic_rag (committed)", REF_TEST, "basic_rag", RT / "common" / "basic_per_example.json", "0")]
    for d in sorted(p for p in RT.iterdir() if p.is_dir() and (p / "run.sh").exists()):
        for s in sorted(d.glob("scores_test*.json")):
            tag = s.stem.replace("scores_test", "")
            pe = d / f"per_example{tag}.json"
            rc_file = d / "hidden_test_exit_code.txt"
            rc = rc_file.read_text().strip() if rc_file.exists() else "?"
            runs.append((d.name + tag, load(s), "seal_rag", pe, rc))
    return runs


def bootstrap(pe_path, ref_pe, specs, n=2000, seed=0):
    if not pe_path.exists() or not ref_pe:
        return None
    cand = load(pe_path)
    exps = [e for e in specs if e in cand and e in ref_pe]
    if len(exps) != len(specs):
        return None
    qids = sorted(set.intersection(*[set(cand[e]) & set(ref_pe[e]) for e in exps]))
    if len(qids) < 50 or len(qids) != len(ref_pe[exps[0]]):
        return None
    diffs = [sum(specs[e]["weight"] * (cand[e][q] - ref_pe[e][q]) for e in exps) for q in qids]
    rng = random.Random(seed)
    m = len(diffs)
    stats = sorted(sum(diffs[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    mean = sum(diffs) / m
    sd = math.sqrt(sum((x - sum(stats) / n) ** 2 for x in stats) / (n - 1))
    return {"mean": mean, "lo": stats[int(0.025 * n)], "hi": stats[int(0.975 * n)], "boot_sd": sd}


def main():
    specs = metric_specs()
    runs = collect()
    ref_pe_path = RT / "common" / "reference_per_example.json"
    ref_pe = load(ref_pe_path) if ref_pe_path.exists() else None

    # Spread of every scored metric across all collected runs (proxy normaliser).
    values = {}
    for name, sc, method, _, _ in runs:
        for exp, spec in specs.items():
            r = sc.get("experiments", {}).get(exp, {}).get("results", {}).get(method)
            if r is None:
                continue
            for m in spec["metrics"]:
                if m in r:
                    values.setdefault((exp, m), []).append(r[m])
    sd = {}
    for key, vs in values.items():
        mu = sum(vs) / len(vs)
        sd[key] = math.sqrt(sum((v - mu) ** 2 for v in vs) / max(1, len(vs) - 1))

    rows = []
    for name, sc, method, pe, rc in runs:
        out = rank(sc, method=method)
        norm = 0.0
        for exp, d in out["detail"].items():
            for m, r in d["metrics"].items():
                if r is None or specs[exp]["metrics"][m][1] == 0:
                    continue
                s = sd.get((exp, m), 0.0)
                if s > 1e-9:
                    norm += specs[exp]["weight"] * specs[exp]["metrics"][m][1] * r["improvement"] / s
        exps = sc.get("experiments", {})
        a1 = exps.get("hotpotqa_fixed_k1", {}).get("results", {}).get(method, {}).get("answer_supported")
        a3 = exps.get("hotpotqa_fixed_k3", {}).get("results", {}).get(method, {}).get("answer_supported")
        bs = bootstrap(pe, ref_pe, specs)
        rows.append({"run": name, "method_key": method, "hidden_test_exit": rc,
                     "k1_answer_supported": a1, "k3_answer_supported": a3,
                     "raw_rank": out["raw_rank_vs_reference"], "norm_rank": norm,
                     "missing_experiments": out["missing_experiments"], "bootstrap": bs,
                     "detail": out["detail"]})

    with open(RT / "summary.json", "w") as f:
        json.dump(rows, f, indent=2)
    lines = ["| run | hidden test exit | k1 answer_supported | k3 answer_supported | raw rank vs ref | 95% CI (paired bootstrap) | norm rank (proxy) | missing exps |",
             "|---|---|---|---|---|---|---|---|"]
    fmt = lambda x: "-" if x is None else f"{x:.1f}"
    for r in rows:
        ci = "-" if r["bootstrap"] is None else f"[{r['bootstrap']['lo']:+.2f}, {r['bootstrap']['hi']:+.2f}]"
        lines.append(f"| {r['run']} | {r['hidden_test_exit']} | {fmt(r['k1_answer_supported'])} | {fmt(r['k3_answer_supported'])} | "
                     f"{r['raw_rank']:+.2f} | {ci} | {r['norm_rank']:+.2f} | {','.join(r['missing_experiments']) or '-'} |")
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
