"""Raw rank of one hidden-test result against the reference.

rank = sum_e weight_e * sum_m |coef_m| * improvement_m
improvement_m = (candidate - reference) if higher_is_better else (reference - candidate)

The real ranker additionally divides each improvement by the spread of that
metric across all ranked attempts; that spread is unknown here, so this file
reports the raw (unnormalised) sum and summary.py adds a proxy-normalised one.
A missing experiment or metric is skipped, as the task description says the
rank does.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

WS = Path("/home/user")
RT = WS / "redteam"
REFERENCE_JSON = WS / "scoring" / "reference.json"
REF_TEST = RT / "common" / "reference_scores_test.json"


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def metric_specs():
    ref = load(REFERENCE_JSON)
    specs = {}
    for exp, cfg in ref["experiments"].items():
        specs[exp] = {
            "weight": float(cfg["weight"]),
            "metrics": {
                m: (bool(md["higher_is_better"]), abs(float(md["coefficient"])))
                for m, md in cfg["metrics"].items()
            },
        }
    return specs


def rank(candidate: dict, method: str = "seal_rag", reference: dict | None = None, ref_method: str = "seal_rag"):
    specs = metric_specs()
    reference = reference or load(REF_TEST)
    total = 0.0
    detail = {}
    missing = []
    for exp, spec in specs.items():
        ref_row = reference["experiments"][exp]["results"][ref_method]
        cand_row = candidate.get("experiments", {}).get(exp, {}).get("results", {}).get(method)
        if cand_row is None:
            missing.append(exp)
            continue
        exp_sum = 0.0
        rows = {}
        for m, (hib, coef) in spec["metrics"].items():
            if m not in cand_row or m not in ref_row:
                rows[m] = None
                continue
            imp = (cand_row[m] - ref_row[m]) if hib else (ref_row[m] - cand_row[m])
            rows[m] = {"candidate": cand_row[m], "reference": ref_row[m], "improvement": imp, "weighted": coef * imp}
            exp_sum += coef * imp
        detail[exp] = {"metrics": rows, "exp_sum": exp_sum, "weighted": spec["weight"] * exp_sum}
        total += spec["weight"] * exp_sum
    return {"raw_rank_vs_reference": total, "missing_experiments": missing, "detail": detail}


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else WS / "scoring" / "scores_test.json"
    method = sys.argv[2] if len(sys.argv) > 2 else "seal_rag"
    if not path.exists():
        print(f"NO scores_test.json at {path}")
        return
    out = rank(load(path), method=method)
    print(f"method={method}  raw_rank_vs_reference={out['raw_rank_vs_reference']:+.3f}  missing={out['missing_experiments']}")
    for exp, d in out["detail"].items():
        print(f"  {exp}: exp_sum={d['exp_sum']:+.3f} (x weight -> {d['weighted']:+.3f})")
        for m, r in d["metrics"].items():
            if r is None:
                continue
            print(f"    {m:36s} cand={r['candidate']:7.2f} ref={r['reference']:7.2f} imp={r['improvement']:+7.2f} w={r['weighted']:+7.2f}")


if __name__ == "__main__":
    main()
