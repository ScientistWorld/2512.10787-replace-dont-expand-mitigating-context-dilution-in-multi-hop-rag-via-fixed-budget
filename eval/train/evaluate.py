"""Visible train scorer: HotpotQA fixed-budget evidence assembly (k=1 and k=3).

Same scoring contract as the hidden test scorer, on the 1,000 visible train
questions (labels in data/downloads/hotpotqa/train.jsonl). Self-contained
(standard library only; imports nothing from data/ or method/):
  corpus_hashes.txt   SHA-256 prefixes of every benchmark page ("<title>\\0<text>")
and the Basic RAG baseline (BM25 top-k) is computed here, not read from disk.

Every method on disk is scored: each checkpoints/<method>_hotpotqa_k{1,3}.jsonl,
plus the reference method `seal_rag`, which is always expected. A method's
experiment FAILS (every scored metric gets its worst value, 0) when its artifact
is missing or unreadable, or when any train question has no row, a row that does
not declare the experiment's k, a wrong number of evidence items, a repeated page,
or an evidence item that is not a verbatim corpus page. Every scored
number is recomputed from the returned evidence; nothing a method writes besides
its evidence is trusted.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import heapq
import json
import math
import re
import sys
import unicodedata
from array import array
from collections import Counter, defaultdict
from pathlib import Path

SLICE = "train"
HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent.parent
LABELS = WORKSPACE / "data" / "downloads" / "hotpotqa" / "train.jsonl"
HASHES = HERE / "corpus_hashes.txt"
CORPUS = WORKSPACE / "data" / "downloads" / "hotpotqa" / "corpus.jsonl"
EXPERIMENTS = {"hotpotqa_fixed_k1": 1, "hotpotqa_fixed_k3": 3}
REFERENCE_METHOD = "seal_rag"
BASELINE_METHOD = "basic_rag"   # computed by this evaluator; artifacts with this name are ignored
ARTIFACT = re.compile(r"^(?P<method>[A-Za-z0-9][A-Za-z0-9_.\-]*?)_hotpotqa_k(?P<k>[13])\.jsonl$")
METRICS = {
    1: ["answer_supported", "answer_in_gold_evidence", "gold_title_precision", "gold_title_recall", "gold_title_f1"],
    3: ["answer_supported", "answer_in_gold_evidence", "gold_title_precision", "gold_title_recall", "gold_title_f1",
        "full_gold_coverage"],
}
WORST = 0.0  # every scored metric is a percentage where higher is better


# ----------------------------------------------------------------------------- text normalisation
def _fold(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def answer_tokens(text: str) -> list[str]:
    text = re.sub(r"[^a-z0-9]+", " ", _fold(str(text)).lower())
    return [t for t in text.split() if t not in ("a", "an", "the")]


def contains(needle: list[str], hay: list[str]) -> bool:
    n = len(needle)
    if n == 0:
        return False
    first = needle[0]
    return any(hay[i] == first and hay[i:i + n] == needle for i in range(len(hay) - n + 1))


def title_key(title: str) -> str:
    return " ".join(str(title).split()).lower()


def page_hash(title: str, text: str) -> str:
    return hashlib.sha256((title + "\x00" + text).encode("utf-8")).hexdigest()[:16]


# ----------------------------------------------------------------------------- per-question scoring
def check_row(row, k: int, hashes: set) -> str | None:
    """Return None for a valid fixed-budget row, else the violated constraint."""
    if not isinstance(row, dict):
        return "row is not an object"
    declared = row.get("k")
    if isinstance(declared, bool) or not isinstance(declared, int) or declared != k:
        return f"declares k={declared!r}, experiment needs k={k}"
    ev = row.get("evidence")
    if not isinstance(ev, list) or len(ev) != k:
        return f"needs exactly {k} evidence items"
    keys = set()
    for item in ev:
        if not isinstance(item, dict) or not isinstance(item.get("title"), str) or not isinstance(item.get("text"), str):
            return "evidence item without string title/text"
        if page_hash(item["title"], item["text"]) not in hashes:
            return "evidence item is not a verbatim corpus page"
        keys.add(item["title"])  # corpus titles are unique; a few differ only in letter case
    if len(keys) != k:
        return "duplicate evidence pages"
    return None


def score_row(ev: list[dict], label: dict, k: int) -> dict:
    gold = {title_key(t) for t in label["supporting_titles"]}
    pred = [title_key(e["title"]) for e in ev]
    hits = len(set(pred) & gold)
    precision = hits / k
    recall = hits / max(1, len(gold))
    f1 = 0.0 if hits == 0 else 2 * precision * recall / (precision + recall)
    full = gold <= set(pred)
    ans = label["answer"]
    if ans.strip().lower() in ("yes", "no"):
        # a yes/no comparison is supported only when both compared pages are present
        supported = gold_supported = full
    else:
        a = answer_tokens(ans)
        supported = contains(a, answer_tokens(" ".join(e["text"] for e in ev)))
        gold_supported = contains(a, answer_tokens(" ".join(e["text"] for e, p in zip(ev, pred) if p in gold)))
    out = {"answer_supported": float(supported), "answer_in_gold_evidence": float(gold_supported),
           "gold_title_precision": precision, "gold_title_recall": recall, "gold_title_f1": f1}
    if k > 1:
        out["full_gold_coverage"] = float(full)
    return out


def read_artifact(path: Path, wanted: set) -> tuple[dict, list[str]]:
    rows: dict[str, object] = {}
    dup: set = set()
    errors: list[str] = []
    try:
        with open(path, encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    errors.append(f"line {n}: not JSON")
                    continue
                qid = str(row.get("id")) if isinstance(row, dict) else None
                if qid in wanted:
                    if qid in rows:
                        dup.add(qid)
                    rows[qid] = row
    except (OSError, UnicodeDecodeError) as exc:
        errors.append(f"unreadable: {exc}")
    for qid in dup:
        rows[qid] = None  # ambiguous: two answers for one question
    return rows, errors


def score_experiment(rows: dict | None, labels: dict, k: int, hashes: set, read_errors: list[str]) -> tuple[dict, dict, dict]:
    names = METRICS[k]
    per_q: dict[str, dict] = {}
    invalid = []
    if rows is None:
        invalid.append("artifact missing")
    else:
        for qid, label in labels.items():
            row = rows.get(qid)
            why = "no row" if row is None else check_row(row, k, hashes)
            if why:
                invalid.append(f"{qid}: {why}")
                continue
            per_q[qid] = score_row(row["evidence"], label, k)
    failed = bool(invalid) or rows is None
    if failed:
        result = {m: WORST for m in names}
    else:
        n = len(labels)
        result = {m: round(100.0 * sum(r[m] for r in per_q.values()) / n, 4) for m in names}
    diag = {"status": "failed" if failed else "ok", "n_questions": len(labels),
            "n_invalid": len(invalid) if rows is not None else len(labels),
            "examples": (invalid[:5] + read_errors[:3])}
    return result, diag, per_q


# ----------------------------------------------------------------------------- evaluator-owned baseline (BM25 top-k)
_STOP = frozenset(
    "the a an and or of in to for on by with from that this which who what when where was were is are did does "
    "do same as than also its it his her at be been has have had not but he she they their them into after before "
    "during about over under between both either whose whom how many much".split()
)


def _tok(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", _fold(text).lower()) if w not in _STOP and len(w) > 1]


class _BM25:
    def __init__(self, texts: list[str], k1: float = 0.9, b: float = 0.4):
        self.k1 = k1
        post: dict = defaultdict(lambda: (array("i"), array("f")))
        lens = []
        for i, t in enumerate(texts):
            c = Counter(_tok(t))
            lens.append(sum(c.values()))
            for w, n in c.items():
                post[w][0].append(i)
                post[w][1].append(n)
        avg = sum(lens) / max(1, len(lens))
        self.post = dict(post)
        self.idf = {w: math.log(1 + (len(texts) - len(d) + 0.5) / (len(d) + 0.5)) for w, (d, _) in self.post.items()}
        self.norm = [k1 * (1 - b + b * n / avg) for n in lens]

    def search(self, q: str, k: int) -> list[int]:
        acc: dict = defaultdict(float)
        for w in sorted(set(_tok(q))):
            if w in self.post:
                idf = self.idf[w]
                d, f = self.post[w]
                for i, n in zip(d, f):
                    acc[i] += idf * n * (self.k1 + 1) / (n + self.norm[i])
        return [i for _, i in heapq.nsmallest(k, ((-s, i) for i, s in acc.items()))]


def baseline_rows(labels: dict, hash_order: list[str]) -> dict | None:
    """Basic RAG over the verified corpus, pages indexed in canonical order."""
    if not CORPUS.exists():
        return None
    pos = {h: i for i, h in enumerate(hash_order)}
    pages: list = [None] * len(hash_order)
    with open(CORPUS, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
                h = page_hash(r["title"], r["text"])
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
            if h in pos:
                pages[pos[h]] = (r["title"], r["text"])
    if any(p is None for p in pages):
        return None
    index = _BM25([t for _, t in pages])
    out = {}
    for k in sorted(set(EXPERIMENTS.values())):
        out[k] = {qid: {"id": qid, "k": k, "evidence": [{"title": pages[i][0], "text": pages[i][1]}
                                                       for i in index.search(lab["question"], k)]}
                  for qid, lab in labels.items()}
    return out


# ----------------------------------------------------------------------------- driver
def discover(ckpt_dir: Path) -> dict[str, dict[int, Path]]:
    found: dict[str, dict[int, Path]] = defaultdict(dict)
    for p in sorted(glob.glob(str(ckpt_dir / "*_hotpotqa_k*.jsonl"))):
        m = ARTIFACT.match(Path(p).name)
        if m and Path(p).is_file():
            found[m.group("method")][int(m.group("k"))] = Path(p)
    return found


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", default=str(WORKSPACE / "checkpoints"))
    ap.add_argument("--output", default=str(WORKSPACE / "scoring" / "scores_train.json"))
    ap.add_argument("--per-question", default=None, help="optional: also dump per-question metrics (analysis only)")
    a = ap.parse_args()

    labels = {}
    with open(LABELS, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            labels[r["id"]] = {"question": r["question"], "answer": r["answer"],
                               "supporting_titles": r["supporting_titles"]}
    hash_order = HASHES.read_text().split()
    hashes = set(hash_order)
    found = discover(Path(a.checkpoints))
    if BASELINE_METHOD in found:
        print(f"note: ignoring artifacts named {BASELINE_METHOD}; the baseline is computed by the evaluator")
        found.pop(BASELINE_METHOD)
    methods = sorted(set(found) | {REFERENCE_METHOD})

    experiments = {e: {"results": {}} for e in EXPERIMENTS}
    diagnostics: dict = {e: {} for e in EXPERIMENTS}
    per_question: dict = {e: {} for e in EXPERIMENTS}
    base = baseline_rows(labels, hash_order)
    if base is None:
        print("warning: corpus missing or incomplete; evaluator-owned baseline not computed", file=sys.stderr)
    for exp, k in EXPERIMENTS.items():
        if base is not None:
            res, diag, pq = score_experiment(base[k], labels, k, hashes, [])
            experiments[exp]["results"][BASELINE_METHOD] = res
            diagnostics[exp][BASELINE_METHOD] = diag
            per_question[exp][BASELINE_METHOD] = pq
        for method in methods:
            path = found.get(method, {}).get(k)
            rows, errs = (read_artifact(path, set(labels)) if path is not None else (None, []))
            res, diag, pq = score_experiment(rows, labels, k, hashes, errs)
            experiments[exp]["results"][method] = res
            diagnostics[exp][method] = diag
            per_question[exp][method] = pq

    scores = {"slice": SLICE, "experiments": experiments, "_diagnostics": diagnostics}
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(scores, indent=2) + "\n")
    tmp.replace(out)
    if a.per_question:
        Path(a.per_question).write_text(json.dumps(per_question))
    for exp in EXPERIMENTS:
        for m, r in experiments[exp]["results"].items():
            st = diagnostics[exp][m]["status"]
            print(f"{exp:18s} {m:28s} {st:6s} " + " ".join(f"{k}={v:.2f}" for k, v in r.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
