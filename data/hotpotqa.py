"""HotpotQA fixed-budget evidence assembly: corpus, questions and the shared index.

Files (made by data/prepare_hotpotqa.py from the public HotpotQA distractor
validation parquet that scripts/download.sh fetches):

  data/downloads/hotpotqa/corpus.jsonl          every benchmark page, one per line: {"title", "text"}
                                                text = "<title>: " + " ".join(sentences)  (one page = one unit)
  data/downloads/hotpotqa/train.jsonl           the 1,000 train questions WITH labels (answer, supporting titles)
  data/downloads/hotpotqa/test_questions.jsonl  the 6,405 test questions, question text only (no labels)

Evidence returned by a method must be pages copied verbatim from corpus.jsonl.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from data.retrieval import BM25Index

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "downloads" / "hotpotqa"
CORPUS_PATH = DATA_DIR / "corpus.jsonl"
TRAIN_PATH = DATA_DIR / "train.jsonl"
TEST_QUESTIONS_PATH = DATA_DIR / "test_questions.jsonl"


@dataclass(frozen=True)
class Question:
    qid: str
    question: str
    split: str
    answer: str | None = None                      # train split only
    supporting_titles: tuple[str, ...] = field(default=())  # train split only


@dataclass
class Corpus:
    titles: list[str]
    texts: list[str]
    index: BM25Index | None = None

    def page(self, i: int) -> dict:
        return {"title": self.titles[i], "text": self.texts[i]}


def load_corpus(path: Path = CORPUS_PATH, build_index: bool = True) -> Corpus:
    titles, texts = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            titles.append(row["title"])
            texts.append(row["text"])
    corpus = Corpus(titles, texts)
    if build_index:
        corpus.index = BM25Index(texts)
    return corpus


def load_questions(split: str) -> list[Question]:
    """split in {"train", "test", "all"}; test questions carry no labels."""
    out: list[Question] = []
    if split in ("train", "all"):
        with open(TRAIN_PATH, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                out.append(Question(r["id"], r["question"], "train", r["answer"], tuple(r["supporting_titles"])))
    if split in ("test", "all"):
        with open(TEST_QUESTIONS_PATH, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                out.append(Question(r["id"], r["question"], "test"))
    if split not in ("train", "test", "all"):
        raise ValueError(f"unknown split {split}")
    return out


def write_predictions(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")
    tmp.replace(path)
