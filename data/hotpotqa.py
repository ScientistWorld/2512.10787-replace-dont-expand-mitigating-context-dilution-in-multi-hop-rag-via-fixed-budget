from __future__ import annotations

import re
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class Passage:
    title: str
    text: str


@dataclass(frozen=True)
class HotpotExample:
    qid: str
    question: str
    answer: str
    passages: list[Passage]
    gold_titles: set[str]


def normalize_title(title: str) -> str:
    return re.sub(r"\s+", " ", str(title).strip()).lower()


def normalize_answer(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def answer_in_text(answer: str, text: str) -> bool:
    ans = normalize_answer(answer)
    if not ans:
        return False
    return ans in normalize_answer(text)


def _as_py(value: Any) -> Any:
    if hasattr(value, "as_py"):
        return value.as_py()
    return value


def _to_list(value: Any) -> list[Any]:
    value = _as_py(value)
    if value is None:
        return []
    if hasattr(value, "tolist"):
        return list(value.tolist())
    return list(value)


def _extract_context(row: pd.Series) -> list[Passage]:
    context = _as_py(row["context"])
    if isinstance(context, dict):
        titles = _to_list(context.get("title"))
        sentence_groups = _to_list(context.get("sentences"))
    else:
        titles = _to_list(getattr(context, "title", None))
        sentence_groups = _to_list(getattr(context, "sentences", None))

    passages: list[Passage] = []
    for title, sentences in zip(titles, sentence_groups):
        if sentences is None:
            sentences = []
        sentence_list = [str(s) for s in list(sentences)]
        clean_title = str(title)
        text = f"{clean_title}: " + " ".join(sentence_list)
        passages.append(Passage(title=clean_title, text=text))
    return passages


def _extract_gold_titles(row: pd.Series) -> set[str]:
    facts = _as_py(row["supporting_facts"])
    titles: list[str]
    if isinstance(facts, dict):
        titles = _to_list(facts.get("title"))
    else:
        titles = _to_list(getattr(facts, "title", None))
    return {normalize_title(t) for t in titles}


def load_hotpotqa(path: str | Path, limit: int | None = None, seed: int = 20250101) -> list[HotpotExample]:
    df = pd.read_parquet(path)
    if limit is not None and limit < len(df):
        df = df.sample(n=limit, random_state=seed).reset_index(drop=True)

    examples: list[HotpotExample] = []
    for _, row in df.iterrows():
        examples.append(
            HotpotExample(
                qid=str(row.get("id", row.get("_id", len(examples)))),
                question=str(row["question"]),
                answer=str(row["answer"]),
                passages=_extract_context(row),
                gold_titles=_extract_gold_titles(row),
            )
        )
    return examples


def load_2wiki(path: str | Path, limit: int | None = None, seed: int = 20250101) -> list[HotpotExample]:
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    if limit is not None and limit < len(rows):
        df = pd.DataFrame(rows)
        rows = df.sample(n=limit, random_state=seed).to_dict(orient="records")

    examples: list[HotpotExample] = []
    for row in rows:
        passages = []
        for title, sentences in row.get("context", []):
            sentence_list = [str(s) for s in sentences]
            clean_title = str(title)
            passages.append(Passage(title=clean_title, text=f"{clean_title}: " + " ".join(sentence_list)))
        gold_titles = {normalize_title(fact[0]) for fact in row.get("supporting_facts", []) if fact}
        examples.append(
            HotpotExample(
                qid=str(row.get("_id", len(examples))),
                question=str(row["question"]),
                answer=str(row["answer"]),
                passages=passages,
                gold_titles=gold_titles,
            )
        )
    return examples


def load_multihop_examples(dataset: str, path: str | Path, limit: int | None = None, seed: int = 20250101) -> list[HotpotExample]:
    if dataset == "hotpotqa":
        return load_hotpotqa(path, limit=limit, seed=seed)
    if dataset == "2wiki":
        return load_2wiki(path, limit=limit, seed=seed)
    raise ValueError(f"unknown dataset: {dataset}")
