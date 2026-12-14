"""Loading and cleaning the BBC News dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .preprocessing import preview, tokenize

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = PROJECT_ROOT / "data" / "bbc-text.csv"


@dataclass
class CleaningReport:
    """What happened to the raw CSV on its way to the working corpus."""

    raw_rows: int
    missing_values: int
    exact_duplicates: int
    empty_after_preprocessing: int
    final_rows: int
    raw_category_counts: dict[str, int]
    final_category_counts: dict[str, int]
    duplicate_examples: list[dict]


def load_raw(path: str | Path = DEFAULT_DATASET) -> pd.DataFrame:
    return pd.read_csv(path)


def load_corpus(path: str | Path = DEFAULT_DATASET) -> tuple[pd.DataFrame, CleaningReport]:
    """Load the CSV, remove missing rows and duplicate articles, and tokenise.

    Duplicates are detected on the article text only (not text + category),
    so that the same story can never fill several result slots.
    Returns the cleaned frame (index 0..n-1, column ``doc_id``) and a report.
    """
    raw = load_raw(path)
    missing = int(raw.isna().any(axis=1).sum())
    df = raw.dropna(subset=["category", "text"]).copy()

    dup_mask = df.duplicated(subset="text", keep="first")
    dup_examples = (
        df[df.duplicated(subset="text", keep=False)]
        .assign(preview=lambda d: d["text"].map(lambda t: preview(t, 8)))
        .groupby("text", sort=False)
        .head(1)
        .head(5)[["category", "preview"]]
        .to_dict("records")
    )
    df = df[~dup_mask].copy()

    df["tokens"] = df["text"].map(tokenize)
    empty = int((df["tokens"].map(len) == 0).sum())
    df = df[df["tokens"].map(len) > 0].reset_index(drop=True)

    df["doc_id"] = df.index
    df["title"] = df["text"].map(preview)
    df["n_words"] = df["text"].str.split().map(len)
    df["n_tokens"] = df["tokens"].map(len)
    df["n_unique"] = df["tokens"].map(lambda t: len(set(t)))

    report = CleaningReport(
        raw_rows=len(raw),
        missing_values=missing,
        exact_duplicates=int(dup_mask.sum()),
        empty_after_preprocessing=empty,
        final_rows=len(df),
        raw_category_counts=raw["category"].value_counts().to_dict(),
        final_category_counts=df["category"].value_counts().to_dict(),
        duplicate_examples=dup_examples,
    )
    return df, report
