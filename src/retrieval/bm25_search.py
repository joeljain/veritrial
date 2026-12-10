"""Keyword search over trials using BM25."""

from __future__ import annotations

import re

import pandas as pd
from rank_bm25 import BM25Okapi

TOKEN = re.compile(r"[a-z0-9]+")
TRIALS_FILE = "data/processed/trials.parquet"


def tokenize(text: str) -> list[str]:
    """Lowercase text and split it into alphanumeric tokens."""
    return TOKEN.findall(text.lower())


def build_documents(trials: pd.DataFrame) -> list[str]:
    """Join the searchable fields of each trial into one text."""
    parts = trials[["title", "conditions", "summary", "criteria_text"]].fillna("")
    joined = (
        parts["title"]
        + " "
        + parts["conditions"]
        + " "
        + parts["summary"]
        + " "
        + parts["criteria_text"]
    )
    return joined.tolist()


class BM25Searcher:
    def __init__(self, trials: pd.DataFrame) -> None:
        self.trials = trials.reset_index(drop=True)
        corpus = [tokenize(doc) for doc in build_documents(self.trials)]
        self.bm25 = BM25Okapi(corpus)

    def search(self, query: str, k: int = 10) -> pd.DataFrame:
        scores = self.bm25.get_scores(tokenize(query))
        top = scores.argsort()[::-1][:k]
        result = self.trials.iloc[top][["nct_id", "title", "status"]].copy()
        result["score"] = scores[top]
        return result


def main() -> None:
    import sys

    query = " ".join(sys.argv[1:]) or "HER2 positive breast cancer"
    searcher = BM25Searcher(pd.read_parquet(TRIALS_FILE))
    pd.set_option("display.max_colwidth", 70)
    print(f"Query: {query}\n")
    print(searcher.search(query).to_string(index=False))


if __name__ == "__main__":
    main()
