"""Append more unlabeled candidates for one case; existing labels are untouched.

Usage:
    python -m src.evaluation.deepen_pool c01 --depth 30 --extra-query "short query"
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Iterable
from typing import cast

import pandas as pd

from src.evaluation.make_label_sheet import (
    CASES_FILE,
    SHEET_FILE,
    TRIALS_FILE,
    make_row,
)
from src.retrieval.bm25_search import BM25Searcher


def new_candidates(
    ranked_lists: Iterable[list[str]], existing: Iterable[str], rng: random.Random
) -> list[str]:
    """Merge ranked lists, drop trials already in the sheet, shuffle the rest."""
    seen = set(existing)
    merged: list[str] = []
    for ranked in ranked_lists:
        for nct_id in ranked:
            if nct_id not in seen:
                seen.add(nct_id)
                merged.append(nct_id)
    rng.shuffle(merged)  # hides which query and rank produced each trial
    return merged


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("case_id")
    parser.add_argument("--depth", type=int, default=30)
    parser.add_argument("--extra-query", action="append", default=[])
    args = parser.parse_args()

    cases = {c["id"]: c for c in json.loads(CASES_FILE.read_text())}
    case = cases[args.case_id]
    sheet = pd.read_csv(SHEET_FILE, dtype=str, keep_default_na=False)
    existing = sheet.loc[sheet["case_id"] == args.case_id, "nct_id"]

    trials = pd.read_parquet(TRIALS_FILE)
    searcher = BM25Searcher(trials)
    queries = [case["query"], *args.extra_query]
    ranked_lists = [list(searcher.search(q, k=args.depth)["nct_id"]) for q in queries]
    candidates = new_candidates(ranked_lists, existing, random.Random(1))
    if not candidates:
        print("No new candidates to add.")
        return

    details = trials.drop_duplicates("nct_id").set_index("nct_id")
    rows = [make_row(case, cast(pd.Series, details.loc[n]), n) for n in candidates]
    new = pd.DataFrame(rows).astype(object).fillna("").astype(str)
    pd.concat([sheet, new], ignore_index=True).to_csv(SHEET_FILE, index=False)
    print(f"Added {len(new)} new candidates for {args.case_id}.")


if __name__ == "__main__":
    main()
