"""Add every retriever's unlabeled top-k trials to the label sheet.

Usage: python -m src.evaluation.pool_retrievers
Existing labels are never touched; only new rows are appended.
"""

from __future__ import annotations

import json
import random
from typing import cast

import pandas as pd

from src.evaluation.deepen_pool import new_candidates
from src.evaluation.make_label_sheet import (
    CASES_FILE,
    SHEET_FILE,
    TRIALS_FILE,
    make_row,
)
from src.evaluation.run_eval import VALID, build_rankers

K = 10


def main() -> None:
    cases = json.loads(CASES_FILE.read_text())
    sheet = pd.read_csv(SHEET_FILE, dtype=str, keep_default_na=False)
    trials = pd.read_parquet(TRIALS_FILE).reset_index(drop=True)
    rankers = build_rankers(trials)
    details = trials.drop_duplicates("nct_id").set_index("nct_id")
    complete = {c for c, g in sheet.groupby("case_id") if g["label"].isin(VALID).all()}
    rng = random.Random(2)

    rows: list[dict[str, object]] = []
    for case in cases:
        if case["id"] not in complete:
            continue
        queries = [case["query"]]
        if "short_query" in case:
            queries.append(case["short_query"])
        lists = [rank(q)[:K] for q in queries for rank in rankers.values()]
        existing = sheet.loc[sheet["case_id"] == case["id"], "nct_id"]
        found = new_candidates(lists, existing, rng)
        print(f"{case['id']}: {len(found)} new candidates")
        rows.extend(make_row(case, cast(pd.Series, details.loc[n]), n) for n in found)

    if not rows:
        print("Nothing to add.")
        return
    new = pd.DataFrame(rows).astype(object).fillna("").astype(str)
    pd.concat([sheet, new], ignore_index=True).to_csv(SHEET_FILE, index=False)
    print(f"Added {len(new)} rows to {SHEET_FILE}")


if __name__ == "__main__":
    main()
