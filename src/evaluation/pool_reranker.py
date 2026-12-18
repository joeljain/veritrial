"""Add the reranked top-k trials to the label sheet (existing labels untouched)."""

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
from src.retrieval.filters import eligible_mask, filter_ranking
from src.retrieval.rerank import make_scorer, rerank, trial_text

K = 10


def main() -> None:
    cases = json.loads(CASES_FILE.read_text())
    sheet = pd.read_csv(SHEET_FILE, dtype=str, keep_default_na=False)
    trials = pd.read_parquet(TRIALS_FILE).reset_index(drop=True)
    details = trials.drop_duplicates("nct_id").set_index("nct_id")
    hybrid = build_rankers(trials)["hybrid"]
    scorer = make_scorer()
    texts = {
        n: trial_text(t, c, k)
        for n, t, c, k in zip(
            trials["nct_id"], trials["title"], trials["conditions"], trials["criteria_text"]
        )
    }
    complete = {c for c, g in sheet.groupby("case_id") if g["label"].isin(VALID).all()}
    rng = random.Random(3)

    rows: list[dict[str, object]] = []
    for case in cases:
        if case["id"] not in complete:
            continue
        allowed = set(trials.loc[eligible_mask(trials, case["age"], case["sex"]), "nct_id"])
        queries = [case["query"]]
        if "short_query" in case:
            queries.append(case["short_query"])
        lists = []
        for query in queries:
            kept = filter_ranking(hybrid(query), allowed)
            lists.append(rerank(query, kept, texts, scorer, top=50)[:K])
        existing = sheet.loc[sheet["case_id"] == case["id"], "nct_id"]
        found = new_candidates(lists, existing, rng)
        print(f"{case['id']}: {len(found)} new candidates", flush=True)
        rows.extend(make_row(case, cast(pd.Series, details.loc[n]), n) for n in found)

    if not rows:
        print("Nothing to add.")
        return
    new = pd.DataFrame(rows).astype(object).fillna("").astype(str)
    pd.concat([sheet, new], ignore_index=True).to_csv(SHEET_FILE, index=False)
    print(f"Added {len(new)} rows to {SHEET_FILE}")


if __name__ == "__main__":
    main()
