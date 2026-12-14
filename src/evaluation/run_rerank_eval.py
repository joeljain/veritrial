"""Compare hybrid search with and without the age/sex filter and a reranker."""

from __future__ import annotations

import json

import pandas as pd

from src.evaluation.run_eval import (
    CASES_FILE,
    SHEET_FILE,
    TRIALS_FILE,
    VALID,
    build_rankers,
    load_grades,
    make_row,
)
from src.retrieval.filters import eligible_mask, filter_ranking
from src.retrieval.rerank import make_scorer, rerank, trial_text


def main() -> None:
    cases = json.loads(CASES_FILE.read_text())
    sheet = pd.read_csv(SHEET_FILE, dtype=str, keep_default_na=False)
    grades = load_grades(sheet)
    complete = {c for c, g in sheet.groupby("case_id") if g["label"].isin(VALID).all()}
    trials = pd.read_parquet(TRIALS_FILE).reset_index(drop=True)
    hybrid = build_rankers(trials)["hybrid"]
    scorer = make_scorer()
    texts = {
        n: trial_text(t, c, k)
        for n, t, c, k in zip(
            trials["nct_id"], trials["title"], trials["conditions"], trials["criteria_text"]
        )
    }

    rows = []
    for case in cases:
        case_grades = grades.get(case["id"], {})
        n_relevant = sum(1 for g in case_grades.values() if g >= 1)
        if case["id"] not in complete or n_relevant == 0:
            continue
        mask = eligible_mask(trials, case["age"], case["sex"])
        allowed = set(trials.loc[mask, "nct_id"])
        queries = {"long": case["query"]}
        if "short_query" in case:
            queries["short"] = case["short_query"]
        for qname, query in queries.items():
            base = hybrid(query)
            kept = filter_ranking(base, allowed)
            reranked = rerank(query, kept, texts, scorer, top=50)
            for name, ranked in [
                ("hybrid", base),
                ("hybrid+filter", kept),
                ("hybrid+filter+rerank", reranked),
            ]:
                rows.append(make_row(case["id"], qname, name, n_relevant, ranked, case_grades))
            print("done", case["id"], qname, flush=True)

    print()
    print(pd.DataFrame(rows).to_string(index=False, float_format="{:.3f}".format))


if __name__ == "__main__":
    main()
