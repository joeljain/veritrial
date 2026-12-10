"""Score BM25 query variants against the labeled gold set."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.evaluation.metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from src.retrieval.bm25_search import BM25Searcher

CASES_FILE = Path("eval/cases.json")
SHEET_FILE = Path("eval/label_sheet.csv")
TRIALS_FILE = Path("data/processed/trials.parquet")
VALID = {"0", "1", "2"}
K = 10


def load_grades(sheet: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Map case id to {trial id: grade}, using labeled rows only."""
    labeled = sheet[sheet["label"].isin(VALID)]
    return {
        case_id: {n: int(g) for n, g in zip(grp["nct_id"], grp["label"])}
        for case_id, grp in labeled.groupby("case_id")
    }


def score_ranking(ranked: list[str], grades: dict[str, int], k: int = K) -> dict:
    """Metrics for one ranked list against one case's grades."""
    relevant = {t for t, g in grades.items() if g >= 1}
    return {
        "recall": recall_at_k(ranked, relevant, k),
        "ndcg": ndcg_at_k(ranked, grades, k),
        "mrr": reciprocal_rank(ranked, relevant),
        "unjudged": sum(1 for t in ranked[:k] if t not in grades),
    }


def main() -> None:
    cases = json.loads(CASES_FILE.read_text())
    sheet = pd.read_csv(SHEET_FILE, dtype=str, keep_default_na=False)
    grades = load_grades(sheet)
    complete = {c for c, g in sheet.groupby("case_id") if g["label"].isin(VALID).all()}
    searcher = BM25Searcher(pd.read_parquet(TRIALS_FILE))

    rows, skipped = [], 0
    for case in cases:
        case_grades = grades.get(case["id"], {})
        n_relevant = sum(1 for g in case_grades.values() if g >= 1)
        if case["id"] not in complete or n_relevant == 0:
            skipped += 1
            continue
        variants = {"long": case["query"]}
        if "short_query" in case:
            variants["short"] = case["short_query"]
        for name, query in variants.items():
            ranked = list(searcher.search(query, k=100)["nct_id"])
            row = {"case": case["id"], "query": name, "relevant": n_relevant}
            rows.append({**row, **score_ranking(ranked, case_grades)})

    print(f"Metrics at k={K}. Skipped {skipped} cases (unfinished or no relevant trial).\n")
    print(pd.DataFrame(rows).to_string(index=False, float_format="{:.3f}".format))


if __name__ == "__main__":
    main()
