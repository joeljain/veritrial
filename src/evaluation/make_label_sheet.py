"""Create a CSV for hand-labeling candidate trials for each evaluation case."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pandas as pd

from src.retrieval.bm25_search import BM25Searcher

CASES_FILE = Path("eval/cases.json")
TRIALS_FILE = Path("data/processed/trials.parquet")
SHEET_FILE = Path("eval/label_sheet.csv")
CANDIDATES_PER_CASE = 15
PREVIEW_CHARS = 900


def _clean(value: object) -> str:
    return "" if pd.isna(value) else " ".join(str(value).split())


def build_sheet(cases: list[dict], trials: pd.DataFrame, k: int) -> pd.DataFrame:
    searcher = BM25Searcher(trials)
    details = trials.drop_duplicates("nct_id").set_index("nct_id")
    shuffler = random.Random(0)
    rows = []
    for case in cases:
        candidates = list(searcher.search(case["query"], k=k)["nct_id"])
        shuffler.shuffle(candidates)  # hide the BM25 rank to avoid anchoring
        for nct_id in candidates:
            trial = details.loc[nct_id]
            rows.append(
                {
                    "case_id": case["id"],
                    "nct_id": nct_id,
                    "label": "",
                    "notes": "",
                    "patient": case["query"],
                    "title": _clean(trial["title"]),
                    "status": trial["status"],
                    "min_age_years": trial["min_age_years"],
                    "max_age_years": trial["max_age_years"],
                    "sex": trial["sex"],
                    "criteria_preview": _clean(trial["criteria_text"])[:PREVIEW_CHARS],
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    if SHEET_FILE.exists() and "--force" not in sys.argv:
        sys.exit(f"{SHEET_FILE} already exists. Refusing to overwrite your labels.")
    cases = json.loads(CASES_FILE.read_text())
    trials = pd.read_parquet(TRIALS_FILE)
    sheet = build_sheet(cases, trials, CANDIDATES_PER_CASE)
    sheet.to_csv(SHEET_FILE, index=False)
    print(f"Wrote {len(sheet)} rows to {SHEET_FILE}")


if __name__ == "__main__":
    main()
