"""Print one trial in full: python -m src.evaluation.show_trial NCT01234567"""

from __future__ import annotations

import sys

import pandas as pd


def main() -> None:
    trials = pd.read_parquet("data/processed/trials.parquet")
    match = trials[trials["nct_id"] == sys.argv[1]]
    if match.empty:
        sys.exit("Trial not found")
    t = match.iloc[0]
    print(t["title"], "|", t["status"])
    print("Age (years):", t["min_age_years"], "to", t["max_age_years"], "| Sex:", t["sex"])
    print("\nSUMMARY:\n", t["summary"], "\n\nCRITERIA:\n", t["criteria_text"])


if __name__ == "__main__":
    main()
