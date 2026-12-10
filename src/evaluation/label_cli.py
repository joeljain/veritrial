"""Label trials in the terminal. Usage: python -m src.evaluation.label_cli c01"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

SHEET_FILE = Path("eval/label_sheet.csv")
TRIALS_FILE = Path("data/processed/trials.parquet")
VALID = {"0", "1", "2"}
POSITIVE = {"1", "2"}
PROMPT = "Label 0/1/2 | f=full text | n=note | s=skip | q=quit > "


def load_sheet() -> pd.DataFrame:
    return pd.read_csv(SHEET_FILE, dtype=str, keep_default_na=False)


def progress(sheet: pd.DataFrame) -> pd.DataFrame:
    """Labeled and total row counts per case."""
    flagged = sheet.assign(labeled=sheet["label"].isin(VALID))
    return flagged.groupby("case_id").agg(
        labeled=("labeled", "sum"), total=("labeled", "size")
    )


def can_accept(answer: str, read_full: bool) -> bool:
    """A 1 or 2 is only accepted after the full criteria were opened."""
    if answer not in VALID:
        return False
    return read_full or answer not in POSITIVE


def label_case(case_id: str) -> None:
    sheet = load_sheet()
    todo = sheet.index[(sheet["case_id"] == case_id) & ~sheet["label"].isin(VALID)]
    if len(todo) == 0:
        print(f"Nothing left to label for {case_id}.")
        return
    trials = pd.read_parquet(TRIALS_FILE).drop_duplicates("nct_id").set_index("nct_id")
    for n, idx in enumerate(todo, start=1):
        row = sheet.loc[idx]
        min_age = row["min_age_years"] or "?"
        max_age = row["max_age_years"] or "no limit"
        print("=" * 80)
        print(f"[{n}/{len(todo)}] {row['nct_id']} | {row['status']}")
        print(f"PATIENT: {row['patient']}\n")
        print(f"TRIAL: {row['title']}")
        print(f"Age: {min_age} to {max_age} | Sex: {row['sex']}\n")
        print(row["criteria_preview"], "...\n")
        read_full = False
        while True:
            answer = input(PROMPT).strip().lower()
            if answer in VALID:
                if not can_accept(answer, read_full):
                    print("Press f and read the full criteria before labeling 1 or 2.")
                    continue
                sheet.loc[idx, "label"] = answer
                sheet.to_csv(SHEET_FILE, index=False)  # autosave
                break
            if answer == "f":
                read_full = True
                print(trials.loc[row["nct_id"], "criteria_text"])
            elif answer == "n":
                sheet.loc[idx, "notes"] = input("Note: ").strip()
                sheet.to_csv(SHEET_FILE, index=False)
            elif answer == "s":
                break
            elif answer == "q":
                print(progress(sheet))
                return
    print(progress(sheet))


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m src.evaluation.label_cli c01")
    try:
        label_case(sys.argv[1])
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Your labels so far are saved.")


if __name__ == "__main__":
    main()
