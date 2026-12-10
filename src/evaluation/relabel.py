"""Correct one label: python -m src.evaluation.relabel c01 NCT01234567 1 "note" """

from __future__ import annotations

import sys

import pandas as pd

from src.evaluation.label_cli import SHEET_FILE, VALID


def set_label(
    sheet: pd.DataFrame, case_id: str, nct_id: str, label: str, note: str = ""
) -> pd.DataFrame:
    """Return a copy of the sheet with one label changed."""
    if label not in VALID:
        raise ValueError(f"label must be one of {sorted(VALID)}")
    hit = (sheet["case_id"] == case_id) & (sheet["nct_id"] == nct_id)
    if hit.sum() != 1:
        raise ValueError(f"expected exactly one row, found {hit.sum()}")
    updated = sheet.copy()
    updated.loc[hit, "label"] = label
    if note:
        updated.loc[hit, "notes"] = note
    return updated


def main() -> None:
    if len(sys.argv) not in (4, 5):
        sys.exit('Usage: python -m src.evaluation.relabel c01 NCT0123 1 "note"')
    case_id, nct_id, label = sys.argv[1:4]
    note = sys.argv[4] if len(sys.argv) == 5 else ""
    sheet = pd.read_csv(SHEET_FILE, dtype=str, keep_default_na=False)
    set_label(sheet, case_id, nct_id, label, note).to_csv(SHEET_FILE, index=False)
    print(f"Set {case_id} {nct_id} to {label}")


if __name__ == "__main__":
    main()
