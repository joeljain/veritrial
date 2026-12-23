"""Interactive blind CLI annotator for eval/benchmarks/oncology_blind_v1_sheet.csv."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

DEFAULT_SHEET = Path("eval/benchmarks/oncology_blind_v1_sheet.csv")

RUBRIC = """
BLIND LABELING RUBRIC (NO MODEL OR RULE OUTPUTS SHOWN):
  - Inclusion criterion:
      [m] MET     = Patient note explicitly satisfies the requirement.
      [n] NOT_MET = Patient note explicitly violates/contradicts the requirement.
      [u] UNKNOWN = Note lacks information needed to verify (e.g. unmentioned FFPE, HIV/HBV, ULN, QTc, willingness).
  - Exclusion criterion (VeriTrial polarity — whether the excluded condition APPLIES to the patient):
      [m] MET     = Patient HAS the excluded condition/history (i.e. triggers exclusion -> ineligible).
      [n] NOT_MET = Patient clearly does NOT have the excluded condition (e.g. male for pregnancy; note denies CHF/ILD/brain mets).
      [u] UNKNOWN = Excluded condition/history is not mentioned in the note (do NOT guess NOT_MET for unmentioned vaccines/infections/labs).
Commands: m | n | u | b (back) | q (save & quit)
""".strip()


def run_annotator(sheet_path: Path) -> None:
    df = pd.read_csv(sheet_path, dtype=str).fillna("")
    total = len(df)
    idx = 0
    while idx < total and df.at[idx, "gold_label"] in ("MET", "NOT_MET", "UNKNOWN"):
        idx += 1

    print(RUBRIC)
    while idx < total:
        row = df.iloc[idx]
        done = int(df["gold_label"].isin(["MET", "NOT_MET", "UNKNOWN"]).sum())
        print("\n" + "=" * 88)
        print(f"[{done}/{total} labeled | Row {idx + 1}/{total}] {row['pair_id']} | {row['patient_id']} ({row['cohort']})")
        print(f"Trial: {row['nct_id']} — {row['trial_title']}")
        print("-" * 88)
        print(f"PATIENT NOTE:\n{row['patient_note']}")
        print("-" * 88)
        print(f"[{row['kind'].upper()}] CRITERION:\n{row['criterion_text']}")
        if row["gold_label"]:
            print(f"(Current label: {row['gold_label']})")
        ans = input("\nLabel [m=MET / n=NOT_MET / u=UNKNOWN / b=back / q=quit]: ").strip().lower()
        if ans == "q":
            df.to_csv(sheet_path, index=False)
            print(f"Saved progress ({done}/{total}) to {sheet_path}.")
            return
        if ans == "b":
            idx = max(0, idx - 1)
            continue
        mapping = {"m": "MET", "n": "NOT_MET", "u": "UNKNOWN"}
        if ans not in mapping:
            print("Invalid input. Enter m, n, u, b, or q.")
            continue
        df.at[idx, "gold_label"] = mapping[ans]
        df.to_csv(sheet_path, index=False)
        idx += 1

    df.to_csv(sheet_path, index=False)
    print(f"\nAll {total}/{total} pairs labeled and saved to {sheet_path}!")
    print(df["gold_label"].value_counts().to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sheet", type=Path, default=DEFAULT_SHEET)
    args = parser.parse_args()
    run_annotator(args.sheet)


if __name__ == "__main__":
    main()
