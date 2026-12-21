"""Audit training/evaluation datasets for provenance, label sources, and patient/trial leakage."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    report: dict[str, object] = {}

    trials = pd.read_parquet("data/processed/trials.parquet")
    criteria = pd.read_parquet("data/processed/criteria.parquet")
    corpus_ncts = set(trials["nct_id"].astype(str))
    report["corpus"] = {
        "trials_rows": len(trials),
        "unique_trials": len(corpus_ncts),
        "criteria_rows": len(criteria),
        "criteria_kinds": criteria["kind"].value_counts(dropna=False).to_dict(),
    }

    cases_path = Path("eval/cases.json")
    sheet_path = Path("eval/label_sheet.csv")
    sheet_cases: set[str] = set()
    sheet_ncts: set[str] = set()
    if sheet_path.exists():
        sheet = pd.read_csv(sheet_path, dtype=str, keep_default_na=False)
        labeled = sheet[sheet["label"] != ""]
        sheet_cases = set(labeled["case_id"])
        sheet_ncts = set(labeled["nct_id"])
        report["label_sheet"] = {
            "total_rows": len(sheet),
            "labeled_rows": len(labeled),
            "unique_cases": sorted(sheet_cases),
            "unique_ncts": len(sheet_ncts),
            "label_dist": labeled["label"].value_counts().to_dict(),
            "per_case_counts": labeled.groupby("case_id").size().to_dict(),
            "missing_from_corpus": len(sheet_ncts - corpus_ncts),
        }

    rr_pairs = load_jsonl(Path("artifacts/reranker_pairs.jsonl"))
    rr_ncts = {str(r.get("nct_id", "")) for r in rr_pairs if r.get("nct_id")}
    rr_cases = {str(r.get("case_id", "")) for r in rr_pairs if r.get("case_id")}
    report["reranker_pairs"] = {
        "rows": len(rr_pairs),
        "unique_cases": len(rr_cases),
        "unique_ncts": len(rr_ncts),
        "overlap_with_label_sheet_cases": len(rr_cases & sheet_cases),
        "overlap_with_label_sheet_ncts": len(rr_ncts & sheet_ncts),
    }

    sft_rows = load_jsonl(Path("data/processed/qlora_patient_sft.jsonl"))
    overrides = load_jsonl(Path("artifacts/overrides_eval.jsonl"))
    report["other_artifacts"] = {
        "qlora_patient_sft_rows": len(sft_rows),
        "overrides_eval_rows": len(overrides),
        "cases_json_count": len(json.loads(cases_path.read_text())) if cases_path.exists() else 0,
    }

    flags: list[str] = []
    if len(sheet_cases) < 10:
        flags.append(f"UNDERPOWERED_LTR_EVAL: eval/label_sheet.csv has only {len(sheet_cases)} labeled patients.")
    if rr_cases & sheet_cases:
        flags.append(f"CASE_OVERLAP: {len(rr_cases & sheet_cases)} cases appear in both reranker_pairs.jsonl and label_sheet.csv.")
    if rr_ncts & sheet_ncts:
        flags.append(f"TRIAL_OVERLAP: {len(rr_ncts & sheet_ncts)} trials appear in both reranker_pairs.jsonl and label_sheet.csv.")
    report["audit_flags"] = flags

    out = Path("artifacts/data_leakage_audit.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
