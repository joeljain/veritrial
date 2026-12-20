"""Fail CI if evaluation metrics regress below baseline or PHI patterns leak into exports."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

THRESHOLDS = {
    "recall_at_k": 1.0,
    "mrr": 1.0,
    "ndcg_at_k": 0.88,
    "criterion_f1": 0.85,
    "citation_accuracy": 1.0,
    "selective_accuracy": 1.0,
}

MAX_THRESHOLDS = {
    "ece": 0.25,
    "brier_score": 0.15,
    "ocr_cer": 0.05,
    "ocr_wer": 0.05,
}

NEUROSYMBOLIC_MIN_THRESHOLDS = {
    "macro_f1": 0.90,
    "accuracy": 0.90,
    "negation_slice_accuracy": 0.95,
    "selective_accuracy": 0.95,
}

NEUROSYMBOLIC_MAX_THRESHOLDS = {
    "false_met_rate": 0.02,
    "ece_10bin": 0.10,
    "brier_score": 0.10,
}

PHI_PATTERNS = {
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "phone": re.compile(r"\b(?:\+?\d{1,2}[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"),
}


def check_metrics(summary: dict) -> list[str]:
    failures: list[str] = []
    for k, min_val in THRESHOLDS.items():
        val = summary.get(k)
        if val is None or val < min_val:
            failures.append(f"Metric {k}={val} is below minimum {min_val}")
    for k, max_val in MAX_THRESHOLDS.items():
        val = summary.get(k)
        if val is None or val > max_val:
            failures.append(f"Metric {k}={val} exceeds maximum {max_val}")
    return failures


def check_neurosymbolic_metrics(payload: dict) -> list[str]:
    failures: list[str] = []
    ns = payload.get("neurosymbolic_upgraded", {})
    for k, min_val in NEUROSYMBOLIC_MIN_THRESHOLDS.items():
        val = ns.get(k)
        if val is None or val < min_val:
            failures.append(f"Neurosymbolic {k}={val} is below minimum {min_val}")
    for k, max_val in NEUROSYMBOLIC_MAX_THRESHOLDS.items():
        val = ns.get(k)
        if val is None or val > max_val:
            failures.append(f"Neurosymbolic {k}={val} exceeds maximum {max_val}")
    privacy = payload.get("privacy_audit", {})
    if not privacy.get("zero_leaks", False):
        failures.append(f"Privacy audit failed leak check: {privacy.get('leak_categories')}")
    if not privacy.get("mrna_preserved", False):
        failures.append("Privacy audit failed mRNA preservation check")
    return failures


def check_phi_leaks(path: Path) -> list[str]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    leaks: list[str] = []
    for name, pat in PHI_PATTERNS.items():
        if pat.search(text):
            leaks.append(f"Potential PHI leak ({name}) detected in {path}")
    return leaks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-json", type=Path, required=True)
    parser.add_argument("--export-jsonl", type=Path, default=Path("artifacts/overrides_eval.jsonl"))
    parser.add_argument("--neurosymbolic-json", type=Path, default=None)
    args = parser.parse_args()

    payload = json.loads(args.metrics_json.read_text(encoding="utf-8"))
    summary = payload.get("summary", payload)

    failures = check_metrics(summary) + check_phi_leaks(args.export_jsonl)
    if args.neurosymbolic_json is not None:
        ns_payload = json.loads(args.neurosymbolic_json.read_text(encoding="utf-8"))
        failures += check_neurosymbolic_metrics(ns_payload)

    if failures:
        for msg in failures:
            print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)

    print("PASS: All regression gates and PHI-leak checks passed.")


if __name__ == "__main__":
    main()
