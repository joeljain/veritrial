"""Regression tests ensuring active-learning override exports redact direct PHI."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from scripts.check_regression_gate import check_phi_leaks
from src.eval.active_learning_export import export_override_dataset
from src.service.security import scan_phi_leaks


def test_export_override_dataset_redacts_phi_and_preserves_clinical_terms(tmp_path: Path) -> None:
    db_path = tmp_path / "overrides.sqlite"
    out_jsonl = tmp_path / "overrides.jsonl"

    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE cases (case_id TEXT PRIMARY KEY, query_text TEXT);
            CREATE TABLE audit_runs (audit_id TEXT PRIMARY KEY, case_id TEXT, payload_json TEXT);
            CREATE TABLE criterion_overrides (
                override_id TEXT PRIMARY KEY,
                audit_id TEXT,
                nct_id TEXT,
                criterion_id TEXT,
                verdict TEXT,
                overridden_by TEXT,
                override_note TEXT,
                created_at TEXT
            );
            """
        )
        payload = json.dumps(
            {
                "assessments": [
                    {
                        "nct_id": "NCT01234567",
                        "verdicts": [
                            {
                                "criterion_id": "inc-1",
                                "verdict": "UNKNOWN",
                                "evidence_quote": "HER2+ mRNA positive; contact jane@example.com or 555-123-4567",
                            }
                        ],
                    }
                ]
            }
        )
        conn.execute(
            "INSERT INTO cases VALUES (?, ?)",
            (
                "case-1",
                "Name: Jane Testcase\nDOB: 1972-04-15\nMRN: 987654\nEmail: jane@example.com\n"
                "Phone: (555) 123-4567\nSSN: 123-45-6789\nDiagnosis: HER2+ breast cancer, mRNA assay positive.",
            ),
        )
        conn.execute("INSERT INTO audit_runs VALUES (?, ?, ?)", ("audit-1", "case-1", payload))
        conn.execute(
            "INSERT INTO criterion_overrides VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "ov-1",
                "audit-1",
                "NCT01234567",
                "inc-1",
                "MET",
                "dr.smith@clinic.org",
                "Confirmed via phone 555-987-6543; HER2+ confirmed.",
                "2026-12-23T00:00:00Z",
            ),
        )
        conn.commit()
    finally:
        conn.close()

    count = export_override_dataset(db_path, out_jsonl)
    assert count == 1

    raw_export = out_jsonl.read_text(encoding="utf-8")
    assert check_phi_leaks(out_jsonl) == []
    assert scan_phi_leaks(raw_export) == []
    for forbidden in ("Jane Testcase", "jane@example.com", "dr.smith@clinic.org", "555-123-4567", "555-987-6543", "123-45-6789", "987654"):
        assert forbidden not in raw_export

    record = json.loads(raw_export.strip())
    assert "HER2+" in record["query_text"]
    assert "mRNA" in record["query_text"]
    assert "[REDACTED_EMAIL]" in record["overridden_by"]
