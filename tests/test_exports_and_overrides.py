import csv
import io
import json
from src.reports.exporter import export_csv_report, export_json_report, export_pdf_report


def _sample_record():
    return {
        "case_id": "case_test_001",
        "latest_audit_id": "audit_test_999",
        "latest_audit": {
            "case_id": "case_test_001",
            "audit_id": None,
            "assessments": [
                {
                    "nct_id": "NCT05304962",
                    "verdicts": [
                        {
                            "criterion_id": "1",
                            "kind": "inclusion",
                            "verdict": "UNKNOWN",
                            "confidence": 0.99,
                            "evidence_quote": "ECOG \u2264 1",
                        }
                    ],
                }
            ],
        },
        "overrides": [
            {
                "nct_id": "NCT05304962",
                "criterion_id": "1",
                "verdict": "MET",
                "overridden_by": "Dr. Clinician",
                "override_note": "Verified against chart",
                "created_at": "2026-12-18T05:00:00+00:00",
            }
        ],
    }


def test_json_export_ascii_and_metadata():
    raw = export_json_report(_sample_record())
    assert not any(ord(ch) > 127 for ch in raw), "Wire JSON must be ASCII-safe"
    payload = json.loads(raw)
    latest = payload.get("latest_audit") or {}
    assert payload.get("case_id") == "case_test_001"
    assert latest.get("case_id") == "case_test_001"
    assert latest.get("audit_id") == "audit_test_999"


def test_csv_export_schema_and_override():
    csv_text = export_csv_report(_sample_record())
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 1
    assert "override_note" in rows[0]
    assert rows[0]["verdict"] == "MET"
    assert rows[0]["overridden_by"] == "Dr. Clinician"
    assert rows[0]["override_note"] == "Verified against chart"


def test_pdf_export_valid_header():
    pdf_bytes = export_pdf_report(_sample_record())
    assert isinstance(pdf_bytes, (bytes, bytearray))
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 500
