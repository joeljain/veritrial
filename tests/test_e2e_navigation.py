import json
import sqlite3
from pathlib import Path

from src.agent.schemas import PatientProfile
from src.eval.active_learning_export import export_override_dataset
from src.service.enrichment import (
    apply_pipeline_filters,
    attach_shap_contributions,
    guard_assessment_verdicts,
)
from src.service.store import CaseAuditStore


def test_e2e_intake_filter_shap_abstention_override_and_export(tmp_path: Path) -> None:
    db_path = tmp_path / "e2e_navigator.sqlite"
    store = CaseAuditStore(db_path)

    # 1. Profile + candidate trials intake & metadata filtering
    profile = PatientProfile(
        age=54,
        sex="FEMALE",
        diagnosis="Metastatic Breast Cancer",
        stage="Stage IV",
        setting="metastatic",
        ecog=1,
        biomarkers={"HER2": "+"},
        prior_lines=1,
    )
    candidate_trials = [
        {
            "nct_id": "NCT01010101",
            "title": "Targeted HER2+ Metastatic Study",
            "min_age_years": 18,
            "max_age_years": 75,
            "sex": "FEMALE",
            "phase": "PHASE2",
            "overall_status": "RECRUITING",
            "score": 0.91,
            "bm25_score": 0.82,
            "dense_score": 0.89,
            "assessment": {
                "nct_id": "NCT01010101",
                "status": "PARTIAL_MATCH",
                "verdicts": [
                    {
                        "criterion_id": 1,
                        "kind": "INCLUSION",
                        "verdict": "MET",
                        "confidence": 0.55,
                        "evidence_quote": "HER2 IHC 3+ documented in pathology report",
                    },
                    {
                        "criterion_id": 2,
                        "kind": "INCLUSION",
                        "verdict": "UNKNOWN",
                        "confidence": 0.40,
                        "evidence_quote": "",
                    },
                ],
            },
        },
        {
            "nct_id": "NCT02020202",
            "title": "Pediatric Male-Only Trial",
            "min_age_years": 5,
            "max_age_years": 16,
            "sex": "MALE",
            "phase": "PHASE1",
            "overall_status": "RECRUITING",
            "score": 0.40,
            "bm25_score": 0.30,
            "dense_score": 0.35,
        },
    ]

    filtered = apply_pipeline_filters(candidate_trials, profile.model_dump())
    assert [t["nct_id"] for t in filtered] == ["NCT01010101"]

    # 2. SHAP feature attributions + calibrated selective abstention
    enriched = attach_shap_contributions(filtered)
    assert "shap_contributions" in enriched[0]
    assert set(enriched[0]["shap_contributions"].keys()) == {"score", "bm25_score", "dense_score"}

    guarded_assessment = guard_assessment_verdicts(enriched[0]["assessment"])
    # Low-confidence MET (0.55 < 0.70) abstains to UNKNOWN; missing-quote UNKNOWN stays UNKNOWN
    assert guarded_assessment["verdicts"][0]["verdict"] == "UNKNOWN"
    assert guarded_assessment["verdicts"][0]["abstained"] is True
    assert guarded_assessment["verdicts"][1]["verdict"] == "UNKNOWN"

    enriched[0]["assessment"] = guarded_assessment

    # 3. Persist audit run, record clinician override, and export active-learning JSONL
    payload = {"assessments": [guarded_assessment], "results": enriched}
    case_id, audit_id = store.save_audit_run(
        "54yo woman with metastatic HER2+ breast cancer, ECOG 1",
        profile,
        payload,
        case_id="case_e2e_001",
    )
    assert case_id == "case_e2e_001"

    store.record_override(
        audit_id=audit_id,
        nct_id="NCT01010101",
        criterion_id=1,
        verdict="MET",
        overridden_by="Dr. Reviewer",
        override_note="Confirmed HER2 IHC 3+ and ECOG 1 in source chart",
    )

    conn = sqlite3.connect(db_path)
    try:
        overrides = conn.execute(
            "SELECT verdict, overridden_by FROM criterion_overrides WHERE audit_id = ?",
            (audit_id,),
        ).fetchall()
    finally:
        conn.close()
    assert len(overrides) == 1
    assert overrides[0] == ("MET", "Dr. Reviewer")

    jsonl_path = tmp_path / "e2e_overrides.jsonl"
    exported = export_override_dataset(db_path, jsonl_path)
    assert exported == 1
    row = json.loads(jsonl_path.read_text(encoding="utf-8").strip())
    assert row["nct_id"] == "NCT01010101"
    assert row["reviewed_verdict"] == "MET"
    assert row["evidence_quote"] == "HER2 IHC 3+ documented in pathology report"
