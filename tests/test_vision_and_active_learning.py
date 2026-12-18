import json
from pathlib import Path

from src.agent.schemas import PatientProfile
from src.eval.active_learning_export import export_override_dataset
from src.service.store import CaseAuditStore
from src.vision.imaging_sidecar import detect_imaging_backends, inspect_imaging_artifact


def test_imaging_sidecar_non_authoritative(tmp_path: Path) -> None:
    sample_dcm = tmp_path / "chest_ct.dcm"
    sample_dcm.write_bytes(b"DICM_MOCK")

    backends = detect_imaging_backends()
    assert isinstance(backends, list)

    report = inspect_imaging_artifact(sample_dcm)
    assert report.modality == "DICOM"
    assert "does not override" in report.advisory_note.lower() or "without affecting" in report.advisory_note.lower()


def test_active_learning_override_jsonl_export(tmp_path: Path) -> None:
    db_path = tmp_path / "al.sqlite"
    store = CaseAuditStore(db_path)
    prof = PatientProfile(age=54, sex="FEMALE", setting="metastatic", biomarkers={"HER2": "+"})
    payload = {
        "assessments": [
            {
                "nct_id": "NCT00009999",
                "verdicts": [
                    {
                        "criterion_id": 2,
                        "kind": "INCLUSION",
                        "verdict": "UNKNOWN",
                        "evidence_quote": "HER2 IHC 3+",
                    }
                ],
            }
        ]
    }
    _cid, aid = store.save_audit_run("54yo woman HER2+", prof, payload, case_id="case_al_1")
    store.record_override(aid, "NCT00009999", 2, "MET", "Dr. Lee", "Verified IHC 3+")

    out_jsonl = tmp_path / "overrides.jsonl"
    count = export_override_dataset(db_path, out_jsonl)
    assert count == 1

    lines = out_jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["nct_id"] == "NCT00009999"
    assert row["model_verdict"] == "UNKNOWN"
    assert row["reviewed_verdict"] == "MET"
    assert row["evidence_quote"] == "HER2 IHC 3+"
