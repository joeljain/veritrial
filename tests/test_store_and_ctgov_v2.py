from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from src.agent.schemas import PatientProfile
from src.ingestion.ctgov_v2 import normalize_ctgov_study, sync_trials_incremental
from src.service.api import app
from src.service.store import CaseAuditStore


def test_normalize_ctgov_study_extracts_fields():
    sample = {
        "protocolSection": {
            "identificationModule": {"nctId": "NCT99999999", "briefTitle": "HER2 Study"},
            "statusModule": {"overallStatus": "RECRUITING"},
            "designModule": {"phases": ["PHASE2"]},
            "eligibilityModule": {
                "sex": "FEMALE",
                "minimumAge": "18 Years",
                "maximumAge": "75 Years",
                "eligibilityCriteria": "Inclusion Criteria:\n- HER2 positive",
            },
            "conditionsModule": {"conditions": ["Breast Neoplasms"]},
            "armsInterventionsModule": {"interventions": [{"name": "Trastuzumab"}]},
            "contactsLocationsModule": {"locations": [{"city": "Boston", "country": "United States"}]},
        }
    }
    rec = normalize_ctgov_study(sample)
    assert rec.nct_id == "NCT99999999"
    assert rec.min_age_years == 18
    assert rec.max_age_years == 75
    assert rec.conditions == ["Breast Neoplasms"]


def test_sync_trials_incremental_with_mock_session(tmp_path: Path):
    mock_sess = MagicMock()
    ver_resp = MagicMock()
    ver_resp.json.return_value = {"dataVersion": "2026-12-01", "apiVersion": "2.0.0"}

    studies_resp = MagicMock()
    studies_resp.json.return_value = {
        "nextPageToken": "tok_2",
        "studies": [
            {
                "protocolSection": {
                    "identificationModule": {"nctId": "NCT12345678", "briefTitle": "Trial A"},
                    "statusModule": {"overallStatus": "RECRUITING"},
                }
            }
        ],
    }

    def fake_get(url: str, params=None, timeout=20.0):
        return ver_resp if url.endswith("/version") else studies_resp

    mock_sess.get.side_effect = fake_get
    out_file = tmp_path / "snap.jsonl"
    ckpt_file = tmp_path / "ckpt.json"

    recs, ckpt = sync_trials_incremental(
        query_term="breast cancer",
        out_jsonl=out_file,
        checkpoint_path=ckpt_file,
        page_size=10,
        max_pages=1,
        session=mock_sess,
    )
    assert len(recs) == 1
    assert ckpt.data_version == "2026-12-01"
    assert ckpt.page_token == "tok_2"
    assert out_file.exists()


def test_store_save_override_and_api_report(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "test.sqlite"
    monkeypatch.setenv("CTN_DB_PATH", str(db_file))
    import src.service.api as api_mod

    api_mod._STORE = None

    store = CaseAuditStore(db_file)
    prof = PatientProfile(age=54, sex="FEMALE", setting="metastatic", biomarkers={"HER2": "+"})
    payload = {
        "profile": prof.model_dump(),
        "trials": [{"nct_id": "NCT00000001"}],
        "assessments": [
            {
                "nct_id": "NCT00000001",
                "status": "POSSIBLE",
                "verdicts": [
                    {
                        "criterion_id": 1,
                        "kind": "inclusion",
                        "verdict": "UNKNOWN",
                        "evidence_quote": "HER2 positive",
                        "reason": "Low confidence",
                        "confidence": 0.5,
                    }
                ],
                "missing_evidence": [],
            }
        ],
        "timings_ms": {"total": 12.5},
    }
    cid, aid = store.save_audit_run("54yo female HER2+", prof, payload)
    store.record_override(aid, "NCT00000001", 1, "MET", "Dr. Reviewer", "Confirmed on pathology")

    client = TestClient(app)
    resp_json = client.get(f"/api/v1/cases/{cid}/report?format=json")
    assert resp_json.status_code == 200
    body = resp_json.json()
    assert body["latest_audit"]["assessments"][0]["verdicts"][0]["verdict"] == "MET"

    resp_csv = client.get(f"/api/v1/cases/{cid}/report?format=csv")
    assert resp_csv.status_code == 200
    assert "text/csv" in resp_csv.headers["content-type"]
