from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import src.service.api as api_mod
from src.agent.schemas import PatientProfile, TrialAssessment
from src.service.store import CaseAuditStore


def test_get_navigator_is_thread_safe_single_init(monkeypatch):
    calls = 0
    sentinel = object()

    def fake_from_artifacts():
        nonlocal calls
        time.sleep(0.05)
        calls += 1
        return sentinel

    monkeypatch.setattr(api_mod, "_NAVIGATOR", None)
    monkeypatch.setattr(api_mod.ClinicalTrialNavigator, "from_artifacts", staticmethod(fake_from_artifacts))

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: api_mod.get_navigator(), range(8)))

    assert calls == 1
    assert all(r is sentinel for r in results)


def test_store_replays_clinician_override_source_and_reason_on_results_and_assessments(tmp_path: Path):
    store = CaseAuditStore(tmp_path / "test_overrides.sqlite")
    profile = PatientProfile(age=54, sex="FEMALE", diagnosis="breast cancer")

    for key, payload in [
        (
            "results",
            {
                "results": [
                    {
                        "nct_id": "NCT00000001",
                        "assessment": {
                            "nct_id": "NCT00000001",
                            "verdicts": [
                                {
                                    "criterion_id": 0,
                                    "verdict": "UNKNOWN",
                                    "source": "NLI_MODEL",
                                    "reason": "Abstained",
                                }
                            ],
                        },
                    }
                ]
            },
        ),
        (
            "assessments",
            {
                "assessments": [
                    {
                        "nct_id": "NCT00000002",
                        "verdicts": [
                            {
                                "criterion_id": 1,
                                "verdict": "UNKNOWN",
                                "source": "RULE_ENGINE",
                                "reason": "Abstained",
                            }
                        ],
                    }
                ]
            },
        ),
    ]:
        nct_id = "NCT00000001" if key == "results" else "NCT00000002"
        crit_id = 0 if key == "results" else 1
        cid, aid = store.save_audit_run("54yo HER2+ mBC", profile, payload)
        store.record_override(
            audit_id=aid,
            nct_id=nct_id,
            criterion_id=crit_id,
            verdict="MET",
            overridden_by="Dr. Clinician",
            override_note="Verified against chart",
        )
        loaded = store.get_case(cid)
        assert loaded is not None
        latest = loaded["latest_audit"]
        if key == "results":
            v = latest["results"][0]["assessment"]["verdicts"][0]
        else:
            v = latest["assessments"][0]["verdicts"][0]
        assert v["verdict"] == "MET"
        assert v["source"] == "CLINICIAN_OVERRIDE"
        assert v["reason"] == "Override by Dr. Clinician: Verified against chart"
        assert v["overridden_by"] == "Dr. Clinician"
        assert v["override_note"] == "Verified against chart"
