"""End-to-end golden regression suite covering privacy, neurosymbolic rules, ranking, SHAP, and PDF exports."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.agent.local_parser import parse_patient_deterministic
from src.eligibility.rule_engine import evaluate_criterion_rule, extract_clinical_facts
from src.reports.exporter import export_csv_report, export_json_report, export_pdf_report
from src.retrieval.bm25_search import BM25Searcher
from src.service.pipeline import (
    LTR_MODEL_FILE,
    ClinicalTrialNavigator,
    _load_ltr_booster,
    make_calibrated_criterion_evaluator,
)
from src.service.security import redact_phi_with_manifest, scan_phi_leaks

GOLDEN_SYNTHETIC_NOTE = (
    "Patient Identifiers Name: Jane Testcase Date of birth: 1971-03-04 "
    "MRN: 882190 Phone: 555-0100 Email: jane.testcase@example.com "
    "Address: 12 Example Street, Testville\n"
    "Clinical Summary\n"
    "54-year-old woman, postmenopausal, with metastatic HER2-positive, ER-negative, PR-negative breast cancer.\n"
    "Metastatic sites: liver and bone. Brain MRI on 2026-09-20 showed no brain metastases.\n"
    "Treatment History\n"
    "One prior line of systemic therapy for metastatic disease: trastuzumab, pertuzumab and docetaxel from January 2025 to August 2026.\n"
    "Disease progression documented in September 2026.\n"
    "No prior CDK4/6 inhibitor, no prior immunotherapy, no prior antibody-drug conjugate.\n"
    "Performance Status\n"
    "ECOG performance status 1 at the visit on 2026-10-02.\n"
    "Laboratory Results (2026-10-02)\n"
    "Hemoglobin 11.8 g/dL\n"
    "Absolute neutrophil count 3.1 x 10^9/L\n"
    "Platelets 210 x 10^9/L\n"
    "Creatinine 0.9 mg/dL\n"
    "Total bilirubin 0.7 mg/dL\n"
    "Other History\n"
    "Hypertension, controlled on medication. Mother had ovarian cancer.\n"
    "No known autoimmune disease. No history of heart failure. Echocardiogram not on file.\n"
)


def test_golden_end_to_end_ranking_adjudication_shap_and_reports() -> None:
    trials = pd.DataFrame(
        [
            {
                "nct_id": "NCT07825454",
                "title": "Pilot Study of Hydroxychloroquine for the Treatment of AIMSS",
                "conditions": "Breast Cancer",
                "summary": "Supportive-care pilot study for early-stage breast cancer AIMSS pain.",
                "status": "RECRUITING",
                "phases": "PHASE2",
                "sex": "FEMALE",
                "min_age_years": 18.0,
                "max_age_years": 85.0,
                "criteria_text": (
                    "Inclusion Criteria: Age >= 18 years. Diagnosis of DCIS or stage I, II, or III breast cancer. "
                    "Currently receiving adjuvant aromatase inhibitor therapy (anastrozole, letrozole or exemestane) for >=4 weeks prior to enrollment. "
                    "ECOG PS 0-2. Absolute neutrophil count >=1,500/µL. Hemoglobin >=11.0 g/dL. Platelet count >=100,000/µL. "
                    "Exclusion Criteria: History of congestive heart failure (any NYHA class). Pregnant or lactating."
                ),
            },
            {
                "nct_id": "NCT06680596",
                "title": "Detecting Tumor DNA in HR+/HER2-low Metastatic Breast Cancer",
                "conditions": "Metastatic Breast Cancer",
                "summary": "First-line CDK4/6i and T-DXd screening study.",
                "status": "RECRUITING",
                "phases": "PHASE2",
                "sex": "ALL",
                "min_age_years": 18.0,
                "max_age_years": 85.0,
                "criteria_text": (
                    "Inclusion Criteria: Is HR-positive in the metastatic setting. "
                    "Is HER2 low or HER2 ultra low. Patient did not receive any therapy in the metastatic setting. "
                    "Availability of an archived metastatic tumor sample (FFPE) for exploratory research. "
                    "Left ventricular ejection fraction (LVEF) >=50% within 28 days prior to enrolment. "
                    "Exclusion Criteria: Prior exposure to antibody-drug conjugate or CDK4/6 inhibitors (in metastatic setting). "
                    "Receipt of live, attenuated vaccine (mRNA and replication deficient adenoviral vaccines are not considered attenuated live vaccines)."
                ),
            },
            {
                "nct_id": "NCT07182721",
                "title": "SKB264 Plus Inetetamab in HER2-Positive Metastatic Breast Cancer",
                "conditions": "HER2-Positive Metastatic Breast Cancer",
                "summary": "Phase 2 trial for pretreated HER2-positive metastatic breast cancer.",
                "status": "RECRUITING",
                "phases": "PHASE2",
                "sex": "FEMALE",
                "min_age_years": 18.0,
                "max_age_years": 80.0,
                "criteria_text": (
                    "Inclusion Criteria: Age >= 18 years at the time of consent. "
                    "Histologically confirmed HER2-positive metastatic breast cancer. "
                    "At least 1 prior standard of care therapy for metastatic disease. "
                    "ECOG performance status 0-2. Absolute neutrophil count >=1,500/µL. "
                    "Hemoglobin >=11.0 g/dL. Platelets >=100,000/µL. "
                    "Serum creatinine <=1.5x upper limit of normal (ULN). "
                    "Exclusion Criteria: Pregnant or breastfeeding. "
                    "Receipt of live, attenuated vaccine (mRNA vaccines are allowed)."
                ),
            },
        ]
    )
    criteria = pd.DataFrame(
        [
            {"nct_id": "NCT07825454", "criterion_id": 0, "kind": "inclusion", "text": "Age >= 18 years."},
            {"nct_id": "NCT07825454", "criterion_id": 1, "kind": "inclusion", "text": "Diagnosis of DCIS or stage I, II, or III breast cancer."},
            {"nct_id": "NCT07825454", "criterion_id": 2, "kind": "exclusion", "text": "History of congestive heart failure (any NYHA class)."},
            {"nct_id": "NCT06680596", "criterion_id": 0, "kind": "inclusion", "text": "Is HR-positive in the metastatic setting."},
            {"nct_id": "NCT06680596", "criterion_id": 1, "kind": "inclusion", "text": "Is HER2 low or HER2 ultra low."},
            {"nct_id": "NCT06680596", "criterion_id": 2, "kind": "inclusion", "text": "Patient did not receive any therapy in the metastatic setting."},
            {"nct_id": "NCT06680596", "criterion_id": 3, "kind": "inclusion", "text": "Availability of an archived metastatic tumor sample (FFPE) for exploratory research."},
            {"nct_id": "NCT06680596", "criterion_id": 4, "kind": "exclusion", "text": "Prior exposure to antibody-drug conjugate or CDK4/6 inhibitors (in metastatic setting)."},
            {"nct_id": "NCT06680596", "criterion_id": 5, "kind": "exclusion", "text": "Receipt of live, attenuated vaccine (mRNA and replication deficient adenoviral vaccines are not considered attenuated live vaccines)."},
            {"nct_id": "NCT07182721", "criterion_id": 0, "kind": "inclusion", "text": "Age >= 18 years at the time of consent."},
            {"nct_id": "NCT07182721", "criterion_id": 1, "kind": "inclusion", "text": "At least 1 prior standard of care therapy for metastatic disease."},
            {"nct_id": "NCT07182721", "criterion_id": 2, "kind": "inclusion", "text": "ECOG performance status 0-2."},
            {"nct_id": "NCT07182721", "criterion_id": 3, "kind": "inclusion", "text": "Absolute neutrophil count >=1,500/µL."},
            {"nct_id": "NCT07182721", "criterion_id": 4, "kind": "inclusion", "text": "Serum creatinine <=1.5x upper limit of normal (ULN)."},
            {"nct_id": "NCT07182721", "criterion_id": 5, "kind": "exclusion", "text": "Receipt of live, attenuated vaccine (mRNA vaccines are allowed)."},
        ]
    )

    crit_eval, _ = make_calibrated_criterion_evaluator(encoder=None, ckpt_path=Path("nonexistent.pt"))
    nav = ClinicalTrialNavigator(
        trials=trials,
        criteria=criteria,
        bm25=BM25Searcher(trials),
        dense=None,
        scorer=lambda pairs: [0.50 for _ in pairs],
        criterion_eval=crit_eval,
        artifacts_loaded={"dense_index": False, "reranker_finetuned": False},
        ltr_model=_load_ltr_booster(LTR_MODEL_FILE),
    )

    res = nav.navigate(GOLDEN_SYNTHETIC_NOTE, top_k=3, audit_top=3)

    # 1. Compatible HER2+ metastatic trial must rank #1 ahead of HR+/HER2-low and AIMSS trials
    assert res.results[0].nct_id == "NCT07182721"
    assert res.results[0].shap_contributions
    assert res.results[0].assessment is not None
    assert res.results[0].assessment.status == "POSSIBLE"

    # 2. Verify neurosymbolic verdicts on incompatible trials
    by_nct = {m.nct_id: m for m in res.results}
    assert by_nct["NCT07825454"].assessment is not None
    assert by_nct["NCT07825454"].assessment.status == "INELIGIBLE"
    assert by_nct["NCT06680596"].assessment is not None
    assert by_nct["NCT06680596"].assessment.status == "INELIGIBLE"
    nct_v = {v.criterion_id: v for v in by_nct["NCT06680596"].assessment.verdicts}
    assert nct_v[0].verdict == "NOT_MET" and nct_v[0].decision_source == "RULE_ENGINE"
    assert nct_v[1].verdict == "NOT_MET"
    assert nct_v[2].verdict == "NOT_MET"
    assert nct_v[3].verdict == "UNKNOWN"
    assert nct_v[4].verdict == "NOT_MET"

    # 3. Export JSON, CSV, and PDF and assert zero PHI leaks + mRNA preservation + polarity grouping
    case_record = {
        "case_id": "case_golden_01",
        "query_text": GOLDEN_SYNTHETIC_NOTE,
        "latest_audit": {
            "assessments": [m.assessment.model_dump() for m in res.results if m.assessment]
        },
        "overrides": [
            {
                "nct_id": "NCT07182721",
                "criterion_id": 4,
                "verdict": "MET",
                "overridden_by": "Dr. Clinician",
                "override_note": "Institutional ULN 1.2 mg/dL verified",
                "created_at": "2026-12-20T00:00:00Z",
            }
        ],
    }

    js_str = export_json_report(case_record)
    js_obj = json.loads(js_str)
    assert js_obj["deidentification"]["leak_categories"] == []
    for leaked in ("Jane Testcase", "1971-03-04", "882190", "555-0100", "jane.testcase@example.com", "12 Example Street"):
        assert leaked not in js_str
    assert "mRNA" in js_str

    csv_str = export_csv_report(case_record)
    assert "mRNA" in csv_str
    assert "RULE_ENGINE" in csv_str

    pdf_bytes = export_pdf_report(case_record)
    assert pdf_bytes.startswith(b"%PDF-1.4")
    # Reconstruct rendered PDF text across wrapped Tj lines so column-96 wraps do not break assertions
    import re
    raw_pdf_text = pdf_bytes.decode("cp1252", errors="replace")
    rendered_text = " ".join(
        m.replace("\\(", "(").replace("\\)", ")").replace("\\\\", "\\")
        for m in re.findall(r"\((.*?)\) Tj", raw_pdf_text)
    )
    rendered_text = " ".join(rendered_text.split())
    assert "VeriTrial - Eligibility Audit Report" in rendered_text
    assert "Leak check: PASS" in rendered_text
    assert "[INCLUSION]" in rendered_text
    assert "[EXCLUSION]" in rendered_text
    assert "mRNA" in rendered_text
    assert "Jane Testcase" not in rendered_text
    assert "1971-03-04" not in rendered_text
    assert "555-0100" not in rendered_text
    assert "12 Example Street" not in rendered_text
    assert "OVERRIDE by Dr. Clinician - Institutional ULN 1.2 mg/dL verified" in rendered_text


def test_golden_opposite_polarity_and_privacy_invariants() -> None:
    failing_note = (
        "16-year-old male with ECOG performance status 3. "
        "Hemoglobin 8.5 g/dL, ANC 0.9 x 10^9/L, Platelets 80 x 10^9/L. "
        "Zero prior lines of therapy; received prior palbociclib."
    )
    profile = parse_patient_deterministic(failing_note)
    assert profile.age == 16 and profile.sex == "MALE" and profile.ecog == 3

    facts = extract_clinical_facts(failing_note)
    assert evaluate_criterion_rule(facts, "inclusion", "Age >= 18 years").verdict == "NOT_MET"
    assert evaluate_criterion_rule(facts, "inclusion", "ECOG PS 0-2").verdict == "NOT_MET"
    assert evaluate_criterion_rule(facts, "inclusion", "Hemoglobin >=11.0 g/dL").verdict == "NOT_MET"
    assert evaluate_criterion_rule(facts, "inclusion", "Absolute neutrophil count >=1,500/µL").verdict == "NOT_MET"
    assert evaluate_criterion_rule(facts, "inclusion", "Platelet count >=100,000/µL").verdict == "NOT_MET"
    assert evaluate_criterion_rule(facts, "exclusion", "Prior exposure to CDK4/6 inhibitors").verdict == "MET"
    assert evaluate_criterion_rule(facts, "exclusion", "Pregnant or lactating").verdict == "NOT_MET"

    redacted, counts = redact_phi_with_manifest(GOLDEN_SYNTHETIC_NOTE)
    assert scan_phi_leaks(redacted) == []
    assert sum(counts.values()) >= 6
