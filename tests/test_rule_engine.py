"""Regression tests for the neurosymbolic clinical eligibility rule engine."""

from __future__ import annotations

from src.agent.local_parser import parse_patient_deterministic
from src.eligibility.rule_engine import evaluate_criterion_rule, extract_clinical_facts

SYNTHETIC_NOTE = """
Clinical Summary
54-year-old woman, postmenopausal, with metastatic HER2-positive, ER-negative, PR-negative breast cancer.
Metastatic sites: liver and bone. Brain MRI on 2026-09-20 showed no brain metastases.
Treatment History
One prior line of systemic therapy for metastatic disease: trastuzumab, pertuzumab and docetaxel from January 2025 to August 2026.
Disease progression documented in September 2026.
No prior CDK4/6 inhibitor, no prior immunotherapy, no prior antibody-drug conjugate.
Performance Status
ECOG performance status 1 at the visit on 2026-10-02.
Laboratory Results (2026-10-02)
Hemoglobin 11.8 g/dL
Absolute neutrophil count 3.1 x 10^9/L
Platelets 210 x 10^9/L
Creatinine 0.9 mg/dL
Total bilirubin 0.7 mg/dL
Other History
Hypertension, controlled on medication. Mother had ovarian cancer.
No known autoimmune disease. No history of heart failure. Echocardiogram not on file.
"""


def test_local_parser_respects_negated_comorbidities_and_word_lines() -> None:
    profile = parse_patient_deterministic(SYNTHETIC_NOTE)
    assert profile.age == 54
    assert profile.sex == "FEMALE"
    assert profile.ecog == 1
    assert profile.prior_lines == 1
    assert "hypertension" in profile.comorbidities
    assert "heart failure" not in profile.comorbidities
    assert "brain metastases" not in profile.comorbidities


def test_rule_engine_resolves_audit_report_bugs() -> None:
    facts = extract_clinical_facts(SYNTHETIC_NOTE)
    assert facts.markers["hr"] == {"neg"}
    assert facts.markers["her2"] == {"pos"}
    assert facts.labs["hemoglobin_g_dl"] == 11.8
    assert facts.labs["anc_per_ul"] == 3100.0
    assert facts.labs["platelets_per_ul"] == 210000.0
    assert "brain" in facts.negated_sites
    assert {"liver", "bone"} <= facts.affirmed_sites
    assert {"cdk4/6", "adc", "immunotherapy"} <= facts.negated_therapies
    assert "heart_failure" in facts.negated_comorbidities

    cases = [
        # Previously false METs
        ("inclusion", "Is HR-positive (positive for estrogen receptor or progesterone receptor >=10% of tumor cell nuclei are immunoreactive) in the metastatic setting.", "NOT_MET"),
        ("inclusion", "Patient did not receive any therapy in the metastatic setting.", "NOT_MET"),
        ("exclusion", "Prior exposure to antibody-drug conjugate or CDK4/6 inhibitors (in metastatic setting).", "NOT_MET"),
        ("inclusion", "Patients with HER2+ metastatic breast cancer with at least one progressive or new brain metastasis measuring >5mm", "NOT_MET"),
        ("exclusion", "Metastatic disease confined exclusively to the liver on imaging.", "NOT_MET"),
        ("inclusion", "Availability of an archived metastatic tumor sample (FFPE) for exploratory research.", "UNKNOWN"),
        ("inclusion", "a metastatic relapse during or within 1 year after termination of the adjuvant endocrine therapy (AI resistant), or", "UNKNOWN"),
        ("inclusion", "a metastatic relapse more than one year of completing adjuvant AI or a de-novo metastatic breast cancer (AI sensitive/naive).", "UNKNOWN"),
        # Previously missed NOT_MET / MET
        ("inclusion", "Is HER2 low (HER2 1+, or 2+ and in situ hybridization (ISH) negative) or HER2 ultra low", "NOT_MET"),
        ("inclusion", "Diagnosis of DCIS or stage I, II, or III breast cancer", "NOT_MET"),
        ("inclusion", "Age >= 18 years at the time of informed consent", "MET"),
        ("inclusion", "Patient is >=18 years of age.", "MET"),
        ("inclusion", "ECOG PS 0-2", "MET"),
        ("inclusion", "Patient has an Eastern Cooperative Oncology Group (ECOG) Performance Status <=1", "MET"),
        ("inclusion", "Absolute neutrophil count >=1,500/µL", "MET"),
        ("inclusion", "Hemoglobin >=11.0 g/dL", "MET"),
        ("inclusion", "Platelet count >=100,000/µL", "MET"),
        ("inclusion", "Platelets >=100 x 109/L", "MET"),
        ("inclusion", "At least 1 prior standard of care therapy for metastatic disease", "MET"),
        ("exclusion", "Previous systemic treatment for metastatic breast cancer, including endocrine therapy, targeted therapy, or anticancer chemotherapy including antibody-drug conjugates (ADCs).", "MET"),
        ("exclusion", "History of congestive heart failure (any NYHA class)", "NOT_MET"),
        ("exclusion", "Pregnant or lactating", "NOT_MET"),
        # Disciplined abstention on ULN / undocumented / compound safety checks
        ("inclusion", "Serum creatinine <=1.5x upper limit of normal (ULN) or eGFR >=60 mL/min/1.73m2", "UNKNOWN"),
        ("inclusion", "Total bilirubin <=1.5x ULN", "UNKNOWN"),
        ("inclusion", "Left ventricular ejection fraction (LVEF) >=50% within 28 days prior to enrolment.", "UNKNOWN"),
        ("exclusion", "Prolonged Qtc (QTcF>450), CHF or uncontrolled HTN", "UNKNOWN"),
    ]

    for kind, text, expected in cases:
        dec = evaluate_criterion_rule(facts, kind, text)
        assert dec is not None, f"Expected deterministic rule decision for: {text}"
        assert dec.verdict == expected, f"Got {dec.verdict} ({dec.rule_id}) expected {expected} for: {text}"
