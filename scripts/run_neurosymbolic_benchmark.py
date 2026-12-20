"""Before-vs-after benchmark: Neural NLI-only vs Neurosymbolic Rule Engine + Calibrated NLI."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import mlflow
import numpy as np
import torch

from src.eligibility.rule_engine import evaluate_criterion_rule, extract_clinical_facts
from src.models.calibration import apply_abstention, softmax_np
from src.models.train_eligibility import (
    LABELS,
    CriterionEntailmentNet,
    pair_interaction_features,
)
from src.retrieval.dense import make_encoder
from src.service.pipeline import ELIGIBILITY_CKPT, _encode_batch
from src.service.security import redact_phi_with_manifest, scan_phi_leaks

OUT_PATH = Path("artifacts/neurosymbolic_benchmark.json")
LABEL_TO_ID = {name: i for i, name in enumerate(LABELS)}

PATIENT_MET_HER2 = """
Patient Identifiers Name: Jane Testcase Date of birth: 1971-03-04 MRN: 882190
Phone: 555-0100 Email: jane.testcase@example.com Address: 12 Example Street, Testville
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

PATIENT_FAILING_THRESHOLDS = """
38-year-old woman with stage II ER-positive, PR-positive, HER2-negative breast cancer.
Zero prior lines of systemic therapy for metastatic disease; received prior palbociclib in the adjuvant setting.
ECOG performance status 3.
Laboratory Results: Hemoglobin 8.5 g/dL, Absolute neutrophil count 0.9 x 10^9/L, Platelets 80 x 10^9/L.
"""

PATIENT_PEDIATRIC_MALE = """
16-year-old male with newly diagnosed sarcoma. ECOG performance status 0.
"""


@dataclass(frozen=True)
class GoldItem:
    case_id: str
    patient_note: str
    kind: str
    criterion_text: str
    gold_verdict: str
    slice_name: str


GOLD_DATASET: list[GoldItem] = [
    # --- Negation & Contradiction Slice (case_42ed3613e7 failure modes) ---
    GoldItem("case_her2", PATIENT_MET_HER2, "inclusion", "Is HR-positive (positive for estrogen receptor or progesterone receptor >=10% of tumor cell nuclei are immunoreactive) in the metastatic setting.", "NOT_MET", "negation"),
    GoldItem("case_her2", PATIENT_MET_HER2, "inclusion", "Is HER2 low (HER2 1+, or 2+ and in situ hybridization (ISH) negative) or HER2 ultra low", "NOT_MET", "negation"),
    GoldItem("case_her2", PATIENT_MET_HER2, "inclusion", "Patient did not receive any therapy in the metastatic setting.", "NOT_MET", "negation"),
    GoldItem("case_her2", PATIENT_MET_HER2, "inclusion", "Patient is eligible for a first-line treatment with a marketed CDK4/6 inhibitor (palbociclib, ribociclib, or abemaciclib).", "NOT_MET", "negation"),
    GoldItem("case_her2", PATIENT_MET_HER2, "exclusion", "Prior exposure to antibody-drug conjugate or CDK4/6 inhibitors (in metastatic setting).", "NOT_MET", "negation"),
    GoldItem("case_her2", PATIENT_MET_HER2, "inclusion", "Patients with HER2+ metastatic breast cancer with at least one progressive or new brain metastasis measuring >5mm", "NOT_MET", "negation"),
    GoldItem("case_her2", PATIENT_MET_HER2, "exclusion", "Metastatic disease confined exclusively to the liver on imaging.", "NOT_MET", "negation"),
    GoldItem("case_her2", PATIENT_MET_HER2, "exclusion", "History of congestive heart failure (any NYHA class)", "NOT_MET", "negation"),
    GoldItem("case_her2", PATIENT_MET_HER2, "exclusion", "History of symptomatic congestive heart failure (New York Heart Association Class II to IV)", "NOT_MET", "negation"),
    GoldItem("case_her2", PATIENT_MET_HER2, "exclusion", "Pregnant or lactating", "NOT_MET", "negation"),
    GoldItem("case_her2", PATIENT_MET_HER2, "inclusion", "Diagnosis of DCIS or stage I, II, or III breast cancer", "NOT_MET", "stage"),
    GoldItem("case_her2", PATIENT_MET_HER2, "inclusion", "Currently receiving adjuvant aromatase inhibitor therapy (anastrozole, letrozole or exemestane) for >=4 weeks prior to enrollment", "NOT_MET", "therapy"),
    GoldItem("case_her2", PATIENT_MET_HER2, "inclusion", "Histologically confirmed invasive breast cancer that is ER-positive and HER2-negative by immunohistochemistry.", "NOT_MET", "biomarker"),
    # --- Explicit Clinical Facts & Unit-Normalized Labs ---
    GoldItem("case_her2", PATIENT_MET_HER2, "inclusion", "Age >= 18 years at the time of informed consent", "MET", "numeric"),
    GoldItem("case_her2", PATIENT_MET_HER2, "inclusion", "Patient is >=18 years of age.", "MET", "numeric"),
    GoldItem("case_her2", PATIENT_MET_HER2, "inclusion", "Male or female participants aged 19 years or older, regardless of race or ethnicity.", "MET", "numeric"),
    GoldItem("case_her2", PATIENT_MET_HER2, "inclusion", "ECOG PS 0-2", "MET", "numeric"),
    GoldItem("case_her2", PATIENT_MET_HER2, "inclusion", "Patient has an Eastern Cooperative Oncology Group (ECOG) Performance Status <=1", "MET", "numeric"),
    GoldItem("case_her2", PATIENT_MET_HER2, "inclusion", "Absolute neutrophil count >=1,500/µL", "MET", "labs"),
    GoldItem("case_her2", PATIENT_MET_HER2, "inclusion", "Absolute neutrophil count (ANC) >= 1.0 x 10^9/L", "MET", "labs"),
    GoldItem("case_her2", PATIENT_MET_HER2, "inclusion", "Hemoglobin >=11.0 g/dL", "MET", "labs"),
    GoldItem("case_her2", PATIENT_MET_HER2, "inclusion", "haemoglobin >=9.0 g/dl", "MET", "labs"),
    GoldItem("case_her2", PATIENT_MET_HER2, "inclusion", "Platelet count >=100,000/µL", "MET", "labs"),
    GoldItem("case_her2", PATIENT_MET_HER2, "inclusion", "Platelets >= 100 x 10^9/L", "MET", "labs"),
    GoldItem("case_her2", PATIENT_MET_HER2, "inclusion", "At least 1 prior standard of care therapy for metastatic disease", "MET", "therapy"),
    GoldItem("case_her2", PATIENT_MET_HER2, "exclusion", "Previous systemic treatment for metastatic breast cancer, including endocrine therapy, targeted therapy, or anticancer chemotherapy including antibody-drug conjugates (ADCs).", "MET", "exclusion"),
    # --- Disciplined Abstention Slice (Undocumented / ULN / Operational) ---
    GoldItem("case_her2", PATIENT_MET_HER2, "inclusion", "Availability of an archived metastatic tumor sample (FFPE) for exploratory research.", "UNKNOWN", "abstention"),
    GoldItem("case_her2", PATIENT_MET_HER2, "inclusion", "a metastatic relapse during or within 1 year after termination of the adjuvant endocrine therapy (AI resistant), or", "UNKNOWN", "abstention"),
    GoldItem("case_her2", PATIENT_MET_HER2, "inclusion", "a metastatic relapse more than one year of completing adjuvant AI or a de-novo metastatic breast cancer (AI sensitive/naive).", "UNKNOWN", "abstention"),
    GoldItem("case_her2", PATIENT_MET_HER2, "inclusion", "Serum creatinine <=1.5x upper limit of normal (ULN) or eGFR >=60 mL/min/1.73m2", "UNKNOWN", "abstention"),
    GoldItem("case_her2", PATIENT_MET_HER2, "inclusion", "Total bilirubin <=1.5x ULN", "UNKNOWN", "abstention"),
    GoldItem("case_her2", PATIENT_MET_HER2, "inclusion", "Left ventricular ejection fraction (LVEF) >=50% within 28 days prior to enrolment.", "UNKNOWN", "abstention"),
    GoldItem("case_her2", PATIENT_MET_HER2, "exclusion", "Prolonged Qtc (QTcF>450), CHF or uncontrolled HTN", "UNKNOWN", "abstention"),
    GoldItem("case_her2", PATIENT_MET_HER2, "inclusion", "Ability to provide written informed consent and HIPAA authorization", "UNKNOWN", "abstention"),
    # --- Opposite-Polarity & Threshold-Failure Cases (Verify Non-Hardcoded Generalization) ---
    GoldItem("case_fail", PATIENT_FAILING_THRESHOLDS, "inclusion", "ECOG PS 0-2", "NOT_MET", "numeric"),
    GoldItem("case_fail", PATIENT_FAILING_THRESHOLDS, "inclusion", "Hemoglobin >=11.0 g/dL", "NOT_MET", "labs"),
    GoldItem("case_fail", PATIENT_FAILING_THRESHOLDS, "inclusion", "Absolute neutrophil count >=1,500/µL", "NOT_MET", "labs"),
    GoldItem("case_fail", PATIENT_FAILING_THRESHOLDS, "inclusion", "Platelet count >=100,000/µL", "NOT_MET", "labs"),
    GoldItem("case_fail", PATIENT_FAILING_THRESHOLDS, "inclusion", "At least 1 prior standard of care therapy for metastatic disease", "NOT_MET", "therapy"),
    GoldItem("case_fail", PATIENT_FAILING_THRESHOLDS, "exclusion", "Prior exposure to antibody-drug conjugate or CDK4/6 inhibitors", "MET", "exclusion"),
    GoldItem("case_peds", PATIENT_PEDIATRIC_MALE, "inclusion", "Age >= 18 years at the time of informed consent", "NOT_MET", "numeric"),
    GoldItem("case_peds", PATIENT_PEDIATRIC_MALE, "exclusion", "Pregnant or lactating", "NOT_MET", "negation"),
]


def _macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    f1s: list[float] = []
    for cls in LABELS:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return round(float(np.mean(f1s)), 4)


def _multiclass_ece_and_brier(probs: np.ndarray, y_true_ids: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    n = len(y_true_ids)
    one_hot = np.zeros((n, len(LABELS)), dtype=np.float64)
    one_hot[np.arange(n), y_true_ids] = 1.0
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accs = (preds == y_true_ids).astype(np.float64)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        mask = (confs >= lo) & (confs <= hi if b == n_bins - 1 else confs < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(accs[mask])) - float(np.mean(confs[mask])))
    return round(float(ece), 4), round(brier, 4)


def _summarize(items: list[GoldItem], preds: list[str], probs: np.ndarray) -> dict[str, float]:
    y_true = [it.gold_verdict for it in items]
    y_true_ids = np.array([LABEL_TO_ID[y] for y in y_true], dtype=np.int64)
    accuracy = round(sum(t == p for t, p in zip(y_true, preds)) / len(y_true), 4)
    macro_f1 = _macro_f1(y_true, preds)

    neg_pairs = [(it.gold_verdict, p) for it, p in zip(items, preds) if it.slice_name == "negation"]
    neg_acc = round(sum(t == p for t, p in neg_pairs) / len(neg_pairs), 4) if neg_pairs else 0.0

    non_met = [(t, p) for t, p in zip(y_true, preds) if t != "MET"]
    false_met_rate = round(sum(p == "MET" for _, p in non_met) / len(non_met), 4) if non_met else 0.0

    answered = [(t, p) for t, p in zip(y_true, preds) if p != "UNKNOWN"]
    selective_coverage = round(len(answered) / len(y_true), 4)
    selective_accuracy = (
        round(sum(t == p for t, p in answered) / len(answered), 4) if answered else 0.0
    )
    ece, brier = _multiclass_ece_and_brier(probs, y_true_ids, n_bins=10)
    return {
        "n_criteria": float(len(items)),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "negation_slice_accuracy": neg_acc,
        "false_met_rate": false_met_rate,
        "selective_coverage": selective_coverage,
        "selective_accuracy": selective_accuracy,
        "ece_10bin": ece,
        "brier_score": brier,
    }


def main() -> None:
    encoder = make_encoder()
    ckpt = torch.load(ELIGIBILITY_CKPT, map_location="cpu", weights_only=True)
    model = CriterionEntailmentNet(embed_dim=int(ckpt["embed_dim"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    temperature = float(ckpt["temperature"])
    labels = list(ckpt.get("labels", LABELS))

    # Encode unique patient notes and all criteria once
    unique_notes = sorted({it.patient_note for it in GOLD_DATASET})
    note_vecs = dict(zip(unique_notes, _encode_batch(encoder, unique_notes)))
    crit_vecs = _encode_batch(encoder, [it.criterion_text for it in GOLD_DATASET])

    u = np.stack([note_vecs[it.patient_note] for it in GOLD_DATASET])
    extra = np.stack(
        [pair_interaction_features(it.patient_note, it.kind, it.criterion_text) for it in GOLD_DATASET]
    )
    feats = np.concatenate([u, crit_vecs, np.abs(u - crit_vecs), u * crit_vecs, extra], axis=1).astype(
        np.float32
    )
    with torch.no_grad():
        logits = model(torch.tensor(feats, dtype=torch.float32)).numpy()

    # 1. Baseline: Neural NLI-only (before Phase 3)
    base_probs = softmax_np(logits, temperature=temperature)
    base_preds = apply_abstention(base_probs, labels, threshold=0.65)
    baseline_metrics = _summarize(GOLD_DATASET, base_preds, base_probs)

    # 2. Upgraded: Neurosymbolic Rule Engine + Calibrated NLI
    facts_cache = {note: extract_clinical_facts(note) for note in unique_notes}
    ns_preds: list[str] = []
    ns_probs = np.zeros_like(base_probs)
    rule_handled = 0

    for i, it in enumerate(GOLD_DATASET):
        dec = evaluate_criterion_rule(facts_cache[it.patient_note], it.kind, it.criterion_text)
        if dec is not None:
            rule_handled += 1
            ns_preds.append(dec.verdict)
            vec = np.full(len(LABELS), (1.0 - dec.confidence) / (len(LABELS) - 1), dtype=np.float64)
            vec[LABEL_TO_ID[dec.verdict]] = dec.confidence
            ns_probs[i] = vec
        else:
            ns_preds.append(base_preds[i])
            ns_probs[i] = base_probs[i]

    ns_metrics = _summarize(GOLD_DATASET, ns_preds, ns_probs)
    ns_metrics["rule_engine_coverage"] = round(rule_handled / len(GOLD_DATASET), 4)

    # 3. Privacy & mRNA preservation audit
    privacy_probe = (
        PATIENT_MET_HER2
        + "\nExclusion: live attenuated vaccine (mRNA and MRNA-1273 vaccines are allowed)."
    )
    redacted, counts = redact_phi_with_manifest(privacy_probe)
    leaks = scan_phi_leaks(redacted)
    privacy_audit = {
        "redacted_counts": counts,
        "leak_categories": leaks,
        "mrna_preserved": ("mRNA" in redacted and "MRNA-1273" in redacted),
        "zero_leaks": len(leaks) == 0,
    }

    deltas = {
        k: round(ns_metrics[k] - baseline_metrics[k], 4)
        for k in (
            "accuracy",
            "macro_f1",
            "negation_slice_accuracy",
            "false_met_rate",
            "selective_accuracy",
            "ece_10bin",
            "brier_score",
        )
    }

    report = {
        "benchmark": "veritrial_neurosymbolic_v1",
        "baseline_neural_only": baseline_metrics,
        "neurosymbolic_upgraded": ns_metrics,
        "delta": deltas,
        "privacy_audit": privacy_audit,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    mlflow.set_experiment("veritrial-neurosymbolic-benchmark")
    for run_name, metrics in (
        ("baseline-neural-only", baseline_metrics),
        ("neurosymbolic-upgraded", ns_metrics),
    ):
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({"n_criteria": len(GOLD_DATASET), "temperature": round(temperature, 4)})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
            mlflow.log_artifact(str(OUT_PATH))

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
