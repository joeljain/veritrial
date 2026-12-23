"""Sample a strictly blind, zero-overlap oncology eligibility benchmark from untouched trials."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

TRIALS_PATH = Path("data/processed/trials.parquet")
CRITERIA_PATH = Path("data/processed/criteria.parquet")
LABEL_SHEET_PATH = Path("eval/label_sheet.csv")
RERANKER_PAIRS_PATH = Path("artifacts/reranker_pairs.jsonl")
NEUROSYMBOLIC_PATH = Path("artifacts/neurosymbolic_benchmark.json")
GOLDEN_NCTS = {"NCT07825454", "NCT06680596", "NCT07182721"}

OUT_SHEET = Path("eval/benchmarks/oncology_blind_v1_sheet.csv")
OUT_MANIFEST = Path("eval/benchmarks/oncology_blind_v1_sampling_manifest.json")

# 12 synthetic, clinically detailed, de-identified oncology vignettes disjoint from c01-c03 and GOLDEN_SYNTHETIC_NOTE
ONCOLOGY_PATIENTS: list[dict[str, str]] = [
    {
        "patient_id": "onc_p01",
        "cohort": "HER2+ mBC (2L post-THP)",
        "condition_regex": r"her2|metastatic breast|breast",
        "patient_note": (
            "61-year-old postmenopausal woman with histologically confirmed HER2-positive (IHC 3+), ER-negative, PR-negative "
            "metastatic invasive ductal carcinoma of the breast with lung and liver metastases. Progressed after 1 prior line "
            "of metastatic therapy (docetaxel + trastuzumab + pertuzumab, stopped 5 weeks ago). No prior antibody-drug conjugate "
            "or tyrosine kinase inhibitor. ECOG performance status 1. Brain MRI 3 weeks ago showed no CNS metastases. "
            "Labs: ANC 2.8 x 10^9/L, hemoglobin 11.4 g/dL, platelets 195 x 10^9/L, total bilirubin 0.8 mg/dL, AST 34 U/L, "
            "creatinine 0.85 mg/dL, LVEF 61% on echocardiogram. No history of interstitial lung disease or autoimmune disease."
        ),
    },
    {
        "patient_id": "onc_p02",
        "cohort": "HR+/HER2-low mBC (1L)",
        "condition_regex": r"her2|metastatic breast|hormone|breast",
        "patient_note": (
            "57-year-old postmenopausal woman with newly diagnosed metastatic ER-positive (85%), PR-positive (60%), HER2-low "
            "(IHC 1+, ISH negative) breast cancer involving bone and mediastinal lymph nodes. Treatment-naive in the metastatic "
            "setting; completed adjuvant letrozole 3 years ago. ECOG PS 0. Measurable nodal disease on CT. "
            "Labs: ANC 3.5 x 10^9/L, hemoglobin 12.6 g/dL, platelets 240 x 10^9/L, bilirubin 0.6 mg/dL, creatinine 0.78 mg/dL. "
            "No brain metastases, no prior CDK4/6 inhibitor, no prior chemotherapy in metastatic setting. Well-controlled hypothyroidism."
        ),
    },
    {
        "patient_id": "onc_p03",
        "cohort": "Metastatic TNBC (BRCA1+, 2L)",
        "condition_regex": r"triple[- ]?negative|tnbc|metastatic breast",
        "patient_note": (
            "43-year-old premenopausal woman (negative serum pregnancy test, using non-hormonal contraception) with germline "
            "BRCA1-mutated, triple-negative (ER 0%, PR 0%, HER2 IHC 0) metastatic breast cancer with pulmonary and nodal metastases. "
            "PD-L1 CPS 2. Progressed on 1st-line carboplatin + gemcitabine 4 weeks ago. No prior PARP inhibitor or sacituzumab govitecan. "
            "ECOG PS 1. Labs: ANC 1.9 x 10^9/L, hemoglobin 10.6 g/dL, platelets 162 x 10^9/L, bilirubin 0.7 mg/dL, eGFR 88 mL/min. "
            "No CNS involvement. HIV/HBV/HCV serologies not documented in note."
        ),
    },
    {
        "patient_id": "onc_p04",
        "cohort": "Early-Stage TNBC (Stage II, Neoadjuvant)",
        "condition_regex": r"triple[- ]?negative|tnbc|early breast|stage",
        "patient_note": (
            "48-year-old woman with newly diagnosed Stage IIB (cT2N1M0) triple-negative invasive ductal breast carcinoma, "
            "unilateral right breast, 3.4 cm primary tumor. No distant metastases on staging CT/bone scan. Treatment-naive: "
            "no prior systemic chemotherapy, radiation, or definitive breast surgery. ECOG PS 0. "
            "Labs: ANC 4.1 x 10^9/L, hemoglobin 13.1 g/dL, platelets 275 x 10^9/L, AST 22 U/L, bilirubin 0.5 mg/dL, creatinine 0.7 mg/dL. "
            "LVEF 64%. History of mild asthma on PRN albuterol; no systemic steroids or autoimmune disease."
        ),
    },
    {
        "patient_id": "onc_p05",
        "cohort": "HER2+ mBC with Active Brain Mets",
        "condition_regex": r"her2|brain|metastatic breast|breast",
        "patient_note": (
            "52-year-old woman with HER2-positive (IHC 3+), ER-positive metastatic breast cancer and two untreated asymptomatic "
            "brain metastases (largest 1.2 cm) plus stable hepatic lesions. Received 2 prior metastatic lines: THP followed by "
            "trastuzumab deruxtecan (T-DXd), stopped 6 weeks ago for CNS progression. Currently on dexamethasone 4 mg daily for "
            "mild cerebral edema; no leptomeningeal disease. ECOG PS 1. Labs: ANC 2.4 x 10^9/L, hemoglobin 11.2 g/dL, "
            "platelets 180 x 10^9/L, creatinine 0.9 mg/dL, bilirubin 0.9 mg/dL, LVEF 58%."
        ),
    },
    {
        "patient_id": "onc_p06",
        "cohort": "ER+/HER2- mBC post-CDK4/6i (ESR1-mut)",
        "condition_regex": r"metastatic breast|advanced breast|breast",
        "patient_note": (
            "66-year-old postmenopausal woman with ER-positive (90%), PR-negative, HER2-negative (IHC 0) metastatic lobular "
            "breast cancer with bone and liver metastases. Liquid biopsy positive for ESR1 D538G mutation; PIK3CA wild-type. "
            "Progressed after 18 months on 1st-line palbociclib + fulvestrant (last dose 21 days ago). No prior cytotoxic chemotherapy "
            "for metastatic disease. ECOG PS 1. Labs: ANC 2.2 x 10^9/L, hemoglobin 11.9 g/dL, platelets 210 x 10^9/L, "
            "ALT 48 U/L, bilirubin 0.8 mg/dL, creatinine 0.9 mg/dL. Grade 1 residual fatigue."
        ),
    },
    {
        "patient_id": "onc_p07",
        "cohort": "Elderly Breast Cancer with CHF & CKD",
        "condition_regex": r"breast",
        "patient_note": (
            "79-year-old woman with ER-positive, HER2-negative metastatic breast cancer (bone-only, non-measurable disease on CT) "
            "after 2 prior endocrine lines (letrozole, fulvestrant). Significant comorbidities: NYHA Class III congestive heart "
            "failure with LVEF 38%, Stage 3b chronic kidney disease (creatinine 1.9 mg/dL, eGFR 29 mL/min), and ECOG performance "
            "status 2. Labs: ANC 1.6 x 10^9/L, hemoglobin 9.6 g/dL, platelets 118 x 10^9/L, bilirubin 1.1 mg/dL. "
            "History of localized colon adenocarcinoma resected 2 years ago."
        ),
    },
    {
        "patient_id": "onc_p08",
        "cohort": "Male HR+/HER2- Metastatic Breast Cancer",
        "condition_regex": r"breast",
        "patient_note": (
            "64-year-old man with histologically confirmed ER-positive (95%), PR-positive (70%), HER2-negative (IHC 1+) "
            "metastatic breast cancer involving bone and pleura. Progressed after 1 prior line of tamoxifen + goserelin. "
            "No prior CDK4/6 inhibitor or chemotherapy. ECOG PS 1. Measurable pleural nodule 1.8 cm on CT. "
            "Labs: ANC 3.2 x 10^9/L, hemoglobin 13.4 g/dL, platelets 205 x 10^9/L, bilirubin 0.7 mg/dL, creatinine 1.0 mg/dL. "
            "No history of cardiac disease, brain metastases, or other malignancy."
        ),
    },
    {
        "patient_id": "onc_p09",
        "cohort": "Early HR+ Breast Cancer on Adjuvant AI",
        "condition_regex": r"early breast|stage|breast cancer survivors|breast",
        "patient_note": (
            "58-year-old postmenopausal woman with Stage IIA (pT1cN1aM0) ER-positive, PR-positive, HER2-negative invasive breast "
            "cancer, status post lumpectomy, sentinel lymph node biopsy, and whole-breast radiation completed 9 months ago. "
            "Currently taking adjuvant anastrozole 1 mg daily for 8 months with moderate joint stiffness; no evidence of distant "
            "recurrence. ECOG PS 0. Labs: ANC 3.9 x 10^9/L, hemoglobin 12.8 g/dL, platelets 250 x 10^9/L, creatinine 0.8 mg/dL. "
            "No history of autoimmune disease, heart failure, or thromboembolism."
        ),
    },
    {
        "patient_id": "onc_p10",
        "cohort": "HER2+ Adjuvant Breast Cancer (Borderline LVEF)",
        "condition_regex": r"her2|early breast|breast",
        "patient_note": (
            "50-year-old woman with Stage IIIA HER2-positive, ER-negative breast cancer who completed neoadjuvant TCHP and "
            "mastectomy 6 weeks ago with residual invasive disease (ypT1bN1a). Post-chemo echocardiogram shows LVEF 44% "
            "(asymptomatic, NYHA Class I). Mild Grade 2 peripheral sensory neuropathy from docetaxel. ECOG PS 1. "
            "Labs: ANC 2.1 x 10^9/L, hemoglobin 10.9 g/dL, platelets 175 x 10^9/L, AST 29 U/L, bilirubin 0.6 mg/dL, "
            "creatinine 0.8 mg/dL. Not pregnant or breastfeeding."
        ),
    },
    {
        "patient_id": "onc_p11",
        "cohort": "Metastatic EGFR+ NSCLC (Solid Tumor Basket)",
        "condition_regex": r"nsclc|non-small cell lung|lung|solid tumor",
        "patient_note": (
            "63-year-old man, former smoker (5 pack-years), with Stage IV EGFR exon 19 deletion-positive non-small cell lung "
            "adenocarcinoma with pleural and adrenal metastases. Progressed on 1st-line osimertinib after 14 months (last dose "
            "10 days ago); no prior platinum doublet or immunotherapy. ECOG PS 1. Measurable lung lesion 2.6 cm. Brain MRI clear. "
            "Labs: ANC 3.4 x 10^9/L, hemoglobin 12.1 g/dL, platelets 230 x 10^9/L, bilirubin 0.7 mg/dL, creatinine 1.0 mg/dL. "
            "No interstitial lung disease, QTc 435 ms."
        ),
    },
    {
        "patient_id": "onc_p12",
        "cohort": "Metastatic KRAS-mut CRC (Solid Tumor Basket)",
        "condition_regex": r"colorectal|colon|rectal|solid tumor",
        "patient_note": (
            "59-year-old woman with microsatellite-stable (MSS), KRAS G12D-mutated metastatic colon adenocarcinoma with bilobar "
            "liver metastases. Progressed after 2 prior lines (FOLFOX + bevacizumab, then FOLFIRI; last chemotherapy 5 weeks ago). "
            "ECOG PS 1. Measurable hepatic disease per RECIST 1.1. Labs: ANC 2.5 x 10^9/L, hemoglobin 11.1 g/dL, "
            "platelets 168 x 10^9/L, AST 42 U/L, ALT 38 U/L, total bilirubin 1.0 mg/dL, creatinine 0.9 mg/dL. "
            "No brain metastases, no bowel obstruction, controlled hypertension."
        ),
    },
]

_HEADER_NOISE_RE = re.compile(
    r"^(?:inclusion|exclusion)\s+criteria\b|^key\s+(?:inclusion|exclusion)\b|^main\s+(?:inclusion|exclusion)\b|^for\s+cohort\b",
    re.IGNORECASE,
)


def load_excluded_ncts() -> set[str]:
    excl = set(GOLDEN_NCTS)
    if LABEL_SHEET_PATH.exists():
        ls = pd.read_csv(LABEL_SHEET_PATH)
        excl |= set(ls["nct_id"].dropna().astype(str))
    if RERANKER_PAIRS_PATH.exists():
        for line in RERANKER_PAIRS_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                nct = json.loads(line).get("nct_id")
                if nct:
                    excl.add(str(nct))
    if NEUROSYMBOLIC_PATH.exists():
        excl |= set(re.findall(r"NCT\d{8}", NEUROSYMBOLIC_PATH.read_text(encoding="utf-8")))
    return excl


def clean_criteria_pool(df: pd.DataFrame) -> pd.DataFrame:
    txt = df["text"].fillna("").astype(str).str.strip()
    ok = (
        df["kind"].isin(["inclusion", "exclusion"])
        & (txt.str.len() >= 30)
        & (txt.str.len() <= 420)
        & (~txt.str.match(_HEADER_NOISE_RE))
    )
    out = df.loc[ok].copy()
    out["text"] = txt.loc[ok]
    return out


def sample_sheet(n_patients: int = 12, inc_per_patient: int = 8, exc_per_patient: int = 7, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    trials = pd.read_parquet(TRIALS_PATH)
    criteria = clean_criteria_pool(pd.read_parquet(CRITERIA_PATH))
    excluded = load_excluded_ncts()

    untouched_trials = trials[~trials["nct_id"].isin(excluded)].copy()
    untouched_crit = criteria[criteria["nct_id"].isin(set(untouched_trials["nct_id"]))].copy()

    # Keep only trials that have enough inclusion & exclusion lines to be clinically rich
    counts = untouched_crit.groupby(["nct_id", "kind"]).size().unstack(fill_value=0)
    rich_ncts = set(counts[(counts.get("inclusion", 0) >= 4) & (counts.get("exclusion", 0) >= 3)].index)
    untouched_trials = untouched_trials[untouched_trials["nct_id"].isin(rich_ncts)].copy()

    used_ncts: set[str] = set()
    rows: list[dict[str, object]] = []
    per_patient_meta: list[dict[str, object]] = []
    pair_idx = 0

    for pat in ONCOLOGY_PATIENTS[:n_patients]:
        cond = untouched_trials["conditions"].fillna("").astype(str)
        title = untouched_trials["title"].fillna("").astype(str)
        pool = untouched_trials[
            (cond.str.contains(pat["condition_regex"], case=False, regex=True) | title.str.contains(pat["condition_regex"], case=False, regex=True))
            & (~untouched_trials["nct_id"].isin(used_ncts))
        ].sort_values("nct_id")

        if len(pool) < 3:
            pool = untouched_trials[~untouched_trials["nct_id"].isin(used_ncts)].sort_values("nct_id")

        chosen_idx = rng.choice(len(pool), size=min(4, len(pool)), replace=False)
        chosen_trials = pool.iloc[sorted(chosen_idx)]
        chosen_ncts = chosen_trials["nct_id"].tolist()
        used_ncts.update(chosen_ncts)
        trial_meta = chosen_trials.set_index("nct_id").to_dict("index")

        sub_c = untouched_crit[untouched_crit["nct_id"].isin(chosen_ncts)].sort_values(["nct_id", "criterion_id"])
        inc_df = sub_c[sub_c["kind"] == "inclusion"]
        exc_df = sub_c[sub_c["kind"] == "exclusion"]

        pick_inc = inc_df.iloc[sorted(rng.choice(len(inc_df), size=min(inc_per_patient, len(inc_df)), replace=False))]
        pick_exc = exc_df.iloc[sorted(rng.choice(len(exc_df), size=min(exc_per_patient, len(exc_df)), replace=False))]
        picked = pd.concat([pick_inc, pick_exc], ignore_index=True)

        for r in picked.itertuples(index=False):
            pair_idx += 1
            tm = trial_meta[r.nct_id]
            rows.append(
                {
                    "pair_id": f"onc_{pair_idx:03d}",
                    "patient_id": pat["patient_id"],
                    "cohort": pat["cohort"],
                    "nct_id": r.nct_id,
                    "criterion_id": int(r.criterion_id),
                    "trial_title": str(tm.get("title", "")),
                    "conditions": str(tm.get("conditions", "")),
                    "kind": str(r.kind),
                    "criterion_text": str(r.text),
                    "patient_note": pat["patient_note"],
                    "gold_label": "",
                    "annotator_note": "",
                }
            )
        per_patient_meta.append(
            {
                "patient_id": pat["patient_id"],
                "cohort": pat["cohort"],
                "ncts": chosen_ncts,
                "inclusion_count": int(len(pick_inc)),
                "exclusion_count": int(len(pick_exc)),
            }
        )

    out_df = pd.DataFrame(rows)
    sampled_ncts = set(out_df["nct_id"])
    overlap = sampled_ncts & excluded
    assert len(overlap) == 0, f"Leakage detected: {overlap}"

    OUT_SHEET.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_SHEET, index=False)
    sheet_sha256 = hashlib.sha256(OUT_SHEET.read_bytes()).hexdigest()

    manifest = {
        "benchmark_id": "oncology_blind_v1",
        "seed": seed,
        "total_pairs": int(len(out_df)),
        "unique_patients": int(out_df["patient_id"].nunique()),
        "unique_ncts": int(out_df["nct_id"].nunique()),
        "kind_counts": {k: int(v) for k, v in out_df["kind"].value_counts().items()},
        "excluded_ncts_checked": int(len(excluded)),
        "overlap_with_excluded_ncts": 0,
        "blind_unlabeled_csv_sha256": sheet_sha256,
        "per_patient": per_patient_meta,
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-patients", type=int, default=12)
    parser.add_argument("--inc", type=int, default=8)
    parser.add_argument("--exc", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    manifest = sample_sheet(args.n_patients, args.inc, args.exc, args.seed)
    print(json.dumps({k: v for k, v in manifest.items() if k != "per_patient"}, indent=2))


if __name__ == "__main__":
    main()
