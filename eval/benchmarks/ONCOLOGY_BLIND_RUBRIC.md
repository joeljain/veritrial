# Oncology Blind Eligibility Annotation Rubric (`oncology_blind_v1`)

Annotate `eval/benchmarks/oncology_blind_v1_sheet.csv` strictly from `patient_note`, `kind`, and `criterion_text`. **Never inspect model scores, rule outputs, or abstention flags while labeling.**

## Label Definitions (VeriTrial Polarity)

### 1. Inclusion Criteria (`kind = inclusion`)
* **`MET`**: The patient note explicitly satisfies the requirement (e.g., age `>= 18`, ECOG `0-1`, ANC `>= 1.5 x 10^9/L`, HER2+ confirmed, `>= 1` prior metastatic line).
* **`NOT_MET`**: The patient note explicitly contradicts or fails the requirement (e.g., LVEF `38%` when `>= 50%` required; treatment-naive required when patient had prior metastatic therapy; HR+ required for ER-/PR- patient).
* **`UNKNOWN`**: Required evidence is missing or unverifiable from the note (e.g., archived FFPE tissue availability, HIV/HBV/HCV serology not documented, institutional ULN not stated when criterion uses `<= 1.5x ULN` on a borderline value, consent/willingness, QTc not reported).

### 2. Exclusion Criteria (`kind = exclusion`)
Labels reflect whether the **excluded condition applies to the patient**:
* **`MET`** *(triggers exclusion / ineligible)*: The patient explicitly **has** the excluded condition or history (e.g., active untreated brain metastases when excluded; NYHA Class III CHF when CHF excluded; prior palbociclib when prior CDK4/6i excluded).
* **`NOT_MET`** *(cleared / does not trigger exclusion)*: The patient note explicitly **rules out** the excluded condition (e.g., male patient or postmenopausal woman for pregnancy/lactation; `"Brain MRI clear"` for brain metastases; `"No history of interstitial lung disease"` for ILD).
* **`UNKNOWN`**: The excluded condition/exposure is **not mentioned** in the note (e.g., live-attenuated vaccine within 30 days, recent major surgery, active uncontrolled infection, concurrent herbal supplements). **Do not assume `NOT_MET` merely because a note is silent.**

## Tie-Breaking & Compound Criteria
1. If a criterion has multiple clauses joined by **AND** (e.g., `"ANC >= 1.5 and platelets >= 100"`): `NOT_MET` if any clause clearly fails; `MET` only if all clauses are satisfied; otherwise `UNKNOWN`.
2. If an exclusion lists multiple prohibited conditions joined by **OR** (e.g., `"History of CHF, ILD, or HIV"`): `MET` if any single listed condition is present; `NOT_MET` only if all are clearly ruled out; otherwise `UNKNOWN`.
3. Use the `annotator_note` column briefly whenever a borderline call is made.
