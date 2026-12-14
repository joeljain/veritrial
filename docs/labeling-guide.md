# Labeling guide

Question for every row: **could this patient join this trial?**

- **2 = Likely eligible.** Disease setting, stage and biomarkers fit, and no
  exclusion criterion clearly applies.
- **1 = Possible.** The setting fits, but a key detail is missing from the
  patient description, or a criterion is borderline.
- **0 = Not a fit.** Wrong setting or biomarker, or an exclusion clearly applies.

Rules
- Judge only from the trial text. Do not guess from outside knowledge.
- Ignore location and recruiting status.
- Read the Exclusion section before deciding on a 2.
- Unsure between two labels: pick the lower one and write why in `notes`.
- Labels are by a non-clinician and reflect these written rules, not clinical truth.
- Routine requirements the description cannot show (standard lab thresholds,
  consent, contraception) are assumed met and do not lower a label by themselves.
- A specific unknown that could realistically decide eligibility (a stated LVEF
  cutoff, a biomarker the trial restricts on, a required prior therapy,
  unstated TNM) makes the label a 1.
- A title that names no biomarker does not exclude the patient. It means the
  trial does not restrict by receptor status.
- "N prior lines" in a metastatic patient means N lines of treatment for the
  advanced disease. A trial restricted to first-line (no prior therapy for
  advanced disease) is a 0 for a patient with one or more prior lines.
- A narrow cohort restriction that a stage II patient would usually not meet
  (for example clinical N0 only, when neoadjuvant therapy is being planned) is
  treated as a 0, not as an unknown. Unstated T and N otherwise make a 1.
