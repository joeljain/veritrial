# Data notes

- Source: ClinicalTrials.gov API v2
- Filter: condition "breast cancer"; status RECRUITING, NOT_YET_RECRUITING, ENROLLING_BY_INVITATION
- Downloaded: 2026-12-10, 3373 trials (full result set; the API ran out of pages)
- Cleaned: 62,327 criteria rows (29,819 inclusion, 29,187 exclusion, 3,321 unknown)
- Evaluation labels were made against this corpus. Trial status changes over time,
  so a fresh download will differ slightly. Re-run the evaluation after any refresh.
