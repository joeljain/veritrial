from src.ranking.features import clinical_features, extract_markers, parse_phase


def test_tnbc_expands_to_three_negative_markers():
    markers = extract_markers("Metastatic triple-negative breast cancer")
    assert markers == {"her2": {"neg"}, "er": {"neg"}, "pr": {"neg"}}


def test_detects_biomarker_and_exclusion_conflicts():
    feats = clinical_features(
        query="stage II HER2-positive, ER-negative breast cancer",
        title="Upfront TAD in ER+ Breast Cancer",
        inclusion_text="Clinical T1-2N0 ER+ invasive breast cancer",
        exclusion_text="Her2+ or ER- invasive breast cancer",
        phases="PHASE2",
        n_inclusion=4,
        n_exclusion=4,
    )
    assert feats["marker_conflicts"] == 1.0
    assert feats["exc_marker_hits"] == 2.0
    assert feats["phase_num"] == 2.0
    assert feats["exclusion_ratio"] == 0.5


def test_biomarker_agnostic_trial_has_zero_conflicts():
    feats = clinical_features(
        query="stage II HER2-positive neoadjuvant breast cancer",
        title="RaSOLVE Seed Marking Post-Neoadjuvant Therapy",
        inclusion_text="Previously untreated primary invasive breast cancer",
        exclusion_text="Bilateral breast cancer",
        phases="NA",
        n_inclusion=6,
        n_exclusion=2,
    )
    assert feats["marker_conflicts"] == 0.0
    assert feats["setting_match"] == 1.0
    assert feats["setting_conflict"] == 0.0


def test_detects_setting_and_first_line_conflicts():
    feats = clinical_features(
        query="ER+ HER2- metastatic breast cancer that progressed on CDK4/6i",
        title="First-Line Dalpiciclib in HR+/HER2- Breast Cancer",
        inclusion_text="No prior systemic therapy for metastatic disease",
        exclusion_text="Prior CDK4/6 inhibitor",
        phases="PHASE3",
        n_inclusion=8,
        n_exclusion=12,
    )
    assert feats["first_line_conflict"] == 1.0
    assert feats["setting_match"] == 1.0
    assert parse_phase("PHASE1; PHASE2") == 2.0


def test_detects_derived_hr_her2_low_early_stage_brain_and_supportive_conflicts():
    query = (
        "54-year-old postmenopausal woman with metastatic HER2-positive, ER-negative, "
        "PR-negative breast cancer. Brain MRI showed no brain metastases. "
        "One prior line of systemic therapy for metastatic disease."
    )
    aimss = clinical_features(
        query=query,
        title="Pilot Study of Hydroxychloroquine for the Treatment of AIMSS",
        inclusion_text="Diagnosis of DCIS or stage I, II, or III breast cancer. Adjuvant AI.",
        exclusion_text="",
        phases="PHASE2",
        n_inclusion=10,
        n_exclusion=10,
    )
    assert aimss["early_stage_conflict"] == 1.0
    assert aimss["setting_conflict"] == 1.0
    assert aimss["supportive_care_mismatch"] == 1.0

    her2_low = clinical_features(
        query=query,
        title="Detecting Tumor DNA in HR+/HER2-low Metastatic Breast Cancer",
        inclusion_text="HR-positive HER2-low metastatic breast cancer. Did not receive any therapy in the metastatic setting.",
        exclusion_text="",
        phases="PHASE2",
        n_inclusion=10,
        n_exclusion=10,
    )
    assert her2_low["marker_conflicts"] >= 1.0
    assert her2_low["her2_low_conflict"] == 1.0
    assert her2_low["first_line_conflict"] == 1.0

    brain_trial = clinical_features(
        query=query,
        title="Asciminib in HER2+ Breast Cancer Brain Metastases",
        inclusion_text="Patients with HER2+ metastatic breast cancer with at least one progressive brain metastasis",
        exclusion_text="",
        phases="PHASE1; PHASE2",
        n_inclusion=10,
        n_exclusion=10,
    )
    assert brain_trial["marker_matches"] >= 1.0
    assert brain_trial["brain_met_conflict"] == 1.0

def test_extract_markers_skips_negated_polarity() -> None:
    from src.ranking.features import extract_markers
    text = (
        "All prior biopsies showed HER2 IHC 0 and never previously HER2-positive (IHC 3+ or ISH+). "
        "No prior trastuzumab, ER-positive disease allowed. "
        "No more than 2 prior lines and PR-negative status."
    )
    markers = extract_markers(text)
    assert "her2" not in markers
    assert markers.get("er") == {"pos"}
    assert markers.get("pr") == {"neg"}
