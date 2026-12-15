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
