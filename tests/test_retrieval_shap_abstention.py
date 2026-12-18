import numpy as np
from src.eligibility.abstention import apply_selective_abstention, calibrate_logit

from src.ranking.shap_explainer import compute_rank_contributions
from src.retrieval.filtered_search import TrialFilterSpec, filter_trials


def test_trial_filtering_metadata_biomarker_and_location() -> None:
    trials = [
        {
            "nct_id": "NCT001",
            "title": "HER2+ Metastatic Breast Study",
            "min_age_years": 18,
            "max_age_years": 75,
            "sex": "FEMALE",
            "phase": "PHASE2",
            "overall_status": "RECRUITING",
            "eligibility_criteria": "HER2-positive breast cancer, no prior brain metastases.",
            "locations": ["Houston, TX", "Boston, MA"],
        },
        {
            "nct_id": "NCT002",
            "title": "HER2- Low Study",
            "min_age_years": 18,
            "max_age_years": 70,
            "sex": "ALL",
            "phase": "PHASE3",
            "overall_status": "COMPLETED",
            "eligibility_criteria": "HER2-negative solid tumors.",
            "locations": ["Chicago, IL"],
        },
    ]
    spec = TrialFilterSpec(
        age=54,
        sex="FEMALE",
        phases=("PHASE2",),
        statuses=("RECRUITING",),
        required_biomarkers=("her2-positive",),
        excluded_biomarkers=("brain metastases",),
        location_query="Boston",
    )
    filtered = filter_trials(trials, spec)
    assert [t["nct_id"] for t in filtered] == ["NCT001"]


def test_shap_contributions_shape_and_keys() -> None:
    feats = np.array([[0.8, 1.0, 0.2], [0.1, 0.0, 0.9]], dtype=float)
    contribs = compute_rank_contributions(
        model=None,
        features=feats,
        feature_names=["bm25_score", "biomarker_match", "age_fit"],
    )
    assert len(contribs) == 2
    assert set(contribs[0].keys()) == {"bm25_score", "biomarker_match", "age_fit"}


def test_abstention_never_promotes_unknown_to_met() -> None:
    prob = calibrate_logit(1.8, temperature=1.5)
    assert 0.5 < prob < 1.0

    unknown_res = apply_selective_abstention("UNKNOWN", prob, has_evidence_quote=True)
    assert unknown_res.verdict == "UNKNOWN"
    assert unknown_res.abstained is True

    no_quote_met = apply_selective_abstention("MET", 0.95, has_evidence_quote=False)
    assert no_quote_met.verdict == "UNKNOWN"
    assert no_quote_met.abstained is True

    low_conf_met = apply_selective_abstention("MET", 0.55, has_evidence_quote=True)
    assert low_conf_met.verdict == "UNKNOWN"
    assert low_conf_met.abstained is True

    valid_met = apply_selective_abstention("MET", 0.88, has_evidence_quote=True)
    assert valid_met.verdict == "MET"
    assert valid_met.abstained is False
