from src.service.enrichment import (
    apply_pipeline_filters,
    attach_shap_contributions,
    guard_assessment_verdicts,
)


def test_pipeline_enrichment_filters_shap_and_abstention() -> None:
    trials = [
        {"nct_id": "NCT010", "min_age_years": 18, "max_age_years": 70, "sex": "FEMALE", "score": 0.9},
        {"nct_id": "NCT020", "min_age_years": 18, "max_age_years": 40, "sex": "MALE", "score": 0.2},
    ]
    filtered = apply_pipeline_filters(trials, {"age": 54, "sex": "FEMALE"})
    assert [t["nct_id"] for t in filtered] == ["NCT010"]

    enriched = attach_shap_contributions(filtered)
    assert "shap_contributions" in enriched[0]
    assert "score" in enriched[0]["shap_contributions"]

    guarded = guard_assessment_verdicts(
        {
            "nct_id": "NCT010",
            "verdicts": [
                {
                    "criterion_id": 1,
                    "kind": "INCLUSION",
                    "verdict": "MET",
                    "confidence": 0.52,
                    "evidence_quote": "HER2+",
                }
            ],
        }
    )
    assert guarded["verdicts"][0]["verdict"] == "UNKNOWN"
    assert guarded["verdicts"][0]["abstained"] is True
