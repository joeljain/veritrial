from src.agent.schemas import CriterionVerdict, verify_citation


def test_keeps_verdict_when_quote_exists_in_trial():
    trial = "Inclusion Criteria: Female, age >= 18 years; HER2-positive breast cancer."
    v = CriterionVerdict(
        criterion_id=0,
        kind="inclusion",
        verdict="MET",
        evidence_quote="HER2-positive breast cancer",
        reason="Patient is HER2-positive.",
    )
    checked = verify_citation(v, trial)
    assert checked.verdict == "MET"


def test_downgrades_to_unknown_when_quote_is_hallucinated():
    trial = "Inclusion Criteria: Female, age >= 18 years."
    v = CriterionVerdict(
        criterion_id=1,
        kind="exclusion",
        verdict="NOT_MET",
        evidence_quote="Prior taxane therapy is excluded",
        reason="Patient had prior taxane.",
    )
    checked = verify_citation(v, trial)
    assert checked.verdict == "UNKNOWN"
    assert "Unverified citation" in checked.reason
