from src.ingest.clean_trials import split_criteria


def test_split_criteria_skips_boilerplate_leadin_and_keeps_polarity():
    raw = """
Participants must meet all the following inclusion criteria to be eligible for participation in this study:
- Age >= 18 years
- Histologically confirmed HER2-positive breast cancer

The following exclusion criteria apply:
- Active uncontrolled CNS metastases
"""
    rows = split_criteria(raw)
    texts = [r["text"] for r in rows]
    assert len(rows) == 3
    assert all("following inclusion criteria" not in t.lower() for t in texts)
    assert all("following exclusion criteria" not in t.lower() for t in texts)
    assert [r["kind"] for r in rows] == ["inclusion", "inclusion", "exclusion"]


def test_split_criteria_preserves_substantive_colon_criterion():
    raw = "Patients must have histologically confirmed HER2-positive breast cancer:"
    rows = split_criteria(raw)
    assert len(rows) == 1
    assert "HER2-positive" in rows[0]["text"]
