from src.ingest.clean_trials import parse_age, split_criteria

SAMPLE = """Inclusion Criteria:

1. Female, age ≥18 years;
2. Confirmed breast cancer;

Exclusion Criteria:

1. Severe allergy to the drug,
   including excipients;
2. Pregnant or breastfeeding
"""


def test_separates_inclusion_and_exclusion():
    kinds = [row["kind"] for row in split_criteria(SAMPLE)]
    assert kinds == ["inclusion", "inclusion", "exclusion", "exclusion"]


def test_joins_wrapped_lines():
    rows = split_criteria(SAMPLE)
    assert rows[2]["text"] == "Severe allergy to the drug, including excipients;"


def test_handles_empty_text():
    assert split_criteria(None) == []
    assert split_criteria("") == []


def test_parse_age():
    assert parse_age("18 Years") == 18
    assert parse_age("6 Months") == 0.5
    assert parse_age(None) is None


def test_sanitizes_dividers_ligatures_and_preserves_clinical_tokens():
    raw = (
        r"SCREENING PHASE\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_" + "\n"
        "Key Inclusion Criteria for Upfront Treatment Phase:\n"
        r"1. Pathological stage I (pN0\_M0) with prior mRNA vaccine Orap® and ANC ≥1,500/µL;" + "\n"
        "2. Documented \ufb01brosis, bilirubin \\<=1.5x ULN, platelets ≥100,000/mm³;\n"
        "3.1 Exclusion Criteria Patients must meet none of the following:\n"
        r"4\. Active CNS disease. TREATMENT PHASE\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_" + "\n"
    )
    rows = split_criteria(raw)
    texts = [r["text"] for r in rows]
    assert all("SCREENING PHASE" not in t and "TREATMENT PHASE" not in t for t in texts)
    assert any("pN0_M0" in t and "mRNA" in t and "Orap®" in t for t in texts)
    assert any("fibrosis" in t and "<=1.5x ULN" in t and "mm³" in t for t in texts)
    assert rows[-1]["kind"] == "exclusion"
    assert rows[-1]["text"] == "Active CNS disease."


def test_inline_heading_and_prose_guard():
    raw = """Inclusion Criteria: Age >= 18 years
1. Inclusion criteria were confirmed prior to Day 1.
Exclusion Criteria:
1. Pregnant or breastfeeding
"""
    rows = split_criteria(raw)
    assert [(r["kind"], r["text"]) for r in rows] == [
        ("inclusion", "Age >= 18 years"),
        ("inclusion", "Inclusion criteria were confirmed prior to Day 1."),
        ("exclusion", "Pregnant or breastfeeding"),
    ]
