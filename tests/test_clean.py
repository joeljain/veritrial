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
