import pandas as pd

from src.evaluation.run_eval import load_grades, score_ranking


def test_load_grades_ignores_unlabeled_rows():
    sheet = pd.DataFrame(
        {"case_id": ["a", "a", "b"], "nct_id": ["N1", "N2", "N3"], "label": ["2", "", "0"]}
    )
    assert load_grades(sheet) == {"a": {"N1": 2}, "b": {"N3": 0}}


def test_score_counts_unjudged_results():
    result = score_ranking(["N2", "N9", "N1"], {"N1": 2, "N2": 0}, k=3)
    assert result["unjudged"] == 1
    assert result["recall"] == 1.0
    assert result["mrr"] == 1 / 3
