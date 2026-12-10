import pandas as pd

from src.evaluation.label_cli import progress


def test_progress_counts_valid_labels_only():
    sheet = pd.DataFrame({"case_id": ["a", "a", "b"], "label": ["2", "", "x"]})
    result = progress(sheet)
    assert result.loc["a", "labeled"] == 1
    assert result.loc["a", "total"] == 2
    assert result.loc["b", "labeled"] == 0
