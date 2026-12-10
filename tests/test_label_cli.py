import pandas as pd

from src.evaluation.label_cli import progress


def test_progress_counts_valid_labels_only():
    sheet = pd.DataFrame({"case_id": ["a", "a", "b"], "label": ["2", "", "x"]})
    result = progress(sheet)
    assert result.loc["a", "labeled"] == 1
    assert result.loc["a", "total"] == 2
    assert result.loc["b", "labeled"] == 0


def test_positive_labels_need_the_full_text():
    from src.evaluation.label_cli import can_accept

    assert can_accept("0", read_full=False)
    assert not can_accept("1", read_full=False)
    assert not can_accept("2", read_full=False)
    assert can_accept("2", read_full=True)
    assert not can_accept("x", read_full=True)
