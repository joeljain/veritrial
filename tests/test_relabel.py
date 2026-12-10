import pandas as pd
import pytest

from src.evaluation.relabel import set_label


def make_sheet() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "case_id": ["a", "a"],
            "nct_id": ["N1", "N2"],
            "label": ["0", "0"],
            "notes": ["", ""],
        }
    )


def test_changes_only_the_target_row():
    result = set_label(make_sheet(), "a", "N2", "1", "fits setting")
    assert list(result["label"]) == ["0", "1"]
    assert result.loc[1, "notes"] == "fits setting"


def test_rejects_invalid_label_and_missing_row():
    with pytest.raises(ValueError):
        set_label(make_sheet(), "a", "N1", "3")
    with pytest.raises(ValueError):
        set_label(make_sheet(), "a", "NOPE", "1")
