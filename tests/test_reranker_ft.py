import pandas as pd

from src.models.mine_negatives import is_hard_negative
from src.models.train_reranker import PairDataset


def test_is_hard_negative_flags_clinical_conflicts():
    clean = {
        "marker_conflicts": 0.0,
        "exc_marker_hits": 0.0,
        "setting_conflict": 0.0,
        "first_line_conflict": 0.0,
    }
    assert not is_hard_negative(clean)
    assert is_hard_negative({**clean, "first_line_conflict": 1.0})
    assert is_hard_negative({**clean, "exc_marker_hits": 2.0})


def test_pair_dataset_returns_typed_tuples():
    df = pd.DataFrame(
        {"query": ["HER2+ patient"], "text": ["HER2+ trial"], "target": [1.0]}
    )
    ds = PairDataset(df)
    assert len(ds) == 1
    q, t, y = ds[0]
    assert q == "HER2+ patient"
    assert t == "HER2+ trial"
    assert y == 1.0
