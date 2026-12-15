import numpy as np
import pandas as pd

from src.ranking.dataset import FEATURE_COLS, summarize_criteria
from src.ranking.train_ltr import compute_shap_importance, fit_lambdarank


def test_summarize_criteria_counts_inclusion_and_exclusion():
    crit = pd.DataFrame(
        [
            {"nct_id": "N1", "kind": "inclusion", "text": "HER2+ breast cancer"},
            {"nct_id": "N1", "kind": "exclusion", "text": "Heart failure"},
            {"nct_id": "N1", "kind": "unknown", "text": "Signed consent"},
        ]
    )
    summary = summarize_criteria(crit)
    assert summary["N1"]["n_inc"] == 1
    assert summary["N1"]["n_exc"] == 1
    assert "HER2+" in str(summary["N1"]["inc_text"])


def test_fit_lambdarank_and_shap_on_synthetic_groups():
    rng = np.random.default_rng(0)
    rows = []
    for cid in ["c1", "c2"]:
        for i in range(12):
            rel = 2 if i < 2 else (1 if i < 5 else 0)
            feat_vals = {col: float(rng.normal(loc=rel, scale=0.3)) for col in FEATURE_COLS}
            rows.append({"case_id": cid, "label": rel, **feat_vals})
    df = pd.DataFrame(rows)
    model = fit_lambdarank(df)
    preds = model.predict(df[FEATURE_COLS])
    assert len(preds) == len(df)
    imp = compute_shap_importance(model, df[FEATURE_COLS])
    assert set(imp.keys()) == set(FEATURE_COLS)
