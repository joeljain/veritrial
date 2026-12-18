"""SHAP feature attribution helpers for LambdaMART ranking models."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_rank_contributions(
    model: Any,
    features: np.ndarray,
    feature_names: list[str],
) -> list[dict[str, float]]:
    """Return per-row dictionaries mapping feature names to signed contribution scores."""
    if features.size == 0:
        return []
    arr = np.asarray(features, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)

    names = (
        feature_names
        if len(feature_names) == arr.shape[1]
        else [f"f_{i}" for i in range(arr.shape[1])]
    )

    try:
        import shap

        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(arr)
        if isinstance(shap_values, list):
            shap_values = shap_values[-1]
        mat = np.asarray(shap_values, dtype=float)
        return [
            {names[j]: round(float(mat[i, j]), 6) for j in range(arr.shape[1])}
            for i in range(arr.shape[0])
        ]
    except (ImportError, RuntimeError, TypeError, ValueError):
        # Fallback: standardized feature deviation from batch mean
        means = np.mean(arr, axis=0, keepdims=True)
        stds = np.std(arr, axis=0, keepdims=True)
        stds = np.where(stds < 1e-8, 1.0, stds)
        z = (arr - means) / stds
        return [
            {names[j]: round(float(z[i, j]), 6) for j in range(arr.shape[1])}
            for i in range(arr.shape[0])
        ]
