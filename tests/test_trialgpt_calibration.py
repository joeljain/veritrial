"""Unit tests for multi-class temperature scaling and AURC helpers."""

from __future__ import annotations

import numpy as np

from scripts.calibrate_trialgpt_v2 import aurc_score, nll_score
from src.models.calibration import TemperatureScaler, brier_score, expected_calibration_error, softmax_np


def test_temperature_scaling_preserves_argmax_and_reduces_overconfidence_nll() -> None:
    rng = np.random.default_rng(7)
    n = 300
    y = rng.integers(0, 3, size=n)
    logits = rng.normal(0.0, 2.0, size=(n, 3)).astype(np.float32)
    # Create strong overconfidence by scaling logits up
    logits[np.arange(n), y] += 1.6
    logits *= 2.5

    scaler = TemperatureScaler()
    t_fit = scaler.fit(logits, y)
    assert t_fit > 1.0

    raw_probs = softmax_np(logits, temperature=1.0)
    cal_probs = softmax_np(logits, temperature=t_fit)

    assert np.array_equal(raw_probs.argmax(axis=1), cal_probs.argmax(axis=1))
    assert nll_score(cal_probs, y) < nll_score(raw_probs, y)
    assert brier_score(cal_probs, y) < brier_score(raw_probs, y)
    assert expected_calibration_error(cal_probs, y) < expected_calibration_error(raw_probs, y)


def test_aurc_rewards_well_ordered_confidence() -> None:
    y = np.array([0, 1, 2, 0])
    good_probs = np.array([
        [0.95, 0.03, 0.02],  # correct, high conf
        [0.05, 0.90, 0.05],  # correct, med-high conf
        [0.10, 0.10, 0.80],  # correct, med conf
        [0.35, 0.45, 0.20],  # wrong, lowest conf
    ])
    bad_probs = np.array([
        [0.20, 0.70, 0.10],  # wrong, high conf
        [0.05, 0.90, 0.05],
        [0.10, 0.10, 0.80],
        [0.50, 0.30, 0.20],  # correct, low conf
    ])
    assert aurc_score(good_probs, y) < aurc_score(bad_probs, y)
