"""Adversarial robustness tests: PHI regex under OCR noise, calibration bounds, and abstention."""
from __future__ import annotations

import re

from src.eval.calibration import apply_temperature, calibrate_and_report, compute_aurc, compute_ece

PHI_PATTERNS = {
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "phone": re.compile(r"\b(?:\+?\d{1,2}[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"),
}


def _scan_phi(text: str) -> list[str]:
    return [name for name, pat in PHI_PATTERNS.items() if pat.search(text)]


def test_phi_scanner_catches_standard_and_spaced_pii() -> None:
    dirty_samples = [
        "Patient SSN 123-45-6789 enrolled in trial.",
        "Contact coordinator at patient.name@hospital.org tomorrow.",
        "Callback number (555) 234-5678 for adverse event.",
    ]
    for sample in dirty_samples:
        assert _scan_phi(sample), f"Failed to flag PHI in: {sample}"


def test_phi_scanner_clean_redacted_text_passes() -> None:
    clean_text = (
        "Patient [REDACTED_SSN] with eGFR >= 60 mL/min met inclusion criterion #2. "
        "Contact [REDACTED_EMAIL] or [REDACTED_PHONE]."
    )
    assert _scan_phi(clean_text) == []


def test_temperature_scaling_preserves_ranking_order() -> None:
    probs = [0.95, 0.88, 0.72, 0.61, 0.44, 0.29, 0.12]
    scaled = apply_temperature(probs, temperature=1.8)
    assert scaled == sorted(scaled, reverse=True), "Temperature scaling must be monotonic."


def test_calibration_does_not_produce_nan_or_out_of_bounds() -> None:
    probs = [0.99, 0.91, 0.84, 0.77, 0.35, 0.22, 0.08, 0.01]
    labels = [1, 1, 0, 1, 0, 0, 0, 0]
    report = calibrate_and_report(probs, labels)
    assert 0.0 <= report["ece_calibrated"] <= 1.0
    assert 0.0 <= report["brier_calibrated"] <= 1.0
    assert 0.0 <= report["aurc_calibrated"] <= 1.0
    assert report["temperature"] > 0.0


def test_perfect_ranking_yields_zero_aurc() -> None:
    confidences = [0.99, 0.95, 0.90, 0.80]
    correct = [1, 1, 1, 1]
    assert compute_aurc(confidences, correct) == 0.0


def test_calibrated_ece_handles_edge_probabilities() -> None:
    assert compute_ece([0.0, 1.0], [0, 1]) == 0.0
