"""Temperature-scaled calibration and selective abstention for criterion verdicts."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

VerdictLabel = Literal["MET", "NOT_MET", "UNKNOWN"]


@dataclass(frozen=True)
class CalibratedVerdict:
    """Calibrated criterion verdict with explicit abstention guard."""

    verdict: VerdictLabel
    raw_label: VerdictLabel
    calibrated_probability: float
    abstained: bool
    abstention_reason: str | None = None


def calibrate_logit(logit: float, temperature: float = 1.0) -> float:
    """Map a raw logit to a temperature-scaled probability in [0.0, 1.0]."""
    temp = max(temperature, 1e-3)
    scaled = max(-50.0, min(50.0, logit / temp))
    return 1.0 / (1.0 + math.exp(-scaled))


def apply_selective_abstention(
    predicted_verdict: VerdictLabel,
    probability: float,
    has_evidence_quote: bool,
    min_met_confidence: float = 0.70,
    min_not_met_confidence: float = 0.70,
) -> CalibratedVerdict:
    """Enforce abstention guard: UNKNOWN never becomes MET; weak evidence abstains."""
    prob = max(0.0, min(1.0, float(probability)))

    if predicted_verdict == "UNKNOWN":
        return CalibratedVerdict(
            verdict="UNKNOWN",
            raw_label="UNKNOWN",
            calibrated_probability=round(prob, 4),
            abstained=True,
            abstention_reason="Criterion evidence is missing, negated, or inconclusive.",
        )

    if predicted_verdict == "MET":
        if not has_evidence_quote:
            return CalibratedVerdict(
                verdict="UNKNOWN",
                raw_label="MET",
                calibrated_probability=round(prob, 4),
                abstained=True,
                abstention_reason="Missing supporting evidence span for MET verdict.",
            )
        if prob < min_met_confidence:
            return CalibratedVerdict(
                verdict="UNKNOWN",
                raw_label="MET",
                calibrated_probability=round(prob, 4),
                abstained=True,
                abstention_reason=(
                    f"Calibrated probability {prob:.2f} below MET threshold {min_met_confidence:.2f}."
                ),
            )
        return CalibratedVerdict(
            verdict="MET",
            raw_label="MET",
            calibrated_probability=round(prob, 4),
            abstained=False,
        )

    # NOT_MET branch
    if not has_evidence_quote or prob < min_not_met_confidence:
        return CalibratedVerdict(
            verdict="UNKNOWN",
            raw_label="NOT_MET",
            calibrated_probability=round(prob, 4),
            abstained=True,
            abstention_reason="Insufficient confidence or missing evidence for NOT_MET verdict.",
        )

    return CalibratedVerdict(
        verdict="NOT_MET",
        raw_label="NOT_MET",
        calibrated_probability=round(prob, 4),
        abstained=False,
    )
