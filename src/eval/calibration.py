"""Post-hoc probability calibration, ECE, Brier score, and risk-coverage AURC."""
from __future__ import annotations

import math
from typing import Iterable, Sequence


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _logit(p: float, eps: float = 1e-6) -> float:
    p = min(max(p, eps), 1.0 - eps)
    return math.log(p / (1.0 - p))


def fit_temperature(probs: Sequence[float], labels: Sequence[int]) -> float:
    """Grid-search temperature T > 0 on validation probabilities minimizing NLL."""
    if not probs or len(probs) != len(labels):
        return 1.0
    logits = [_logit(p) for p in probs]
    best_t = 1.0
    best_nll = float("inf")
    for step in range(5, 101):  # T in [0.25, 5.0]
        t = step * 0.05
        nll = 0.0
        for z, y in zip(logits, labels):
            p = min(max(_sigmoid(z / t), 1e-7), 1.0 - 1e-7)
            nll -= y * math.log(p) + (1 - y) * math.log(1.0 - p)
        if nll < best_nll:
            best_nll = nll
            best_t = t
    return round(best_t, 4)


def apply_temperature(probs: Sequence[float], temperature: float) -> list[float]:
    t = max(temperature, 1e-3)
    return [round(_sigmoid(_logit(p) / t), 6) for p in probs]


def compute_brier(probs: Sequence[float], labels: Sequence[int]) -> float:
    if not probs:
        return 0.0
    return round(sum((p - y) ** 2 for p, y in zip(probs, labels)) / len(probs), 6)


def compute_ece(
    probs: Sequence[float], labels: Sequence[int], n_bins: int = 10
) -> float:
    if not probs:
        return 0.0
    n = len(probs)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [
            i for i, p in enumerate(probs)
            if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)
        ]
        if not idx:
            continue
        avg_conf = sum(probs[i] for i in idx) / len(idx)
        avg_acc = sum(labels[i] for i in idx) / len(idx)
        ece += (len(idx) / n) * abs(avg_acc - avg_conf)
    return round(ece, 6)


def compute_aurc(confidences: Sequence[float], correct: Sequence[int]) -> float:
    """Area Under the Risk-Coverage Curve (lower is better)."""
    if not confidences:
        return 0.0
    ranked = sorted(zip(confidences, correct), key=lambda x: x[0], reverse=True)
    cum_errors = 0
    risks = []
    for k, (_, is_ok) in enumerate(ranked, start=1):
        cum_errors += 0 if is_ok else 1
        risks.append(cum_errors / k)
    return round(sum(risks) / len(risks), 6)


def calibrate_and_report(
    probs: Iterable[float], labels: Iterable[int], n_bins: int = 10
) -> dict[str, float]:
    p_list = [float(p) for p in probs]
    y_list = [int(y) for y in labels]
    raw_conf = [max(p, 1.0 - p) for p in p_list]
    raw_ok = [int((p >= 0.5) == bool(y)) for p, y in zip(p_list, y_list)]

    temp = fit_temperature(p_list, y_list)
    cal_p = apply_temperature(p_list, temp)
    cal_conf = [max(p, 1.0 - p) for p in cal_p]
    cal_ok = [int((p >= 0.5) == bool(y)) for p, y in zip(cal_p, y_list)]

    return {
        "temperature": temp,
        "ece_raw": compute_ece(p_list, y_list, n_bins=n_bins),
        "ece_calibrated": compute_ece(cal_p, y_list, n_bins=n_bins),
        "brier_raw": compute_brier(p_list, y_list),
        "brier_calibrated": compute_brier(cal_p, y_list),
        "aurc_raw": compute_aurc(raw_conf, raw_ok),
        "aurc_calibrated": compute_aurc(cal_conf, cal_ok),
    }
