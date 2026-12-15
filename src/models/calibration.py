"""Post-hoc temperature scaling, ECE, Brier score, and confidence abstention."""

from __future__ import annotations

import itertools

import numpy as np
import torch
from torch import nn


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Compute numerically stable temperature-scaled softmax probabilities."""
    scaled = logits / max(temperature, 1e-6)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def expected_calibration_error(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 10
) -> float:
    """Compute binned Expected Calibration Error (ECE) over top-1 confidences."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    if n == 0:
        return 0.0
    for low, high in itertools.pairwise(bin_edges):
        if low == 0.0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(
                float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask]))
            )
    return float(ece)


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Compute multi-class Brier score (mean squared error of probability vectors)."""
    if len(labels) == 0:
        return 0.0
    one_hot = np.eye(probs.shape[1])[labels]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


class TemperatureScaler(nn.Module):
    """Learn a single positive temperature parameter T on validation logits."""

    def __init__(self) -> None:
        super().__init__()
        self.log_temp = nn.Parameter(torch.zeros(1))

    @property
    def temperature(self) -> float:
        return float(torch.exp(self.log_temp).item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / torch.exp(self.log_temp)

    def fit(self, val_logits: np.ndarray, val_labels: np.ndarray) -> float:
        """Optimize log_temp with LBFGS to minimize validation cross-entropy."""
        logits_t = torch.tensor(val_logits, dtype=torch.float32)
        labels_t = torch.tensor(val_labels, dtype=torch.long)
        nll = nn.CrossEntropyLoss()
        optimizer = torch.optim.LBFGS([self.log_temp], lr=0.05, max_iter=100)

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            loss = nll(self.forward(logits_t), labels_t)
            loss.backward()
            return loss

        optimizer.step(closure)
        return self.temperature


def apply_abstention(
    probs: np.ndarray,
    label_names: list[str],
    threshold: float = 0.65,
    abstain_label: str = "UNKNOWN",
) -> list[str]:
    """Return predicted class labels, abstaining to abstain_label when max prob < threshold."""
    preds: list[str] = []
    for row in probs:
        best_idx = int(np.argmax(row))
        if float(row[best_idx]) < threshold:
            preds.append(abstain_label)
        else:
            preds.append(label_names[best_idx])
    return preds
