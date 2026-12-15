import numpy as np

from src.models.calibration import (
    TemperatureScaler,
    apply_abstention,
    brier_score,
    expected_calibration_error,
    softmax_np,
)
from src.models.train_eligibility import (
    CriterionEntailmentNet,
    pair_interaction_features,
    train_classifier,
    weak_criterion_label,
)


def test_temperature_scaling_reduces_overconfident_ece():
    rng = np.random.default_rng(7)
    labels = rng.integers(0, 3, size=120)
    # Deliberately overconfident logits (high magnitude with ~25% label noise)
    logits = np.zeros((120, 3), dtype=np.float32)
    for i, y in enumerate(labels):
        chosen = y if rng.random() > 0.25 else int((y + 1) % 3)
        logits[i, chosen] = 6.0

    ece_before = expected_calibration_error(softmax_np(logits, 1.0), labels)
    scaler = TemperatureScaler()
    temp = scaler.fit(logits, labels)
    cal_probs = softmax_np(logits, temp)
    ece_after = expected_calibration_error(cal_probs, labels)

    assert temp > 1.0
    assert ece_after < ece_before
    assert brier_score(cal_probs, labels) < brier_score(softmax_np(logits, 1.0), labels)


def test_apply_abstention_downgrades_uncertain_predictions_to_unknown():
    probs = np.array([[0.85, 0.10, 0.05], [0.45, 0.30, 0.25]])
    preds = apply_abstention(probs, ["NOT_MET", "UNKNOWN", "MET"], threshold=0.65)
    assert preds == ["NOT_MET", "UNKNOWN"]


def test_weak_criterion_label_and_model_forward_pass():
    q = "52-year-old postmenopausal woman with HER2-positive metastatic breast cancer"
    assert weak_criterion_label(q, "inclusion", "HER2-positive breast cancer") == "MET"
    assert weak_criterion_label(q, "inclusion", "HER2-negative breast cancer") == "NOT_MET"
    assert weak_criterion_label(q, "exclusion", "Pregnant or lactating women") == "NOT_MET"
    assert weak_criterion_label(q, "inclusion", "Adequate hepatic function") == "UNKNOWN"

    vec = pair_interaction_features(q, "inclusion", "HER2-positive breast cancer")
    assert vec.shape == (9,)

    rng = np.random.default_rng(0)
    X = rng.normal(size=(24, 25)).astype(np.float32)
    y = np.array([0, 1, 2] * 8, dtype=np.int64)
    model, losses = train_classifier(X, y, embed_dim=4, epochs=3)
    assert isinstance(model, CriterionEntailmentNet)
    assert len(losses) == 3
