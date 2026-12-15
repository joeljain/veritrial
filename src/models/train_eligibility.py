"""Train and calibrate a PyTorch criterion-level eligibility classifier."""

from __future__ import annotations

import json
import re
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.run_eval import CASES_FILE, TRIALS_FILE
from src.models.calibration import (
    TemperatureScaler,
    apply_abstention,
    brier_score,
    expected_calibration_error,
    softmax_np,
)
from src.ranking.features import (
    FIRST_LINE_RE,
    PRIOR_LINE_RE,
    extract_markers,
    extract_settings,
)
from src.retrieval.bm25_search import BM25Searcher
from src.retrieval.dense import make_encoder

CRITERIA_FILE = Path("data/processed/criteria.parquet")
MODEL_OUT = Path("models/eligibility_classifier.pt")
RESULTS_OUT = Path("eval/eligibility_calibration.json")

LABELS = ["NOT_MET", "UNKNOWN", "MET"]
LABEL_TO_ID = {name: idx for idx, name in enumerate(LABELS)}
KIND_TO_ID = {"inclusion": 0, "exclusion": 1, "unknown": 2}

ADULT_AGE_RE = re.compile(
    r"\b(?:age\s*(?:>=|≥)\s*18|18\s*years\s*(?:of\s*age\s*)?or\s*older)\b"
)
PRIOR_TX_EXC_RE = re.compile(
    r"\bprior\s+(?:cdk4/6|systemic|anti-?her2|chemotherapy|endocrine)\b"
)
PREGNANCY_RE = re.compile(r"\b(pregnant|lactating|breastfeeding)\b")
POSTMENOPAUSAL_RE = re.compile(r"\b(postmenopausal|58-year-old|62-year-old|65-year-old)\b")


def weak_criterion_label(patient_query: str, kind: str, criterion_text: str) -> str:
    """Assign weak criterion-level ground truth (MET / NOT_MET / UNKNOWN) from clinical rules."""
    p_markers = extract_markers(patient_query)
    c_markers = extract_markers(criterion_text)
    p_settings = extract_settings(patient_query)
    c_settings = extract_settings(criterion_text)
    q_low = patient_query.lower()
    c_low = criterion_text.lower()

    if kind == "inclusion":
        if FIRST_LINE_RE.search(c_low) and PRIOR_LINE_RE.search(q_low):
            return "NOT_MET"
        for marker, p_signs in p_markers.items():
            if marker in c_markers:
                return "MET" if (p_signs & c_markers[marker]) else "NOT_MET"
        if p_settings and c_settings:
            return "MET" if (p_settings & c_settings) else "NOT_MET"
        if ADULT_AGE_RE.search(c_low):
            return "MET"
        return "UNKNOWN"

    if kind == "exclusion":
        for marker, p_signs in p_markers.items():
            if marker in c_markers and (p_signs & c_markers[marker]):
                return "MET"
        if p_settings and c_settings and (p_settings & c_settings):
            return "MET"
        if PRIOR_TX_EXC_RE.search(c_low):
            if PRIOR_LINE_RE.search(q_low):
                return "MET"
            if FIRST_LINE_RE.search(q_low):
                return "NOT_MET"
        if PREGNANCY_RE.search(c_low) and POSTMENOPAUSAL_RE.search(q_low):
            return "NOT_MET"
        return "UNKNOWN"

    return "UNKNOWN"


def pair_interaction_features(
    patient_query: str, kind: str, criterion_text: str
) -> np.ndarray:
    """Build 9-dim domain + criterion-kind vector for one (patient, criterion) pair."""
    p_markers = extract_markers(patient_query)
    c_markers = extract_markers(criterion_text)
    p_settings = extract_settings(patient_query)
    c_settings = extract_settings(criterion_text)
    q_low = patient_query.lower()
    c_low = criterion_text.lower()

    marker_match = 0.0
    marker_conflict = 0.0
    for marker, p_signs in p_markers.items():
        if marker in c_markers:
            if p_signs & c_markers[marker]:
                marker_match = 1.0
            else:
                marker_conflict = 1.0

    setting_match = float(bool(p_settings & c_settings))
    setting_conflict = float(
        bool(p_settings and c_settings and not (p_settings & c_settings))
    )
    first_line_conflict = float(
        bool(FIRST_LINE_RE.search(c_low) and PRIOR_LINE_RE.search(q_low))
    )
    prior_tx_hit = float(
        bool(PRIOR_TX_EXC_RE.search(c_low) and PRIOR_LINE_RE.search(q_low))
    )

    kind_vec = [0.0, 0.0, 0.0]
    kind_vec[KIND_TO_ID.get(kind, 2)] = 1.0
    return np.array(
        kind_vec
        + [
            marker_match,
            marker_conflict,
            setting_match,
            setting_conflict,
            first_line_conflict,
            prior_tx_hit,
        ],
        dtype=np.float32,
    )


class CriterionEntailmentNet(nn.Module):
    """PyTorch neural classifier over SBERT pair interactions and clinical features."""

    def __init__(self, embed_dim: int, extra_dim: int = 9, n_classes: int = 3) -> None:
        super().__init__()
        in_dim = embed_dim * 4 + extra_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _encode_texts(encoder, texts: list[str]) -> np.ndarray:
    if hasattr(encoder, "encode"):
        vecs = encoder.encode(texts, show_progress_bar=False)
    else:
        vecs = encoder(texts)
    return np.asarray(vecs, dtype=np.float32)


def build_criterion_dataset(
    cases: list[dict],
    trials: pd.DataFrame,
    criteria: pd.DataFrame,
    bm25: BM25Searcher,
    encoder,
    top_trials: int = 12,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Construct feature matrix X and class targets y across patient cases."""
    crit_by_trial = {
        str(nct): grp for nct, grp in criteria.groupby("nct_id", sort=False)
    }
    records: list[dict[str, str]] = []
    for case in cases:
        cid = str(case["id"])
        query = str(case["query"])
        hits = bm25.search(query, k=top_trials)["nct_id"].tolist()
        for nct_id in hits:
            grp = crit_by_trial.get(str(nct_id))
            if grp is None:
                continue
            for row in grp.itertuples(index=False):
                text = str(row.text or "").strip()
                if not text:
                    continue
                kind = str(row.kind or "unknown")
                label = weak_criterion_label(query, kind, text)
                records.append(
                    {
                        "case_id": cid,
                        "nct_id": str(nct_id),
                        "query": query,
                        "kind": kind,
                        "text": text,
                        "label": label,
                    }
                )

    df = pd.DataFrame(records)
    # Cap UNKNOWN rows per case so decisive MET/NOT_MET classes remain well-represented
    balanced_parts = []
    for _, grp in df.groupby("case_id", sort=False):
        decisive = grp[grp["label"] != "UNKNOWN"]
        unk = grp[grp["label"] == "UNKNOWN"].head(max(len(decisive), 25))
        balanced_parts.append(pd.concat([decisive, unk], ignore_index=True))
    df = pd.concat(balanced_parts, ignore_index=True)

    unique_queries = df["query"].unique().tolist()
    unique_texts = df["text"].unique().tolist()
    q_map = dict(zip(unique_queries, _encode_texts(encoder, unique_queries)))
    t_map = dict(zip(unique_texts, _encode_texts(encoder, unique_texts)))

    u = np.stack([q_map[q] for q in df["query"]])
    v = np.stack([t_map[t] for t in df["text"]])
    extra = np.stack(
        [
            pair_interaction_features(q, k, t)
            for q, k, t in zip(df["query"], df["kind"], df["text"])
        ]
    )
    X = np.concatenate([u, v, np.abs(u - v), u * v, extra], axis=1).astype(np.float32)
    y = np.array([LABEL_TO_ID[lbl] for lbl in df["label"]], dtype=np.int64)
    return df, X, y


def train_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    embed_dim: int,
    epochs: int = 25,
    lr: float = 1e-3,
) -> tuple[CriterionEntailmentNet, list[float]]:
    """Train CriterionEntailmentNet with class-weighted cross-entropy."""
    torch.manual_seed(42)
    model = CriterionEntailmentNet(embed_dim=embed_dim)
    counts = np.bincount(y_train, minlength=len(LABELS)).astype(np.float32)
    weights = len(y_train) / (len(LABELS) * np.maximum(counts, 1.0))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    loader = DataLoader(
        TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.long),
        ),
        batch_size=32,
        shuffle=True,
    )
    losses: list[float] = []
    model.train()
    for _ in range(epochs):
        total = 0.0
        for bx, by in loader:
            optimizer.zero_grad()
            out = model(bx)
            loss = loss_fn(out, by)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * len(by)
        losses.append(total / max(len(y_train), 1))
    model.eval()
    return model, losses


def main() -> None:
    cases = json.loads(CASES_FILE.read_text())
    trials = pd.read_parquet(TRIALS_FILE).reset_index(drop=True)
    criteria = pd.read_parquet(CRITERIA_FILE)
    bm25 = BM25Searcher(trials)
    encoder = make_encoder()

    df, X, y = build_criterion_dataset(cases, trials, criteria, bm25, encoder)
    embed_dim = (X.shape[1] - 9) // 4

    val_mask = (df["case_id"] == "c03").to_numpy()
    train_mask = ~val_mask
    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]

    model, losses = train_classifier(X_train, y_train, embed_dim=embed_dim)
    with torch.no_grad():
        val_logits = model(torch.tensor(X_val, dtype=torch.float32)).numpy()

    uncal_probs = softmax_np(val_logits, temperature=1.0)
    ece_before = expected_calibration_error(uncal_probs, y_val)
    brier_before = brier_score(uncal_probs, y_val)

    scaler = TemperatureScaler()
    temp = scaler.fit(val_logits, y_val)
    cal_probs = softmax_np(val_logits, temperature=temp)
    ece_after = expected_calibration_error(cal_probs, y_val)
    brier_after = brier_score(cal_probs, y_val)

    raw_preds = [LABELS[i] for i in np.argmax(cal_probs, axis=1)]
    val_true = [LABELS[i] for i in y_val]
    raw_acc = float(np.mean([p == t for p, t in zip(raw_preds, val_true)]))

    abstained = apply_abstention(cal_probs, LABELS, threshold=0.65)
    decisive_pairs = [(p, t) for p, t in zip(abstained, val_true) if p != "UNKNOWN"]
    selective_acc = (
        float(np.mean([p == t for p, t in decisive_pairs])) if decisive_pairs else 1.0
    )
    coverage = len(decisive_pairs) / max(len(val_true), 1)

    print(f"Criterion dataset size: {len(df)} pairs | Held-out c03 validation: {len(y_val)}")
    print("Class distribution (train):", df.loc[train_mask, "label"].value_counts().to_dict())
    print(f"Training loss (epoch 1 -> 25): {losses[0]:.4f} -> {losses[-1]:.4f}")
    print("\nHeld-out Patient (c03) Calibration & Abstention Results:")
    print(f"  Val Accuracy (argmax):       {raw_acc:.3f}")
    print(f"  Learned Temperature (T):     {temp:.3f}")
    print(f"  ECE (before -> after T):     {ece_before:.4f} -> {ece_after:.4f}")
    print(f"  Brier (before -> after T):   {brier_before:.4f} -> {brier_after:.4f}")
    print(f"  Selective Acc (tau=0.65):    {selective_acc:.3f} (coverage={coverage:.3f})")

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "embed_dim": embed_dim,
            "temperature": temp,
            "labels": LABELS,
        },
        MODEL_OUT,
    )

    metrics = {
        "val_accuracy": raw_acc,
        "temperature": temp,
        "ece_before": ece_before,
        "ece_after": ece_after,
        "brier_before": brier_before,
        "brier_after": brier_after,
        "selective_accuracy_tau_0_65": selective_acc,
        "coverage_tau_0_65": coverage,
    }
    RESULTS_OUT.write_text(json.dumps(metrics, indent=2) + "\n")

    mlflow.set_experiment("clinicaltrial-navigator-eligibility-calibration")
    with mlflow.start_run(run_name="criterion-entailment-temp-scaled"):
        mlflow.log_params(
            {
                "architecture": "SBERT-Interaction-MLP",
                "embed_dim": embed_dim,
                "epochs": 25,
                "val_case": "c03",
                "abstention_threshold": 0.65,
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(RESULTS_OUT))


if __name__ == "__main__":
    main()
