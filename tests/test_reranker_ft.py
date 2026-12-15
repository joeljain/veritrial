import math

import pandas as pd
import torch
from transformers import BertConfig, BertForSequenceClassification

from src.models.mine_negatives import is_hard_negative
from src.models.train_reranker import PairDataset, finetune_cross_encoder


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


def test_finetune_casts_fp16_to_fp32_and_avoids_nan_loss():
    cfg = BertConfig(
        vocab_size=16,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_labels=1,
    )

    class DummyCE:
        def __init__(self) -> None:
            self.model = BertForSequenceClassification(cfg).half()

        def tokenizer(self, queries, texts, **kwargs):
            n = len(queries)
            return {
                "input_ids": torch.ones((n, 4), dtype=torch.long),
                "attention_mask": torch.ones((n, 4), dtype=torch.long),
            }

    df = pd.DataFrame(
        {
            "query": ["q1", "q2", "q3", "q4"],
            "text": ["t1", "t2", "t3", "t4"],
            "target": [1.0, 0.0, 0.7, 0.0],
        }
    )
    _, losses = finetune_cross_encoder(df, epochs=2, batch_size=2, ce=DummyCE())  # type: ignore[arg-type]
    assert len(losses) == 2
    assert all(math.isfinite(loss) for loss in losses)
