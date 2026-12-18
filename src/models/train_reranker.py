"""Fine-tune a PyTorch Transformer Cross-Encoder with hard negatives and LOGO-CV."""

from __future__ import annotations

import json
import math
from pathlib import Path

import mlflow
import pandas as pd
import torch
from sentence_transformers import CrossEncoder
from torch.utils.data import DataLoader, Dataset

from src.evaluation.run_eval import (
    CASES_FILE,
    SHEET_FILE,
    TRIALS_FILE,
    VALID,
    build_rankers,
    load_grades,
    make_row,
)
from src.models.mine_negatives import mine_weak_pairs
from src.ranking.dataset import summarize_criteria
from src.retrieval.bm25_search import BM25Searcher
from src.retrieval.filters import eligible_mask, filter_ranking
from src.retrieval.rerank import MAX_LENGTH, rerank, trial_text

BASE_MODEL = "BAAI/bge-reranker-base"
CRITERIA_FILE = Path("data/processed/criteria.parquet")
MODEL_OUT = Path("models/reranker-bge-ft")
RESULTS_OUT = Path("eval/reranker_ft_results.json")
GRADE_TO_TARGET = {"0": 0.0, "1": 0.7, "2": 1.0}


class PairDataset(Dataset):
    """PyTorch Dataset holding (query, trial_text, target_score) examples."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.queries = df["query"].tolist()
        self.texts = df["text"].tolist()
        self.targets = df["target"].astype(float).tolist()

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> tuple[str, str, float]:
        return self.queries[idx], self.texts[idx], self.targets[idx]


def _freeze_lower_layers(model: torch.nn.Module, keep_top: int = 4) -> None:
    """Freeze lower Transformer encoder blocks so only top layers + head adapt."""
    backbone = getattr(model, "roberta", None) or getattr(model, "bert", None)
    if backbone is not None and hasattr(backbone, "encoder"):
        layers = backbone.encoder.layer
        for layer in layers[: max(0, len(layers) - keep_top)]:
            for param in layer.parameters():
                param.requires_grad = False


def finetune_cross_encoder(
    train_df: pd.DataFrame,
    model_name: str = BASE_MODEL,
    epochs: int = 2,
    batch_size: int = 8,
    lr: float = 3e-5,
    ce: CrossEncoder | None = None,
) -> tuple[CrossEncoder, list[float]]:
    """Fine-tune top Transformer layers + head with BCEWithLogitsLoss on CPU."""
    torch.manual_seed(42)
    if ce is None:
        ce = CrossEncoder(model_name, device="cpu", max_length=MAX_LENGTH)
    assert ce.model is not None
    model = ce.model.float()
    _freeze_lower_layers(model, keep_top=4)
    tokenizer = ce.tokenizer
    model.train()

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    loader = DataLoader(PairDataset(train_df), batch_size=batch_size, shuffle=True)

    epoch_losses: list[float] = []
    for _ in range(epochs):
        total_loss = 0.0
        for queries, texts, targets in loader:
            encoded = tokenizer(
                list(queries),
                list(texts),
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            labels = targets.detach().clone().to(dtype=torch.float32).unsqueeze(1)
            optimizer.zero_grad()
            logits = model(**encoded).logits
            loss = loss_fn(logits, labels)
            batch_loss = float(loss.item())
            if not math.isfinite(batch_loss):
                raise FloatingPointError("Non-finite training loss encountered")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            total_loss += batch_loss * len(targets)
        epoch_losses.append(total_loss / max(len(train_df), 1))

    model.eval()
    return ce, epoch_losses


def _as_scorer(ce: CrossEncoder):
    assert ce.model is not None
    ce.model.float()

    def score(pairs: list[tuple[str, str]]) -> list[float]:
        preds = ce.predict(pairs, batch_size=16, show_progress_bar=False)
        return [float(s) for s in preds]

    return score


def main() -> None:
    cases_list = json.loads(CASES_FILE.read_text())
    cases = {c["id"]: c for c in cases_list}
    sheet = pd.read_csv(SHEET_FILE, dtype=str, keep_default_na=False)
    complete = sorted(
        str(c) for c, g in sheet.groupby("case_id") if g["label"].isin(VALID).all()
    )
    trials = pd.read_parquet(TRIALS_FILE).reset_index(drop=True)
    texts = {
        n: trial_text(t, c, k)
        for n, t, c, k in zip(
            trials["nct_id"],
            trials["title"],
            trials["conditions"],
            trials["criteria_text"],
        )
    }

    gold = sheet[sheet["case_id"].isin(complete) & sheet["label"].isin(VALID)].copy()
    gold["query"] = gold["patient"]
    gold["text"] = gold["nct_id"].map(texts)
    gold["target"] = gold["label"].map(GRADE_TO_TARGET)

    crit_summary = summarize_criteria(pd.read_parquet(CRITERIA_FILE))
    mined = mine_weak_pairs(
        cases_list,
        trials,
        crit_summary,
        BM25Searcher(trials),
        exclude_case_ids={str(c) for c in complete},
    )

    rankers = build_rankers(trials)
    grades = load_grades(sheet)
    base_ce = CrossEncoder(BASE_MODEL, device="cpu", max_length=MAX_LENGTH)
    base_scorer = _as_scorer(base_ce)

    rows: list[dict[str, object]] = []
    fold_losses: dict[str, list[float]] = {}

    for held_out in complete:
        train_gold = gold[gold["case_id"] != held_out][["query", "text", "target"]]
        train_df = pd.concat(
            [train_gold, mined[["query", "text", "target"]]], ignore_index=True
        )
        ft_ce, losses = finetune_cross_encoder(train_df)
        fold_losses[str(held_out)] = [round(x, 4) for x in losses]
        ft_scorer = _as_scorer(ft_ce)

        case = cases[str(held_out)]
        query = case["query"]
        case_grades = grades[held_out]
        n_relevant = sum(1 for g in case_grades.values() if g >= 1)
        mask = eligible_mask(trials, case["age"], case["sex"])
        allowed = {str(x) for x in trials.loc[mask, "nct_id"]}
        kept = filter_ranking(rankers["hybrid"](query), allowed)

        base_ranked = rerank(query, kept, texts, base_scorer, top=50)
        ft_ranked = rerank(query, kept, texts, ft_scorer, top=50)

        rows.append(
            make_row(held_out, "long", "bge-base", n_relevant, base_ranked, case_grades)
        )
        rows.append(
            make_row(held_out, "long", "bge-finetuned", n_relevant, ft_ranked, case_grades)
        )
        print(f"Finished fold {held_out!s} | losses: {fold_losses[str(held_out)]}", flush=True)

    res_df = pd.DataFrame(rows)
    print("\nPyTorch Cross-Encoder LOGO-CV Comparison (k=10):\n")
    print(res_df.to_string(index=False, float_format="{:.3f}".format))

    summary = (
        res_df.groupby("retriever")[["recall", "ndcg", "mrr"]]
        .mean()
        .reset_index()
    )
    print("\nMacro Averages across held-out patients:\n")
    print(summary.to_string(index=False, float_format="{:.3f}".format))

    full_train = pd.concat(
        [gold[["query", "text", "target"]], mined[["query", "text", "target"]]],
        ignore_index=True,
    )
    final_ce, final_losses = finetune_cross_encoder(full_train)
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    final_ce.save(str(MODEL_OUT))

    mlflow.set_experiment("clinicaltrial-navigator-dl-reranker")
    with mlflow.start_run(run_name="bge-cross-encoder-pytorch-ft"):
        mlflow.log_params(
            {
                "base_model": BASE_MODEL,
                "epochs": 2,
                "batch_size": 8,
                "lr": 3e-5,
                "frozen_lower_layers": 8,
                "train_pairs_total": len(full_train),
                "mined_pairs": len(mined),
            }
        )
        ft_macro = summary.set_index("retriever").loc["bge-finetuned"]
        mlflow.log_metrics(
            {
                "macro_recall_at_10": float(str(ft_macro["recall"])),
                "macro_ndcg_at_10": float(str(ft_macro["ndcg"])),
                "macro_mrr": float(str(ft_macro["mrr"])),
                "final_train_loss": float(final_losses[-1]),
            }
        )
        RESULTS_OUT.write_text(
            json.dumps(
                {
                    "per_case": rows,
                    "macro": summary.to_dict(orient="records"),
                    "fold_losses": fold_losses,
                },
                indent=2,
            )
            + "\n"
        )
        mlflow.log_artifact(str(RESULTS_OUT))


if __name__ == "__main__":
    main()
