"""Train and evaluate LightGBM LambdaMART with Leave-One-Patient-Out CV and SHAP."""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import shap

from src.evaluation.run_eval import (
    CASES_FILE,
    SHEET_FILE,
    TRIALS_FILE,
    VALID,
    build_rankers,
    load_grades,
    make_row,
)
from src.ranking.dataset import FEATURE_COLS, build_feature_table, summarize_criteria
from src.retrieval.bm25_search import BM25Searcher
from src.retrieval.filters import eligible_mask, filter_ranking
from src.retrieval.rerank import make_scorer, rerank, trial_text

CRITERIA_FILE = Path("data/processed/criteria.parquet")
RESULTS_OUT = Path("eval/ltr_results.json")
LTR_MODEL_OUT = Path("models/ltr_lambdamart.txt")


def fit_lambdarank(train_df: pd.DataFrame) -> lgb.LGBMRanker:
    """Fit a shallow LambdaMART ranker suited for small group-wise training sets."""
    ordered = train_df.sort_values("case_id").reset_index(drop=True)
    groups = ordered.groupby("case_id", sort=False).size().tolist()
    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        ndcg_eval_at=[10],
        n_estimators=40,
        learning_rate=0.05,
        num_leaves=7,
        min_child_samples=5,
        subsample_for_bin=200,
        random_state=42,
        verbose=-1,
    )
    model.fit(ordered[FEATURE_COLS], ordered["label"].astype(int), group=groups)
    return model


def compute_shap_importance(model: lgb.LGBMRanker, X: pd.DataFrame) -> dict[str, float]:
    """Return mean |SHAP| feature attribution sorted descending."""
    explainer = shap.TreeExplainer(model)
    vals = np.asarray(explainer.shap_values(X))
    if vals.ndim == 3:
        vals = vals[0]
    means = np.abs(vals).mean(axis=0)
    pairs = sorted(zip(FEATURE_COLS, means), key=lambda x: -x[1])
    return {feat: float(val) for feat, val in pairs}


def main() -> None:
    cases = {c["id"]: c for c in json.loads(CASES_FILE.read_text())}
    sheet = pd.read_csv(SHEET_FILE, dtype=str, keep_default_na=False)
    complete = sorted(
        str(c) for c, g in sheet.groupby("case_id") if g["label"].isin(VALID).all()
    )
    labeled = sheet[sheet["case_id"].isin(complete) & sheet["label"].isin(VALID)].copy()

    trials = pd.read_parquet(TRIALS_FILE).reset_index(drop=True)
    criteria_summary = summarize_criteria(pd.read_parquet(CRITERIA_FILE))
    bm25 = BM25Searcher(trials)
    rankers = build_rankers(trials)
    scorer = make_scorer()
    texts = {
        n: trial_text(t, c, k)
        for n, t, c, k in zip(
            trials["nct_id"],
            trials["title"],
            trials["conditions"],
            trials["criteria_text"],
        )
    }

    gold_feats = build_feature_table(
        labeled[["case_id", "patient", "nct_id", "label"]].rename(
            columns={"patient": "query"}
        ),
        trials,
        criteria_summary,
        bm25,
        rankers["dense"],
        rankers["hybrid"],
        scorer,
    )

    grades = load_grades(sheet)
    rows: list[dict[str, object]] = []

    for held_out in complete:
        train_df = gold_feats[gold_feats["case_id"] != held_out]
        model = fit_lambdarank(train_df)

        case = cases[held_out]
        query = case["query"]
        case_grades = grades[held_out]
        n_relevant = sum(1 for g in case_grades.values() if g >= 1)

        mask = eligible_mask(trials, case["age"], case["sex"])
        allowed = set(trials.loc[mask, "nct_id"])
        kept = filter_ranking(rankers["hybrid"](query), allowed)
        ce_ranked = rerank(query, kept, texts, scorer, top=50)

        head, tail = kept[:50], kept[50:]
        cand_pairs = pd.DataFrame(
            {"case_id": [held_out] * len(head), "query": [query] * len(head), "nct_id": head}
        )
        cand_feats = build_feature_table(
            cand_pairs,
            trials,
            criteria_summary,
            bm25,
            rankers["dense"],
            rankers["hybrid"],
            scorer,
        )
        preds = model.predict(cand_feats[FEATURE_COLS])
        order = sorted(range(len(head)), key=lambda i: -float(preds[i]))
        ltr_ranked = [head[i] for i in order] + tail

        rows.append(
            make_row(held_out, "long", "hybrid+filter+rerank", n_relevant, ce_ranked, case_grades)
        )
        rows.append(
            make_row(held_out, "long", "hybrid+filter+ltr", n_relevant, ltr_ranked, case_grades)
        )

    res_df = pd.DataFrame(rows)
    print("\nLeave-One-Patient-Out CV Comparison (k=10):\n")
    print(res_df.to_string(index=False, float_format="{:.3f}".format))

    summary = (
        res_df.groupby("retriever")[["recall", "ndcg", "mrr"]]
        .mean()
        .reset_index()
    )
    print("\nMacro Averages across held-out patients:\n")
    print(summary.to_string(index=False, float_format="{:.3f}".format))

    full_model = fit_lambdarank(gold_feats)
    LTR_MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    full_model.booster_.save_model(str(LTR_MODEL_OUT))
    print(f"\nSaved LightGBM LambdaMART model to {LTR_MODEL_OUT}")
    shap_imp = compute_shap_importance(full_model, gold_feats[FEATURE_COLS])
    print("\nTop SHAP Feature Importances (mean |SHAP|):\n")
    for feat, val in list(shap_imp.items())[:8]:
        print(f"  {feat:22s} {val:.4f}")

    mlflow.set_experiment("clinicaltrial-navigator-ltr")
    with mlflow.start_run(run_name="lightgbm-lambdamart-logo-cv"):
        mlflow.log_params(
            {
                "objective": "lambdarank",
                "n_estimators": 40,
                "num_leaves": 7,
                "min_child_samples": 5,
                "n_features": len(FEATURE_COLS),
                "cv": "leave_one_patient_out",
            }
        )
        ltr_macro = summary.set_index("retriever").loc["hybrid+filter+ltr"]
        mlflow.log_metrics(
            {
                "macro_recall_at_10": float(str(ltr_macro["recall"])),
                "macro_ndcg_at_10": float(str(ltr_macro["ndcg"])),
                "macro_mrr": float(str(ltr_macro["mrr"])),
            }
        )
        RESULTS_OUT.write_text(
            json.dumps(
                {
                    "per_case": rows,
                    "macro": summary.to_dict(orient="records"),
                    "shap_importance": shap_imp,
                },
                indent=2,
            )
            + "\n"
        )
        mlflow.log_artifact(str(RESULTS_OUT))


if __name__ == "__main__":
    main()
