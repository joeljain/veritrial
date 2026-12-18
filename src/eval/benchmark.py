"""Evaluation metrics for retrieval, ranking, calibration, abstention, OCR, and RAG."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class BenchmarkSummary:
    """Aggregated evaluation metrics across retrieval, ranking, calibration, and NLP."""

    recall_at_k: float
    mrr: float
    ndcg_at_k: float
    criterion_f1: float
    ece: float
    brier_score: float
    selective_coverage: float
    selective_accuracy: float
    ocr_cer: float
    ocr_wer: float
    citation_accuracy: float


def compute_recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int = 5) -> float:
    if not relevant_ids or k <= 0:
        return 0.0
    top_k = retrieved_ids[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return round(hits / len(relevant_ids), 4)


def compute_mrr(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            return round(1.0 / rank, 4)
    return 0.0


def compute_ndcg_at_k(relevances: list[float], k: int = 5) -> float:
    if not relevances or k <= 0:
        return 0.0
    sliced = relevances[:k]
    dcg = sum(
        (2.0**rel - 1.0) / math.log2(idx + 2)
        for idx, rel in enumerate(sliced)
    )
    ideal = sorted(sliced, reverse=True)
    idcg = sum(
        (2.0**rel - 1.0) / math.log2(idx + 2)
        for idx, rel in enumerate(ideal)
    )
    if idcg <= 0.0:
        return 0.0
    return round(dcg / idcg, 4)


def compute_binary_f1(y_true: list[bool], y_pred: list[bool]) -> float:
    tp = sum(1 for t, p in zip(y_true, y_pred, strict=False) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred, strict=False) if not t and p)
    fn = sum(1 for t, p in zip(y_true, y_pred, strict=False) if t and not p)
    denom = 2 * tp + fp + fn
    if denom == 0:
        return 0.0
    return round((2 * tp) / denom, 4)


def compute_ece_and_brier(
    probs: list[float],
    labels: list[int],
    n_bins: int = 5,
) -> tuple[float, float]:
    if not probs or len(probs) != len(labels):
        return 0.0, 0.0
    n = len(probs)
    brier = sum((p - y) ** 2 for p, y in zip(probs, labels, strict=False)) / n

    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        indices = [
            i
            for i, p in enumerate(probs)
            if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)
        ]
        if not indices:
            continue
        avg_conf = sum(probs[i] for i in indices) / len(indices)
        avg_acc = sum(labels[i] for i in indices) / len(indices)
        ece += (len(indices) / n) * abs(avg_acc - avg_conf)

    return round(ece, 4), round(brier, 4)


def compute_selective_metrics(
    correct: list[bool],
    abstained: list[bool],
) -> tuple[float, float]:
    if not correct or len(correct) != len(abstained):
        return 0.0, 0.0
    answered = [c for c, ab in zip(correct, abstained, strict=False) if not ab]
    coverage = round(len(answered) / len(correct), 4)
    if not answered:
        return coverage, 0.0
    acc = round(sum(1 for c in answered if c) / len(answered), 4)
    return coverage, acc


def _edit_distance(seq_a: list[str], seq_b: list[str]) -> int:
    m, n = len(seq_a), len(seq_b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            temp = dp[j]
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[n]


def compute_cer_wer(reference: str, hypothesis: str) -> tuple[float, float]:
    ref_chars = list(reference)
    hyp_chars = list(hypothesis)
    cer = (
        round(_edit_distance(ref_chars, hyp_chars) / max(len(ref_chars), 1), 4)
        if ref_chars
        else 0.0
    )

    ref_words = reference.split()
    hyp_words = hypothesis.split()
    wer = (
        round(_edit_distance(ref_words, hyp_words) / max(len(ref_words), 1), 4)
        if ref_words
        else 0.0
    )
    return cer, wer


def compute_citation_accuracy(
    cited_spans: list[str],
    source_text: str,
) -> float:
    if not cited_spans:
        return 0.0
    haystack = " ".join(source_text.lower().split())
    grounded = sum(
        1 for span in cited_spans if span.strip() and " ".join(span.lower().split()) in haystack
    )
    return round(grounded / len(cited_spans), 4)


def evaluate_suite(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    relevances: list[float],
    y_true: list[bool],
    y_pred: list[bool],
    probs: list[float],
    labels: list[int],
    correct: list[bool],
    abstained: list[bool],
    ocr_ref: str,
    ocr_hyp: str,
    cited_spans: list[str],
    source_text: str,
    k: int = 5,
) -> BenchmarkSummary:
    ece, brier = compute_ece_and_brier(probs, labels)
    cov, sel_acc = compute_selective_metrics(correct, abstained)
    cer, wer = compute_cer_wer(ocr_ref, ocr_hyp)
    return BenchmarkSummary(
        recall_at_k=compute_recall_at_k(retrieved_ids, relevant_ids, k=k),
        mrr=compute_mrr(retrieved_ids, relevant_ids),
        ndcg_at_k=compute_ndcg_at_k(relevances, k=k),
        criterion_f1=compute_binary_f1(y_true, y_pred),
        ece=ece,
        brier_score=brier,
        selective_coverage=cov,
        selective_accuracy=sel_acc,
        ocr_cer=cer,
        ocr_wer=wer,
        citation_accuracy=compute_citation_accuracy(cited_spans, source_text),
    )
