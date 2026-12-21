"""Full-corpus TREC CT 2021 (dev) & 2022 (locked test) ranking ablation (CPU-safe, resumable)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sqlite3
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch

from src.ranking.dataset import FEATURE_COLS
from src.ranking.features import clinical_features
from src.retrieval.dense import MODEL_NAME as DENSE_MODEL, QUERY_PREFIX
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.rerank import MAX_LENGTH as CE_MAX_LEN, MODEL_NAME as CE_BASE_MODEL, trial_text

DB_PATH = Path("data/trec/ct2021_fts.db")
EVAL_DIR = Path("eval/trec")
CACHE_DIR = Path("artifacts/trec_cache")
DEFAULT_OUT = Path("artifacts/trec_ct_ablation_results.json")

STOP = {
    "the", "and", "for", "with", "that", "this", "from", "was", "were", "are", "has",
    "have", "had", "not", "but", "his", "her", "she", "him", "who", "which", "been",
    "also", "into", "over", "after", "before", "about", "during", "then", "than",
    "more", "most", "other", "some", "any", "all", "can", "may", "will", "would",
    "could", "should", "one", "two", "three", "four", "five", "patient", "year",
    "years", "old", "day", "days", "week", "weeks", "month", "months", "time",
    "history", "presents", "presented", "reports", "reported", "denies", "denied",
    "normal", "negative", "positive", "mild", "moderate", "severe", "status",
    "known", "past", "ago", "since", "per", "due", "without", "associated", "no",
    "or", "near", "man", "woman", "male", "female", "clinic", "hospital", "today",
    "current", "currently", "recent", "recently", "including", "noted", "found",
    "well", "appears", "examination", "exam", "physical", "vital", "signs",
}

_EXC_SPLIT_RE = re.compile(r"\bexclusion\s+criteria\s*:?", re.IGNORECASE)
_ITEM_SPLIT_RE = re.compile(r"(?:\n+|;\s+|\s[-*]\s+)")


def free_mem(device: str) -> None:
    gc.collect()
    if device == "mps" and torch.backends.mps.is_available():
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def load_split(year: str) -> tuple[list[dict], dict[str, dict[str, int]]]:
    topics = json.loads((EVAL_DIR / f"topics_{year}.json").read_text(encoding="utf-8"))
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with (EVAL_DIR / f"qrels{year}.txt").open(encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 4:
                qrels[parts[0]][parts[2]] = int(parts[3])
    return topics, dict(qrels)


def split_eligibility(text: str) -> tuple[str, str, int, int]:
    raw = text or ""
    m = _EXC_SPLIT_RE.search(raw)
    if m:
        inc = raw[: m.start()].strip()
        exc = raw[m.end() :].strip()
    else:
        inc = raw.strip()
        exc = ""
    n_inc = sum(1 for seg in _ITEM_SPLIT_RE.split(inc) if len(seg.strip()) > 3)
    n_exc = sum(1 for seg in _ITEM_SPLIT_RE.split(exc) if len(seg.strip()) > 3)
    return inc, exc, n_inc, n_exc


def run_bm25_stage(
    year: str, topics: list[dict], max_terms: int = 40, top_k: int = 100
) -> tuple[dict[str, list[tuple[str, float]]], float]:
    cache_file = CACHE_DIR / f"bm25_{year}.json"
    if cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        print(f"[{year}] Loaded cached BM25 results ({len(data['results'])} topics).", flush=True)
        return data["results"], float(data["mean_ms_per_query"])

    con = sqlite3.connect(DB_PATH)
    n_docs = con.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
    df_cache: dict[str, int | None] = {}

    def term_df(tok: str) -> int | None:
        if tok not in df_cache:
            row = con.execute("SELECT doc FROM ct_vocab WHERE term = ?", (tok,)).fetchone()
            df_cache[tok] = int(row[0]) if row else None
        return df_cache[tok]

    def make_query(text: str) -> str:
        toks = [t for t in re.findall(r"[a-z][a-z0-9]{2,}", text.lower()) if t not in STOP]
        counts = Counter(toks)
        scored: list[tuple[float, str]] = []
        for tok, tf in counts.items():
            df = term_df(tok)
            if df is not None and df > 0.35 * n_docs:
                continue
            df_eff = df if df is not None else 500
            idf_proxy = 1.0 / ((df_eff + 25.0) ** 0.25)
            scored.append((-(tf * idf_proxy), tok))
        scored.sort()
        return " OR ".join(f'"{tok}"' for _, tok in scored[:max_terms])

    results: dict[str, list[tuple[str, float]]] = {}
    times_ms: list[float] = []
    t_all = time.perf_counter()
    for idx, t in enumerate(topics, 1):
        qid = str(t["query_id"])
        qstr = make_query(t["text"])
        if not qstr:
            results[qid] = []
            continue
        t0 = time.perf_counter()
        rows = con.execute(
            """
            WITH top AS (
                SELECT rowid AS id, bm25(ct_fts) AS s
                FROM ct_fts
                WHERE ct_fts MATCH ?
                ORDER BY s ASC
                LIMIT ?
            )
            SELECT d.doc_id, top.s
            FROM top
            JOIN docs d ON d.id = top.id
            ORDER BY top.s ASC
            """,
            (qstr, top_k),
        ).fetchall()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        results[qid] = [(str(doc_id), -float(score)) for doc_id, score in rows]
        if idx % 10 == 0 or idx == len(topics):
            print(
                f"  [{year}] BM25 {idx}/{len(topics)} | avg={np.mean(times_ms):.0f} ms/q | "
                f"elapsed={time.perf_counter() - t_all:.1f}s",
                flush=True,
            )

    con.close()
    mean_ms = round(float(np.mean(times_ms)), 1) if times_ms else 0.0
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(
        json.dumps({"mean_ms_per_query": mean_ms, "results": results}),
        encoding="utf-8",
    )
    return results, mean_ms


def fetch_doc_records(doc_ids: set[str]) -> dict[str, dict[str, str]]:
    con = sqlite3.connect(DB_PATH)
    out: dict[str, dict[str, str]] = {}
    ids = sorted(doc_ids)
    for start in range(0, len(ids), 900):
        chunk = ids[start : start + 900]
        ph = ",".join("?" for _ in chunk)
        rows = con.execute(
            f"SELECT doc_id, title, condition, summary, eligibility FROM docs WHERE doc_id IN ({ph})",
            chunk,
        ).fetchall()
        for doc_id, title, cond, summary, elig in rows:
            out[str(doc_id)] = {
                "title": title or "",
                "condition": cond or "",
                "summary": summary or "",
                "eligibility": elig or "",
            }
    con.close()
    return out


def compute_dense_rankings(
    topics_by_year: dict[str, list[dict]],
    bm25_by_year: dict[str, dict[str, list[tuple[str, float]]]],
    docs: dict[str, dict[str, str]],
    device: str = "cpu",
    doc_batch_size: int = 32,
) -> tuple[dict[str, dict[str, list[str]]], dict[str, object]]:
    from sentence_transformers import SentenceTransformer

    cache_file = CACHE_DIR / "dense_rankings.json"
    if cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        print("Loaded cached Dense rankings.", flush=True)
        return data["rankings"], data["timing"]

    print(f"Loading {DENSE_MODEL} on {device}...", flush=True)
    model = SentenceTransformer(DENSE_MODEL, device=device, local_files_only=True)
    model.max_seq_length = 256

    needed_ids = sorted(
        {doc_id for yr in bm25_by_year for lst in bm25_by_year[yr].values() for doc_id, _ in lst}
    )
    raw_texts = [
        f"{docs[d]['title']} {docs[d]['condition']} {docs[d]['summary']} {docs[d]['eligibility']}"
        for d in needed_ids
    ]
    order_len = sorted(range(len(needed_ids)), key=lambda i: len(raw_texts[i]))
    sorted_ids = [needed_ids[i] for i in order_len]
    sorted_texts = [raw_texts[i] for i in order_len]

    chunks: list[np.ndarray] = []
    t_doc = time.perf_counter()
    chunk_size = 1024
    for start in range(0, len(sorted_texts), chunk_size):
        end = min(start + chunk_size, len(sorted_texts))
        embs = model.encode(
            sorted_texts[start:end],
            batch_size=doc_batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        chunks.append(np.asarray(embs, dtype=np.float32))
        elapsed = time.perf_counter() - t_doc
        print(
            f"  [dense] {end:,}/{len(sorted_texts):,} docs | {end / max(elapsed, 1e-6):.1f} docs/s | "
            f"elapsed={elapsed:.1f}s",
            flush=True,
        )

    doc_embs = np.vstack(chunks)
    doc_elapsed = time.perf_counter() - t_doc
    id_to_row = {d: i for i, d in enumerate(sorted_ids)}
    docs_per_s = len(sorted_ids) / max(doc_elapsed, 1e-6)

    rankings: dict[str, dict[str, list[str]]] = {}
    q_times_ms: list[float] = []
    for year, topics in topics_by_year.items():
        rankings[year] = {}
        q_texts = [QUERY_PREFIX + t["text"] for t in topics]
        t_q = time.perf_counter()
        q_embs = model.encode(q_texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        q_enc_each = ((time.perf_counter() - t_q) * 1000.0) / max(len(topics), 1)
        for t, qvec in zip(topics, q_embs):
            qid = str(t["query_id"])
            cands = [doc_id for doc_id, _ in bm25_by_year[year][qid]]
            if not cands:
                rankings[year][qid] = []
                continue
            t0 = time.perf_counter()
            mat = doc_embs[[id_to_row[d] for d in cands]]
            scores = mat @ qvec
            order = np.argsort(-scores)
            q_times_ms.append(q_enc_each + (time.perf_counter() - t0) * 1000.0)
            rankings[year][qid] = [cands[int(i)] for i in order]

    timing = {
        "device": device,
        "unique_docs_encoded": len(sorted_ids),
        "doc_encode_total_s": round(doc_elapsed, 2),
        "docs_per_sec": round(docs_per_s, 1),
        "est_cold_100doc_ms_per_query": round((100.0 / max(docs_per_s, 1e-6)) * 1000.0 + float(np.mean(q_times_ms)), 1),
        "preindexed_query_plus_dot_ms": round(float(np.mean(q_times_ms)), 2),
    }
    cache_file.write_text(json.dumps({"rankings": rankings, "timing": timing}), encoding="utf-8")
    del model, doc_embs, chunks
    free_mem(device)
    return rankings, timing


def compute_ce_scores(
    tag: str,
    model_path: str,
    topics_by_year: dict[str, list[dict]],
    hybrid_by_year: dict[str, dict[str, list[str]]],
    docs: dict[str, dict[str, str]],
    device: str = "cpu",
    top_n: int = 24,
    batch_size: int = 8,
) -> tuple[dict[str, dict[str, list[float]]], dict[str, object]]:
    from sentence_transformers import CrossEncoder

    cache_file = CACHE_DIR / f"ce_{tag}_top{top_n}.json"
    if cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        print(f"Loaded cached CrossEncoder scores for {tag} (top={top_n}).", flush=True)
        return data["scores"], data["timing"]

    print(f"Loading CrossEncoder {tag} ({model_path}) on {device} (top={top_n}, bs={batch_size})...", flush=True)
    t_load = time.perf_counter()
    model = CrossEncoder(model_path, device=device, max_length=CE_MAX_LEN, local_files_only=True)
    load_s = time.perf_counter() - t_load

    scores_out: dict[str, dict[str, list[float]]] = {}
    q_times_ms: list[float] = []
    total_pairs = 0
    t_all = time.perf_counter()

    for year, topics in topics_by_year.items():
        scores_out[year] = {}
        for idx, t in enumerate(topics, 1):
            qid = str(t["query_id"])
            head = hybrid_by_year[year][qid][:top_n]
            if not head:
                scores_out[year][qid] = []
                continue
            pairs = [
                (t["text"], trial_text(docs[d]["title"], docs[d]["condition"], docs[d]["eligibility"]))
                for d in head
            ]
            order_len = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
            sorted_pairs = [pairs[i] for i in order_len]

            t0 = time.perf_counter()
            raw_sorted = model.predict(sorted_pairs, batch_size=batch_size, show_progress_bar=False)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            restored = [0.0] * len(pairs)
            for sorted_i, orig_i in enumerate(order_len):
                restored[orig_i] = float(raw_sorted[sorted_i])

            q_times_ms.append(dt_ms)
            total_pairs += len(pairs)
            scores_out[year][qid] = restored
            if idx % 10 == 0 or idx == len(topics):
                elapsed = time.perf_counter() - t_all
                print(
                    f"  [{tag} | {year}] {idx}/{len(topics)} | avg={np.mean(q_times_ms):.0f} ms/q | "
                    f"{total_pairs / max(elapsed, 1e-6):.2f} pairs/s | elapsed={elapsed:.1f}s",
                    flush=True,
                )

    total_elapsed = time.perf_counter() - t_all
    timing = {
        "device": device,
        "model_path": model_path,
        "load_s": round(load_s, 2),
        "total_pairs": total_pairs,
        "top_reranked": top_n,
        "batch_size": batch_size,
        "mean_ms_per_query": round(float(np.mean(q_times_ms)), 1) if q_times_ms else 0.0,
        "p95_ms_per_query": round(float(np.percentile(q_times_ms, 95)), 1) if q_times_ms else 0.0,
        "pairs_per_sec": round(total_pairs / max(total_elapsed, 1e-6), 2),
    }
    cache_file.write_text(json.dumps({"scores": scores_out, "timing": timing}), encoding="utf-8")
    del model
    free_mem(device)
    return scores_out, timing


def compute_ltr_rankings(
    topics_by_year: dict[str, list[dict]],
    bm25_by_year: dict[str, dict[str, list[tuple[str, float]]]],
    dense_by_year: dict[str, dict[str, list[str]]],
    hybrid_by_year: dict[str, dict[str, list[str]]],
    ce_base_scores: dict[str, dict[str, list[float]]],
    docs: dict[str, dict[str, str]],
    top_n: int = 24,
) -> tuple[dict[str, dict[str, list[str]]], dict[str, object]]:
    booster = lgb.Booster(model_file="models/ltr_lambdamart.txt")
    assert booster.feature_name() == FEATURE_COLS, "Feature order mismatch in ltr_lambdamart.txt"

    crit_cache = {d: split_eligibility(docs[d]["eligibility"]) for d in docs}
    out: dict[str, dict[str, list[str]]] = {}
    q_times_ms: list[float] = []

    for year, topics in topics_by_year.items():
        out[year] = {}
        for t in topics:
            qid = str(t["query_id"])
            qtext = t["text"]
            hybrid = hybrid_by_year[year][qid]
            head, tail = hybrid[:top_n], hybrid[top_n:]
            if not head:
                out[year][qid] = []
                continue
            t0 = time.perf_counter()
            bm25_map = dict(bm25_by_year[year][qid])
            bm25_rr = {d: 1.0 / r for r, (d, _) in enumerate(bm25_by_year[year][qid], 1)}
            dense_rr = {d: 1.0 / r for r, d in enumerate(dense_by_year[year][qid], 1)}
            hybrid_rr = {d: 1.0 / r for r, d in enumerate(hybrid, 1)}
            ce_list = ce_base_scores[year][qid]

            rows = []
            for d, ce_s in zip(head, ce_list):
                inc, exc, n_inc, n_exc = crit_cache[d]
                dom = clinical_features(
                    query=qtext,
                    title=docs[d]["title"],
                    inclusion_text=inc,
                    exclusion_text=exc,
                    phases=None,
                    n_inclusion=n_inc,
                    n_exclusion=n_exc,
                )
                rec = {
                    "bm25_score": float(bm25_map.get(d, 0.0)),
                    "bm25_rr": float(bm25_rr.get(d, 0.0)),
                    "dense_rr": float(dense_rr.get(d, 0.0)),
                    "hybrid_rr": float(hybrid_rr.get(d, 0.0)),
                    "rerank_score": float(ce_s),
                    **dom,
                }
                rows.append([rec[c] for c in FEATURE_COLS])
            X = np.asarray(rows, dtype=np.float32)
            preds = booster.predict(X)
            order = np.argsort(-preds)
            q_times_ms.append((time.perf_counter() - t0) * 1000.0)
            out[year][qid] = [head[int(i)] for i in order] + tail

    timing = {
        "feature_plus_predict_ms_per_query": round(float(np.mean(q_times_ms)), 2) if q_times_ms else 0.0,
        "note": "Excludes CrossEncoder inference time (rerank_score reused from ce_bge_base); phase_num=0.0 because clinicaltrials/2021 docstore omits structured phases.",
    }
    return out, timing


def dcg(gains: list[float], k: int = 10) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains[:k]))


def topic_metrics(ranked: list[str], rels: dict[str, int]) -> dict[str, float]:
    all_graded = sorted(((2 ** r) - 1 for r in rels.values() if r > 0), reverse=True)
    idcg_graded = dcg(all_graded, 10)

    all_elig = [1.0 for r in rels.values() if r == 2]
    idcg_elig = dcg(all_elig, 10)

    top10 = ranked[:10]
    top10_rels = [rels.get(d, 0) for d in top10]
    ndcg_graded = (dcg([(2 ** r) - 1 for r in top10_rels], 10) / idcg_graded) if idcg_graded > 0 else 0.0
    ndcg_elig = (dcg([1.0 if r == 2 else 0.0 for r in top10_rels], 10) / idcg_elig) if idcg_elig > 0 else 0.0

    judged_ranked = [rels[d] for d in ranked if d in rels]
    ndcg_cond = (dcg([(2 ** r) - 1 for r in judged_ranked[:10]], 10) / idcg_graded) if idcg_graded > 0 else 0.0

    judged_10 = sum(1 for d in top10 if d in rels) / 10.0
    p10_elig = sum(1 for r in top10_rels if r == 2) / 10.0
    exc_10 = sum(1 for r in top10_rels if r == 1) / 10.0

    mrr_elig = 0.0
    for pos, d in enumerate(ranked, 1):
        if rels.get(d, 0) == 2:
            mrr_elig = 1.0 / pos
            break

    n_elig = len(all_elig)
    n_any = len(all_graded)
    top100 = ranked[:100]
    rec100_elig = (sum(1 for d in top100 if rels.get(d, 0) == 2) / n_elig) if n_elig > 0 else 0.0
    rec100_any = (sum(1 for d in top100 if rels.get(d, 0) >= 1) / n_any) if n_any > 0 else 0.0

    return {
        "ndcg10_graded": ndcg_graded,
        "ndcg10_condensed": ndcg_cond,
        "ndcg10_elig": ndcg_elig,
        "p10_elig": p10_elig,
        "excluded10": exc_10,
        "judged10": judged_10,
        "mrr_elig": mrr_elig,
        "recall100_elig": rec100_elig,
        "recall100_any": rec100_any,
    }


def apply_ce_rerank(
    hybrid_by_year: dict[str, dict[str, list[str]]],
    ce_scores_by_year: dict[str, dict[str, list[float]]],
    top_n: int,
) -> dict[str, dict[str, list[str]]]:
    out: dict[str, dict[str, list[str]]] = {}
    for year in hybrid_by_year:
        out[year] = {}
        for qid, ranked in hybrid_by_year[year].items():
            head, tail = ranked[:top_n], ranked[top_n:]
            sc = ce_scores_by_year[year][qid]
            order = sorted(range(len(head)), key=lambda i: -sc[i])
            out[year][qid] = [head[i] for i in order] + tail
    return out


def bootstrap_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(vals)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = vals[idx].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--top-n", type=int, default=24)
    parser.add_argument("--ce-batch-bge", type=int, default=8)
    parser.add_argument("--ce-batch-minilm", type=int, default=16)
    parser.add_argument("--skip-bge-ft", action="store_true")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    top_n = int(args.top_n)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    topics_2021, qrels_2021 = load_split("2021")
    topics_2022, qrels_2022 = load_split("2022")
    topics_by_year = {"2021": topics_2021, "2022": topics_2022}
    qrels_by_year = {"2021": qrels_2021, "2022": qrels_2022}

    bm25_2021, bm25_ms_21 = run_bm25_stage("2021", topics_2021)
    bm25_2022, bm25_ms_22 = run_bm25_stage("2022", topics_2022)
    bm25_by_year = {"2021": bm25_2021, "2022": bm25_2022}

    needed_ids = {
        doc_id for yr in bm25_by_year for lst in bm25_by_year[yr].values() for doc_id, _ in lst
    }
    print(f"Fetching {len(needed_ids):,} unique candidate trial records from SQLite...", flush=True)
    docs = fetch_doc_records(needed_ids)

    dense_by_year, dense_timing = compute_dense_rankings(
        topics_by_year, bm25_by_year, docs, device=args.device, doc_batch_size=32
    )

    bm25_ranked = {
        yr: {qid: [d for d, _ in lst] for qid, lst in bm25_by_year[yr].items()}
        for yr in bm25_by_year
    }
    t_rrf = time.perf_counter()
    hybrid_by_year = {
        yr: {
            qid: reciprocal_rank_fusion([bm25_ranked[yr][qid], dense_by_year[yr][qid]], k=60)
            for qid in bm25_ranked[yr]
        }
        for yr in bm25_ranked
    }
    rrf_ms = round(((time.perf_counter() - t_rrf) * 1000.0) / (len(topics_2021) + len(topics_2022)), 3)

    ce_base_scores, ce_base_timing = compute_ce_scores(
        "bge_base", CE_BASE_MODEL, topics_by_year, hybrid_by_year, docs,
        device=args.device, top_n=top_n, batch_size=args.ce_batch_bge,
    )
    ce_bge_ft_scores = None
    ce_bge_ft_timing = None
    if not args.skip_bge_ft:
        ce_bge_ft_scores, ce_bge_ft_timing = compute_ce_scores(
            "bge_ft", "models/reranker-bge-ft", topics_by_year, hybrid_by_year, docs,
            device=args.device, top_n=top_n, batch_size=args.ce_batch_bge,
        )
    ce_minilm_ft_scores, ce_minilm_ft_timing = compute_ce_scores(
        "minilm_ft", "models/reranker-minilm-ft", topics_by_year, hybrid_by_year, docs,
        device=args.device, top_n=top_n, batch_size=args.ce_batch_minilm,
    )

    ltr_by_year, ltr_timing = compute_ltr_rankings(
        topics_by_year, bm25_by_year, dense_by_year, hybrid_by_year, ce_base_scores, docs, top_n=top_n
    )

    variants: dict[str, dict[str, dict[str, list[str]]]] = {
        "bm25": bm25_ranked,
        "dense_bge_small": dense_by_year,
        "hybrid_rrf": hybrid_by_year,
        "ce_bge_base": apply_ce_rerank(hybrid_by_year, ce_base_scores, top_n=top_n),
    }
    if ce_bge_ft_scores is not None:
        variants["ce_bge_ft"] = apply_ce_rerank(hybrid_by_year, ce_bge_ft_scores, top_n=top_n)
    variants["ce_minilm_ft"] = apply_ce_rerank(hybrid_by_year, ce_minilm_ft_scores, top_n=top_n)
    variants["ltr_lambdamart"] = ltr_by_year

    per_topic: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    summary: dict[str, dict[str, dict[str, object]]] = {}
    metric_keys = [
        "ndcg10_graded",
        "ndcg10_condensed",
        "ndcg10_elig",
        "p10_elig",
        "excluded10",
        "judged10",
        "mrr_elig",
        "recall100_elig",
        "recall100_any",
    ]
    for year in ("2021", "2022"):
        per_topic[year] = {}
        summary[year] = {}
        qids = [str(t["query_id"]) for t in topics_by_year[year]]
        for vname, vmap in variants.items():
            per_topic[year][vname] = {
                qid: topic_metrics(vmap[year][qid], qrels_by_year[year].get(qid, {}))
                for qid in qids
            }
            summary[year][vname] = {}
            for mk in metric_keys:
                arr = np.array([per_topic[year][vname][qid][mk] for qid in qids], dtype=np.float64)
                summary[year][vname][mk] = {
                    "mean": round(float(arr.mean()), 4),
                    "ci_95": bootstrap_ci(arr) if mk in ("ndcg10_graded", "ndcg10_condensed", "p10_elig", "mrr_elig") else None,
                }

    delta_pairs = [
        ("hybrid_rrf", "bm25"),
        ("ce_bge_base", "hybrid_rrf"),
        ("ce_bge_base", "bm25"),
        ("ce_minilm_ft", "ce_bge_base"),
        ("ltr_lambdamart", "ce_bge_base"),
    ]
    if "ce_bge_ft" in variants:
        delta_pairs.insert(3, ("ce_bge_ft", "ce_bge_base"))

    paired_deltas: dict[str, dict[str, dict[str, object]]] = {}
    for year in ("2021", "2022"):
        qids = [str(t["query_id"]) for t in topics_by_year[year]]
        paired_deltas[year] = {}
        for a, b in delta_pairs:
            key = f"{a}_minus_{b}"
            paired_deltas[year][key] = {}
            for mk in ("ndcg10_graded", "ndcg10_condensed", "ndcg10_elig", "p10_elig", "excluded10"):
                diffs = np.array(
                    [per_topic[year][a][qid][mk] - per_topic[year][b][qid][mk] for qid in qids],
                    dtype=np.float64,
                )
                paired_deltas[year][key][mk] = {
                    "delta": round(float(diffs.mean()), 4),
                    "ci_95": bootstrap_ci(diffs),
                    "p_gt_0": round(float((diffs > 0.0).mean()), 4),
                }

    report = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "corpus": "clinicaltrials/2021 (375,580 trials in SQLite FTS5)",
        "device": args.device,
        "top_n": top_n,
        "method_notes": {
            "first_stage": "Full-corpus SQLite FTS5 BM25 Top-100 (unweighted porter+unicode61, top 40 IDF-proxy terms).",
            "second_stage": f"Dense (bge-small-en-v1.5) and Hybrid RRF (k=60) rerank BM25 Top-100; CrossEncoders & LTR reorder Top-{top_n} of Hybrid RRF (tail {top_n + 1}-100 preserved).",
            "condensed_ndcg": "Drops unjudged docs before taking top 10 to adjust for NIST pooling bias (Sakai 2007).",
            "ltr_schema_note": "FTS5 bm25() negated to match positive rank_bm25 sign; phase_num=0.0 because clinicaltrials/2021 lacks structured phases; eligibility regex-split on 'Exclusion Criteria'.",
        },
        "latency": {
            "bm25_2021_ms_per_query": bm25_ms_21,
            "bm25_2022_ms_per_query": bm25_ms_22,
            "dense_bge_small": dense_timing,
            "hybrid_rrf_ms_per_query": rrf_ms,
            "ce_bge_base": ce_base_timing,
            "ce_bge_ft": ce_bge_ft_timing,
            "ce_minilm_ft": ce_minilm_ft_timing,
            "ltr_lambdamart": ltr_timing,
        },
        "summary": summary,
        "paired_topic_bootstrap_deltas": paired_deltas,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for year, role in (("2021", "DEV"), ("2022", "LOCKED TEST")):
        print(f"\n=== TREC CT {year} ({role}, topics={len(topics_by_year[year])}, top={top_n}) ===")
        print("variant         | NDCG@10 | cNDCG@10 | eNDCG@10 | P@10(e) | Exc@10 | Judg@10 | MRR(e) | R@100(e)")
        for vname in variants:
            s = summary[year][vname]
            print(
                f"{vname:15s} |  {s['ndcg10_graded']['mean']:.4f} |   {s['ndcg10_condensed']['mean']:.4f} "
                f"|   {s['ndcg10_elig']['mean']:.4f} |  {s['p10_elig']['mean']:.4f} "
                f"| {s['excluded10']['mean']:.4f} |  {s['judged10']['mean']:.4f} "
                f"| {s['mrr_elig']['mean']:.4f} |   {s['recall100_elig']['mean']:.4f}"
            )
        print(f"\n[Paired Topic-Bootstrap Deltas — {year}]")
        for key, d in paired_deltas[year].items():
            g = d["ndcg10_graded"]
            c = d["ndcg10_condensed"]
            e = d["ndcg10_elig"]
            print(
                f"  {key:30s}: NDCG@10={g['delta']:+.4f} {g['ci_95']} | "
                f"cNDCG@10={c['delta']:+.4f} {c['ci_95']} | eNDCG@10={e['delta']:+.4f} {e['ci_95']}"
            )

    print("\n=== STAGE LATENCY SUMMARY ===")
    print(json.dumps(report["latency"], indent=2))
    print(f"\nSaved full TREC CT report to {args.out}")


if __name__ == "__main__":
    main()
