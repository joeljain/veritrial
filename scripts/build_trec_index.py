"""Stream TREC Clinical Trials 2021 (375,580 docs) into an external-content SQLite FTS5 BM25 index."""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path

import ir_datasets

OUT_EVAL = Path("eval/trec")
OUT_DB_DIR = Path("data/trec")
DB_PATH = OUT_DB_DIR / "ct2021_fts.db"
TMP_DB = OUT_DB_DIR / "ct2021_fts.db.tmp"


def _clean(val: object) -> str:
    if val is None:
        return ""
    if isinstance(val, (list, tuple)):
        return " ".join(str(x).strip() for x in val if x is not None and str(x).strip())
    return str(val).strip()


def export_topics_and_qrels() -> tuple[set[str], set[str]]:
    OUT_EVAL.mkdir(parents=True, exist_ok=True)

    ds21 = ir_datasets.load("clinicaltrials/2021/trec-ct-2021")
    t21 = [{"query_id": str(q.query_id), "text": _clean(q.text)} for q in ds21.queries_iter()]
    (OUT_EVAL / "topics_2021.json").write_text(json.dumps(t21, indent=2) + "\n", encoding="utf-8")

    q21_docs: set[str] = set()
    q21_lines: list[str] = []
    for qr in ds21.qrels_iter():
        doc_id = str(qr.doc_id)
        q21_docs.add(doc_id)
        q21_lines.append(f"{qr.query_id} 0 {doc_id} {qr.relevance}")
    (OUT_EVAL / "qrels2021.txt").write_text("\n".join(q21_lines) + "\n", encoding="utf-8")

    ds22 = ir_datasets.load("clinicaltrials/2021/trec-ct-2022")
    t22 = [{"query_id": str(q.query_id), "text": _clean(q.text)} for q in ds22.queries_iter()]
    (OUT_EVAL / "topics_2022.json").write_text(json.dumps(t22, indent=2) + "\n", encoding="utf-8")

    q22_path = OUT_EVAL / "qrels2022.txt"
    if not q22_path.exists():
        raise FileNotFoundError(f"Expected {q22_path} to already exist.")
    q22_docs: set[str] = set()
    for line in q22_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 4:
            q22_docs.add(parts[2])

    print(
        f"Exported topics/qrels: 2021=({len(t21)} topics, {len(q21_docs)} unique docs) | "
        f"2022=({len(t22)} topics, {len(q22_docs)} unique docs) | "
        f"union={len(q21_docs | q22_docs)} docs"
    )
    return q21_docs, q22_docs


def build_fts_db(force: bool = False) -> None:
    OUT_DB_DIR.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists() and not force:
        print(f"Index already exists at {DB_PATH}; skipping rebuild (pass --force to rebuild).")
        return

    if TMP_DB.exists():
        TMP_DB.unlink()

    t0 = time.perf_counter()
    ds = ir_datasets.load("clinicaltrials/2021")

    con = sqlite3.connect(TMP_DB)
    con.execute("PRAGMA journal_mode = OFF;")
    con.execute("PRAGMA synchronous = OFF;")
    con.execute("PRAGMA temp_store = MEMORY;")
    con.execute("PRAGMA cache_size = -131072;")
    con.execute(
        """
        CREATE TABLE docs (
            id INTEGER PRIMARY KEY,
            doc_id TEXT UNIQUE NOT NULL,
            title TEXT,
            condition TEXT,
            summary TEXT,
            eligibility TEXT
        );
        """
    )

    batch: list[tuple[str, str, str, str, str]] = []
    count = 0
    for doc in ds.docs_iter():
        batch.append(
            (
                _clean(doc.doc_id),
                _clean(doc.title),
                _clean(doc.condition),
                _clean(doc.summary),
                _clean(doc.eligibility),
            )
        )
        if len(batch) >= 5000:
            con.executemany(
                "INSERT OR IGNORE INTO docs (doc_id, title, condition, summary, eligibility) VALUES (?, ?, ?, ?, ?);",
                batch,
            )
            con.commit()
            count += len(batch)
            batch.clear()
            if count % 50000 == 0:
                print(f"  Inserted {count:,} docs ({time.perf_counter() - t0:.1f}s)...", flush=True)

    if batch:
        con.executemany(
            "INSERT OR IGNORE INTO docs (doc_id, title, condition, summary, eligibility) VALUES (?, ?, ?, ?, ?);",
            batch,
        )
        con.commit()
        count += len(batch)
        batch.clear()

    insert_s = time.perf_counter() - t0
    print(f"Inserted {count:,} docs in {insert_s:.1f}s. Building FTS5 external-content index...", flush=True)

    t1 = time.perf_counter()
    con.execute(
        """
        CREATE VIRTUAL TABLE ct_fts USING fts5(
            title, condition, summary, eligibility,
            content='docs',
            content_rowid='id',
            tokenize='porter unicode61'
        );
        """
    )
    con.execute("INSERT INTO ct_fts(ct_fts) VALUES('rebuild');")
    con.execute("CREATE VIRTUAL TABLE ct_vocab USING fts5vocab(ct_fts, row);")
    con.execute("INSERT INTO ct_fts(ct_fts) VALUES('optimize');")
    con.commit()
    con.close()

    TMP_DB.replace(DB_PATH)
    size_mb = DB_PATH.stat().st_size / (1024 ** 2)
    print(f"FTS5 rebuild+optimize finished in {time.perf_counter() - t1:.1f}s | DB size: {size_mb:.1f} MiB")


def verify_coverage(q21_docs: set[str], q22_docs: set[str]) -> None:
    con = sqlite3.connect(DB_PATH)
    total_docs = con.execute("SELECT COUNT(*) FROM docs;").fetchone()[0]
    all_ids = {row[0] for row in con.execute("SELECT doc_id FROM docs;")}
    con.close()

    cov = {
        "indexed_docs": int(total_docs),
        "qrels2021_unique_docs": len(q21_docs),
        "qrels2021_found": len(q21_docs & all_ids),
        "qrels2021_missing": len(q21_docs - all_ids),
        "qrels2022_unique_docs": len(q22_docs),
        "qrels2022_found": len(q22_docs & all_ids),
        "qrels2022_missing": len(q22_docs - all_ids),
    }
    (OUT_EVAL / "qrels_coverage.json").write_text(json.dumps(cov, indent=2) + "\n", encoding="utf-8")
    print("Coverage check:", json.dumps(cov, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    q21_docs, q22_docs = export_topics_and_qrels()
    build_fts_db(force=args.force)
    verify_coverage(q21_docs, q22_docs)


if __name__ == "__main__":
    main()
