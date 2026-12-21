"""Download ncbi/TrialGPT-Criterion-Annotations and create strict patient-grouped dev/test splits."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import ssl
import urllib.request
import certifi
import pandas as pd

SSL_CTX = ssl.create_default_context(cafile=certifi.where())

OUT_DIR = Path("eval/trialgpt")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fetch_hf_parquet_urls(dataset_id: str) -> list[str]:
    url = f"https://datasets-server.huggingface.co/parquet?dataset={dataset_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "VeriTrial-Eval/1.0"})
    with urllib.request.urlopen(req, timeout=30, context=SSL_CTX) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [f["url"] for f in data.get("parquet_files", [])]


def main() -> None:
    urls = fetch_hf_parquet_urls("ncbi/TrialGPT-Criterion-Annotations")
    if not urls:
        raise RuntimeError("No parquet files returned from Hugging Face datasets-server.")
    print(f"Found {len(urls)} parquet file(s) for ncbi/TrialGPT-Criterion-Annotations")

    frames = []
    for i, u in enumerate(urls):
        local_p = OUT_DIR / f"raw_{i}.parquet"
        if not local_p.exists():
            dl_req = urllib.request.Request(u, headers={"User-Agent": "VeriTrial-Eval/1.0"})
            with urllib.request.urlopen(dl_req, timeout=60, context=SSL_CTX) as r:
                local_p.write_bytes(r.read())
        frames.append(pd.read_parquet(local_p))

    df = pd.concat(frames, ignore_index=True)
    print("Total rows:", len(df))
    print("Columns:", list(df.columns))
    print("\nSample row:")
    print(df.iloc[0].to_dict())

    for col in df.columns:
        if any(k in col.lower() for k in ("label", "annotation", "expert", "eligibility", "type", "kind")):
            if df[col].nunique() <= 15:
                print(f"\nValue counts for '{col}':")
                print(df[col].value_counts(dropna=False).to_dict())

    patient_col = next(
        (c for c in df.columns if any(k in c.lower() for k in ("patient_id", "patient", "note_id", "topic"))),
        None,
    )
    if patient_col is None:
        raise RuntimeError(f"Could not detect patient ID column in {list(df.columns)}")

    unique_patients = sorted(df[patient_col].astype(str).unique())
    dev_patients = {
        p for p in unique_patients
        if int(hashlib.sha256(p.encode("utf-8")).hexdigest()[:8], 16) % 2 == 0
    }
    test_patients = set(unique_patients) - dev_patients
    assert not (dev_patients & test_patients), "Patient overlap detected!"

    dev_df = df[df[patient_col].astype(str).isin(dev_patients)].reset_index(drop=True)
    test_df = df[df[patient_col].astype(str).isin(test_patients)].reset_index(drop=True)

    dev_df.to_parquet(OUT_DIR / "trialgpt_dev.parquet", index=False)
    test_df.to_parquet(OUT_DIR / "trialgpt_test_LOCKED.parquet", index=False)

    manifest = {
        "dataset": "ncbi/TrialGPT-Criterion-Annotations",
        "patient_column": patient_col,
        "total_rows": len(df),
        "total_patients": len(unique_patients),
        "dev_rows": len(dev_df),
        "dev_patients": len(dev_patients),
        "test_rows": len(test_df),
        "test_patients": len(test_patients),
        "patient_overlap": 0,
    }
    (OUT_DIR / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("\n=== SPLIT MANIFEST ===")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
