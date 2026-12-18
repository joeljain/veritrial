"""Convert deduplicated reviewer overrides JSONL into a versioned hard-negative dataset."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _row_key(rec: dict) -> str:
    raw = json.dumps(
        {
            "case_id": rec.get("case_id"),
            "trial_id": rec.get("trial_id"),
            "criterion_id": rec.get("criterion_id"),
            "override_verdict": rec.get("override_verdict") or rec.get("verdict"),
        },
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def build_override_dataset(input_path: Path, output_path: Path) -> dict[str, int]:
    if not input_path.exists():
        raise FileNotFoundError(f"Override export not found: {input_path}")

    seen: set[str] = set()
    kept: list[dict] = []
    dupes = 0

    for line in input_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        key = _row_key(rec)
        if key in seen:
            dupes += 1
            continue
        seen.add(key)
        kept.append({"override_key": key, **rec})

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for item in kept:
            f.write(json.dumps(item, sort_keys=True) + "\n")

    return {"total_unique": len(kept), "deduplicated": dupes}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("artifacts/overrides_eval.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/hard_negatives.jsonl"))
    args = parser.parse_args()
    stats = build_override_dataset(args.input, args.output)
    print(json.dumps({"output": str(args.output), **stats}, indent=2))


if __name__ == "__main__":
    main()
