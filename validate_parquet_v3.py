#!/usr/bin/env python3
"""Fail closed unless every Parquet shard was created from merged_v3 schema v4."""
from __future__ import annotations

import argparse
from pathlib import Path

import pyarrow.parquet as pq

PARQUET_SCHEMA_VERSION = b"4"


def validate_file(path: Path) -> dict:
    schema = pq.ParquetFile(path).schema_arrow
    metadata = schema.metadata or {}
    raw_version = metadata.get(b"mcts_csv_schema_version")
    parquet_version = metadata.get(b"parquet_schema_version")
    if raw_version != PARQUET_SCHEMA_VERSION or parquet_version != PARQUET_SCHEMA_VERSION:
        raise ValueError(
            f"{path}: incompatible Parquet metadata; "
            f"mcts_csv_schema_version={raw_version!r}, "
            f"parquet_schema_version={parquet_version!r}; expected b'4'. "
            "Re-download merged_v3 and run preprocess.py into parquet_v3."
        )
    names = set(schema.names)
    required = {
        "state_progress_mean", "state_matched_mean", "state_bg_mean",
        "goal_quality_progress",
        "state_bl_mean", "state_score_mean", "resource_tier", "goal_id",
        "best_action", "biscuit_id", "state_samples", "terminal_reason",
        "light_session_active", "bl_remaining_at_switch",
        "slot0_match_x", "slot1_match_x", "slot2_match_x", "slot3_match_x",
        "q_general", "q_light_0", "q_light_1", "q_light_2", "q_light_3", "q_stop",
        "visits_general", "visits_light_0", "visits_light_1", "visits_light_2",
        "visits_light_3", "visits_stop", "legal_mask",
    }
    missing = sorted(required - names)
    if missing:
        raise ValueError(f"{path}: merged_v3 Parquet fields missing: {missing}")
    return {
        "file": str(path),
        "rows": pq.ParquetFile(path).metadata.num_rows,
        "columns": len(schema.names),
        "raw_schema_version": raw_version.decode(),
        "parquet_schema_version": parquet_version.decode(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="+", help="Parquet files or directories")
    args = ap.parse_args()
    files = []
    for item in args.paths:
        path = Path(item)
        if path.is_dir():
            files.extend(sorted(path.rglob("*.parquet")))
        elif path.is_file() and path.suffix == ".parquet":
            files.append(path)
        else:
            raise SystemExit(f"Not a Parquet file/directory: {path}")
    if not files:
        raise SystemExit("No Parquet files found")
    for path in files:
        result = validate_file(path)
        print(
            f"VALID {result['file']}: rows={result['rows']:,}, "
            f"columns={result['columns']}, merged_v3 schema={result['raw_schema_version']}"
        )
    print(f"Validated {len(files)} Parquet shard(s).")


if __name__ == "__main__":
    main()
