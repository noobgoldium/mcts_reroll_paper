#!/usr/bin/env python3
"""Conservatively partition MCTS Parquet rows by whether every legal root action was visited.

This is a data-preparation utility only. It does not modify model/training code or source files.
Rows are copied to clean/ only when the recorded best action is legal+visited AND every
legal action has at least one visit. All other rows are copied unchanged to suspect/.
This is a conservative proxy, not proof that a row is free of earlier search-order effects.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

VISIT_COLS = ["visits_general"] + [f"visits_light_{i}" for i in range(4)] + ["visits_stop"]
REQUIRED = ["best_action", "legal_mask", *VISIT_COLS]


def process_file(src: Path, clean_dir: Path, suspect_dir: Path, batch_size: int):
    pf = pq.ParquetFile(src)
    metadata = pf.schema_arrow.metadata or {}
    if metadata.get(b"mcts_csv_schema_version") != b"3" or metadata.get(b"parquet_schema_version") != b"3":
        raise ValueError(f"{src}: expected merged_v3/parquet_v3 schema metadata")
    names = set(pf.schema_arrow.names)
    missing = sorted(set(REQUIRED) - names)
    if missing:
        raise ValueError(f"{src}: missing required columns: {missing}")

    clean_path = clean_dir / src.name
    suspect_path = suspect_dir / src.name
    clean_dir.mkdir(parents=True, exist_ok=True)
    suspect_dir.mkdir(parents=True, exist_ok=True)
    clean_writer = suspect_writer = None
    stats = {
        "rows": 0, "clean": 0, "suspect": 0,
        "suspect_unvisited_legal_actions": 0,
        "suspect_invalid_or_unvisited_label": 0,
        "suspect_invalid_legal_mask": 0,
        "legal_action_unvisited_histogram": {}
    }
    cols = REQUIRED
    try:
        for batch in pf.iter_batches(batch_size=batch_size, columns=pf.schema_arrow.names):
            table = pa.Table.from_batches([batch])
            n = batch.num_rows
            best = np.asarray(batch.column(batch.schema.get_field_index("best_action")).to_numpy(zero_copy_only=False), dtype=np.int64)
            legal = np.asarray(batch.column(batch.schema.get_field_index("legal_mask")).to_numpy(zero_copy_only=False), dtype=np.int64)
            visits = np.column_stack([
                np.asarray(batch.column(batch.schema.get_field_index(c)).to_numpy(zero_copy_only=False), dtype=np.int64)
                for c in VISIT_COLS
            ])
            valid_mask = (legal > 0) & ((legal & ~0x3F) == 0)
            in_range = (best >= 0) & (best < 6)
            safe_best = np.clip(best, 0, 5)
            best_legal = in_range & (((legal >> safe_best) & 1) == 1)
            best_visited = in_range & (visits[np.arange(n), safe_best] > 0)
            legal_visits = ((legal[:, None] >> np.arange(6)[None, :]) & 1).astype(bool)
            unvisited_legal_count = np.sum(legal_visits & (visits <= 0), axis=1)
            label_ok = best_legal & best_visited
            clean = valid_mask & label_ok & (unvisited_legal_count == 0)
            suspect = ~clean

            clean_table = table.filter(pa.array(clean))
            suspect_table = table.filter(pa.array(suspect))
            if clean_table.num_rows:
                if clean_writer is None:
                    clean_writer = pq.ParquetWriter(clean_path, pf.schema_arrow, compression="snappy")
                clean_writer.write_table(clean_table)
            if suspect_table.num_rows:
                if suspect_writer is None:
                    suspect_writer = pq.ParquetWriter(suspect_path, pf.schema_arrow, compression="snappy")
                suspect_writer.write_table(suspect_table)

            stats["rows"] += n
            stats["clean"] += int(clean.sum())
            stats["suspect"] += int(suspect.sum())
            stats["suspect_unvisited_legal_actions"] += int((valid_mask & (unvisited_legal_count > 0)).sum())
            stats["suspect_invalid_or_unvisited_label"] += int((~label_ok).sum())
            stats["suspect_invalid_legal_mask"] += int((~valid_mask).sum())
            values, counts = np.unique(unvisited_legal_count, return_counts=True)
            for value, count in zip(values, counts):
                key = str(int(value))
                stats["legal_action_unvisited_histogram"][key] = stats["legal_action_unvisited_histogram"].get(key, 0) + int(count)
    finally:
        if clean_writer is not None:
            clean_writer.close()
        if suspect_writer is not None:
            suspect_writer.close()

    if stats["clean"] == 0:
        clean_path.unlink(missing_ok=True)
    if stats["suspect"] == 0:
        suspect_path.unlink(missing_ok=True)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=65536)
    args = ap.parse_args()
    source = Path(args.input_dir)
    output = Path(args.output_dir)
    files = sorted(source.rglob("*.parquet"))
    if not files:
        raise SystemExit(f"No Parquet files found under {source}")
    clean_dir, suspect_dir = output / "clean", output / "suspect"
    report = {"policy": {
        "clean_rule": "nonzero valid 6-bit legal_mask; best_action in range, legal and visited; every legal action has visits > 0",
        "suspect_rule": "all rows not meeting clean_rule",
        "warning": "clean means all legal root actions were visited in the saved record; it does NOT prove absence of earlier UCB expansion-order influence. Source files are never modified."
    }, "files": {}, "totals": {"rows": 0, "clean": 0, "suspect": 0,
        "suspect_unvisited_legal_actions": 0,
        "suspect_invalid_or_unvisited_label": 0, "suspect_invalid_legal_mask": 0}}
    for src in files:
        rel = src.relative_to(source)
        stats = process_file(src, clean_dir, suspect_dir, args.batch_size)
        report["files"][str(rel)] = stats
        for key in report["totals"]:
            report["totals"][key] += stats[key]
        print(f"{rel}: rows={stats['rows']:,} clean={stats['clean']:,} suspect={stats['suspect']:,}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "filter_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["totals"], ensure_ascii=False, indent=2))
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
