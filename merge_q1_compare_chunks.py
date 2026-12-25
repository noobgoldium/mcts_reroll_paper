#!/usr/bin/env python3
"""Validate and merge paired Q1 compare CSV chunks into one file per goal."""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

from mcts_csv_schema import Q1_COMPARE_HEADER, validate_header, validate_q1_compare_row
from merge_common import parse_int_list

INITIAL_COLUMNS = [
    name for slot in range(4)
    for name in (f"initial_opt{slot}", f"initial_val{slot}")
]


def merge_one(src: Path, dst: Path, tier: int, goal: int, chunks: list[int],
              chunk_size: int) -> int:
    output = dst / f"q1_policy_tier_{tier}_goal_{goal}_merged.csv"
    temporary = output.with_name(output.name + ".tmp")
    seen_ids: set[int] = set()
    total_rows = 0
    try:
        with temporary.open("w", newline="", encoding="utf-8") as out_handle:
            writer = csv.DictWriter(out_handle, fieldnames=Q1_COMPARE_HEADER)
            writer.writeheader()
            for chunk in chunks:
                path = src / f"q1_policy_tier_{tier}_goal_{goal}_chunk_{chunk}.csv"
                if not path.is_file() or path.stat().st_size == 0:
                    raise SystemExit(f"Missing or empty Q1 chunk: {path}")
                expected_ids = set(range(chunk * chunk_size, (chunk + 1) * chunk_size))
                by_id: dict[int, dict[str, dict]] = {}
                with path.open("r", newline="", encoding="utf-8-sig") as handle:
                    reader = csv.DictReader(handle)
                    if not reader.fieldnames:
                        raise SystemExit(f"{path}: missing header")
                    try:
                        validate_header(reader.fieldnames, "q1_compare", str(path))
                    except ValueError as exc:
                        raise SystemExit(str(exc)) from exc
                    for line_no, row in enumerate(reader, start=2):
                        try:
                            validate_q1_compare_row(row, path, line_no)
                            row_tier = int(row["resource_tier"])
                            row_goal = int(row["goal_id"])
                            biscuit_id = int(row["biscuit_id"])
                        except (ValueError, TypeError) as exc:
                            raise SystemExit(str(exc)) from exc
                        if row_tier != tier or row_goal != goal:
                            raise SystemExit(
                                f"{path}:{line_no}: wrong tier/goal {row_tier}/{row_goal}"
                            )
                        if biscuit_id not in expected_ids:
                            raise SystemExit(
                                f"{path}:{line_no}: biscuit_id {biscuit_id} outside chunk {chunk}"
                            )
                        policy = row["policy"]
                        if policy in by_id.setdefault(biscuit_id, {}):
                            raise SystemExit(
                                f"{path}:{line_no}: duplicate {policy} for biscuit_id={biscuit_id}"
                            )
                        by_id[biscuit_id][policy] = row

                if set(by_id) != expected_ids:
                    missing = sorted(expected_ids - set(by_id))[:10]
                    extra = sorted(set(by_id) - expected_ids)[:10]
                    raise SystemExit(
                        f"{path}: biscuit coverage mismatch; missing={missing}, extra={extra}"
                    )
                for biscuit_id in sorted(expected_ids):
                    pair = by_id[biscuit_id]
                    if set(pair) != {"Q1-A", "Q1-B"}:
                        raise SystemExit(
                            f"{path}: biscuit_id={biscuit_id} lacks an exact Q1-A/Q1-B pair"
                        )
                    a, b = pair["Q1-A"], pair["Q1-B"]
                    for field in ("initial_seed", "initial_matched", "bg_initial", "bl_initial", "initial_score", *INITIAL_COLUMNS):
                        if a[field] != b[field]:
                            raise SystemExit(
                                f"{path}: paired initial state mismatch for biscuit_id={biscuit_id}, field={field}"
                            )
                    writer.writerow(a)
                    writer.writerow(b)
                    total_rows += 2
                seen_ids.update(expected_ids)
        os.replace(temporary, output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return total_rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--tier", type=int, required=True)
    ap.add_argument("--goals", type=parse_int_list, required=True)
    ap.add_argument("--chunks", type=parse_int_list, required=True)
    ap.add_argument("--chunk-size", type=int, required=True)
    args = ap.parse_args()
    if not 0 <= args.tier <= 4 or args.chunk_size <= 0:
        ap.error("tier must be 0..4 and chunk-size positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for goal in args.goals:
        rows = merge_one(args.input_dir, args.output_dir, args.tier, goal,
                         args.chunks, args.chunk_size)
        print(f"Validated Q1 paired goal={goal}: {rows // 2} pairs, {rows} rows")
        total += rows
    print(f"Q1 compare merge complete: {total // 2} paired biscuits")


if __name__ == "__main__":
    main()
