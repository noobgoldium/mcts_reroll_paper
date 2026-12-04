#!/usr/bin/env python3
"""Validate and merge fixed-slot MCTS chunk CSVs without dropping observations."""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path


def parse_int_list(value: str) -> list[int]:
    values = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not values or len(values) != len(set(values)):
        raise argparse.ArgumentTypeError("expected a non-empty comma-separated list without duplicates")
    return values


def merge_goal(input_dir: Path, output_dir: Path, tier: int, goal: int,
               fixed_slots: int, chunks: list[int], chunk_size: int,
               expected_header: list[str] | None) -> tuple[int, list[str]]:
    output = output_dir / f"fixed{fixed_slots}_tier_{tier}_goal_{goal}_merged.csv"
    temp = output.with_name(output.name + ".tmp")
    total_rows = 0

    try:
        with temp.open("w", newline="", encoding="utf-8") as out:
            writer = None
            for chunk in chunks:
                path = input_dir / f"fixed{fixed_slots}_tier_{tier}_goal_{goal}_chunk_{chunk}.csv"
                if not path.is_file() or path.stat().st_size == 0:
                    raise SystemExit(f"Missing or empty chunk CSV: {path}")

                start_id, end_id = chunk * chunk_size, (chunk + 1) * chunk_size
                seen_ids: set[int] = set()
                masks: dict[int, int] = {}
                fixed_values: dict[int, tuple[tuple[int, float], ...]] = {}

                with path.open("r", newline="", encoding="utf-8-sig") as handle:
                    reader = csv.DictReader(handle)
                    header = reader.fieldnames
                    if not header:
                        raise SystemExit(f"CSV has no header: {path}")
                    if expected_header is None:
                        expected_header = header
                    elif header != expected_header:
                        raise SystemExit(f"CSV schema mismatch in {path}")
                    required = {"resource_tier", "goal_id", "biscuit_id", "fixed_slot_mask"}
                    required |= {f"slot{i}_{field}" for i in range(4) for field in ("opt_idx", "value")}
                    if not required.issubset(header):
                        raise SystemExit(f"Missing fixed-slot columns in {path}")
                    if writer is None:
                        writer = csv.DictWriter(out, fieldnames=expected_header)
                        writer.writeheader()

                    chunk_rows = 0
                    for row in reader:
                        try:
                            row_tier = int(row["resource_tier"])
                            row_goal = int(row["goal_id"])
                            biscuit_id = int(row["biscuit_id"])
                            mask = int(row["fixed_slot_mask"])
                        except (KeyError, TypeError, ValueError) as exc:
                            raise SystemExit(f"Invalid identifiers in {path}: {exc}") from exc

                        if (row_tier, row_goal) != (tier, goal):
                            raise SystemExit(f"Wrong tier/goal in {path}")
                        if not start_id <= biscuit_id < end_id:
                            raise SystemExit(f"biscuit_id {biscuit_id} outside chunk range in {path}")
                        if mask.bit_count() != fixed_slots or mask >= 16 or mask < 0:
                            raise SystemExit(f"Invalid fixed_slot_mask={mask} for {fixed_slots} fixed slots in {path}")

                        state = tuple(
                            (int(row[f"slot{i}_opt_idx"]), float(row[f"slot{i}_value"]))
                            for i in range(4) if mask & (1 << i)
                        )
                        if biscuit_id in masks and masks[biscuit_id] != mask:
                            raise SystemExit(f"Fixed-slot mask changed within biscuit_id={biscuit_id} in {path}")
                        if biscuit_id in fixed_values and fixed_values[biscuit_id] != state:
                            raise SystemExit(f"A fixed slot changed within biscuit_id={biscuit_id} in {path}")
                        masks[biscuit_id] = mask
                        fixed_values[biscuit_id] = state
                        seen_ids.add(biscuit_id)
                        writer.writerow(row)  # Keep all observations, including repeated states.
                        chunk_rows += 1

                expected_ids = set(range(start_id, end_id))
                missing = expected_ids - seen_ids
                if missing:
                    raise SystemExit(f"Chunk {chunk} missing {len(missing)} biscuit IDs; first: {sorted(missing)[:10]}")
                if seen_ids != expected_ids:
                    raise SystemExit(f"Unexpected biscuit ID coverage in {path}")
                total_rows += chunk_rows

        if writer is None:
            raise SystemExit(f"No chunks processed for goal {goal}")
        os.replace(temp, output)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise

    return total_rows, expected_header


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tier", type=int, required=True)
    parser.add_argument("--fixed-slots", type=int, choices=(1, 2), required=True)
    parser.add_argument("--goals", type=parse_int_list, required=True)
    parser.add_argument("--chunks", type=parse_int_list, required=True)
    parser.add_argument("--chunk-size", type=int, required=True)
    args = parser.parse_args()

    if not 0 <= args.tier <= 4 or args.chunk_size <= 0:
        parser.error("tier must be 0..4 and chunk-size must be positive")
    if args.fixed_slots == 2 and any(goal not in (8, 9) for goal in args.goals):
        parser.error("two fixed completed slots are only valid for goal IDs 8 and 9")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    expected_header = None
    total_rows = 0
    for goal in args.goals:
        rows, expected_header = merge_goal(
            args.input_dir, args.output_dir, args.tier, goal,
            args.fixed_slots, args.chunks, args.chunk_size, expected_header,
        )
        total_rows += rows
        print(f"Validated fixed_slots={args.fixed_slots}, tier={args.tier}, goal={goal}: {rows} rows")

    print(f"Merged {len(args.goals) * len(args.chunks)} chunks; {total_rows} observations retained.")


if __name__ == "__main__":
    main()
