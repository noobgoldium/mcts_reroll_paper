#!/usr/bin/env python3
"""Validate and merge MCTS chunk CSV files into one CSV per goal."""
from __future__ import annotations

import argparse
from pathlib import Path

from merge_common import merge_chunk_files, parse_int_list


def merge_goal(
    *,
    input_dir: Path,
    output_dir: Path,
    tier: int,
    goal: int,
    chunks: list[int],
    chunk_size: int,
    expected_header: list[str] | None,
) -> tuple[int, list[str]]:
    output = output_dir / f"biscuit_tier_{tier}_goal_{goal}_merged.csv"
    chunk_paths = [
        (chunk, input_dir / f"biscuit_tier_{tier}_goal_{goal}_chunk_{chunk}.csv")
        for chunk in chunks
    ]
    # General MCTS has no experiment-specific checks beyond the common ones.
    return merge_chunk_files(
        chunk_paths=chunk_paths,
        output=output,
        tier=tier,
        goal=goal,
        chunk_size=chunk_size,
        expected_header=expected_header,
        schema_kind="general",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tier", type=int, required=True)
    parser.add_argument("--goals", type=parse_int_list, required=True)
    parser.add_argument("--chunks", type=parse_int_list, required=True)
    parser.add_argument("--chunk-size", type=int, required=True)
    args = parser.parse_args()

    if args.chunk_size <= 0:
        parser.error("--chunk-size must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    expected_header: list[str] | None = None
    total_rows = 0

    for goal in args.goals:
        goal_rows, expected_header = merge_goal(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            tier=args.tier,
            goal=goal,
            chunks=args.chunks,
            chunk_size=args.chunk_size,
            expected_header=expected_header,
        )
        total_rows += goal_rows
        print(
            f"Validated tier={args.tier}, goal={goal}: "
            f"{len(args.chunks)} chunks, {goal_rows} rows"
        )

    print(
        f"Validation and merge complete: {len(args.goals) * len(args.chunks)} chunks, "
        f"{total_rows} rows -> {args.output_dir} "
        f"({len(args.goals)} goal CSV files)"
    )


if __name__ == "__main__":
    main()
