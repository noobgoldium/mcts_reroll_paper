#!/usr/bin/env python3
"""Shared validation + merge core for MCTS chunk CSV files.

Both ``merge_mcts_chunks.py`` (general MCTS) and ``merge_fixed_slot_chunks.py``
(fixed initial-match MCTS) reuse :func:`merge_chunk_files`.  Common behaviour:

* every chunk must exist, be non-empty and have a header identical to the
  other chunks (and to ``expected_header`` when the caller carries one over);
* ``resource_tier`` / ``goal_id`` must match the requested tier/goal and
  ``biscuit_id`` must lie in the chunk's ID range, with no missing IDs;
* every observation (including repeated decision keys) is preserved;
* output is written to ``<name>.tmp`` and atomically renamed; the temporary
  file is removed on any failure;
* optional action-statistics columns (see ``ACTION_STAT_COLUMNS``) are
  validated when present and must be all-or-none (legacy CSVs pass).

Experiment-specific checks are injected through :class:`ChunkValidator`.
"""
from __future__ import annotations

import csv
import math
import os
from pathlib import Path

from mcts_csv_schema import (
    validate_header as validate_mcts_header,
    validate_mcts_row,
    GOAL_QUALITY_COLUMN,
)

# New columns appended by the engines (after slot3_match_score), in this order.
ACTION_STAT_COLUMNS = [
    "q_light_0", "q_light_1", "q_light_2", "q_light_3",
    "visits_general", "visits_light_0", "visits_light_1", "visits_light_2",
    "visits_light_3", "visits_stop", "legal_mask",
]
_VISIT_COLUMNS = ACTION_STAT_COLUMNS[4:10]  # action order: general, light0..3, stop
_Q_COLUMNS = ACTION_STAT_COLUMNS[:4]


class ChunkValidator:
    """Hook interface for experiment-specific validation (all no-ops)."""

    def on_chunk_start(self, path: Path, header: list[str]) -> None: ...
    def on_row(self, row: dict, path: Path) -> None: ...
    def on_chunk_end(self, path: Path, biscuit_ids: set[int]) -> None: ...


def check_action_stat_header(header: list[str], path: Path) -> bool:
    """Return True if the 11 action-stat columns are present.

    They must be the last header columns in order, except that a trailing
    ``goal_quality_progress`` column (an additive, opt-in diagnostic the
    engine may append after them) is allowed to follow.
    """
    present = [c in header for c in ACTION_STAT_COLUMNS]
    if not any(present):
        return False
    if not all(present):
        missing = [c for c, p in zip(ACTION_STAT_COLUMNS, present) if not p]
        raise SystemExit(f"Partial action-stat columns in {path}: missing {missing}")
    tail = header
    if tail and tail[-1] == GOAL_QUALITY_COLUMN:
        tail = tail[:-1]
    if tail[-len(ACTION_STAT_COLUMNS):] != ACTION_STAT_COLUMNS:
        raise SystemExit(
            f"Action-stat columns must be the last {len(ACTION_STAT_COLUMNS)} header "
            f"columns in the documented order (optionally followed only by "
            f"{GOAL_QUALITY_COLUMN!r}): {path}"
        )
    return True


def check_action_stat_row(row: dict, path: Path, has_decision_cols: bool) -> None:
    """Validate visits / q / legal_mask consistency for one row."""
    try:
        visits = [int(row[c]) for c in _VISIT_COLUMNS]
        legal = int(row["legal_mask"])
    except (KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"Invalid visits/legal_mask in {path}: {exc}") from exc
    if min(visits) < 0:
        raise SystemExit(f"Negative visit count in {path}: {visits}")
    if not 0 <= legal < 64:
        raise SystemExit(f"legal_mask {legal} outside 0..63 in {path}")

    for s, qcol in enumerate(_Q_COLUMNS):
        raw = row[qcol]
        if visits[1 + s] == 0:
            if raw not in ("", None):
                raise SystemExit(f"{qcol}={raw!r} but visits_light_{s}=0 in {path}")
        else:
            try:
                q = float(raw)
            except (TypeError, ValueError) as exc:
                raise SystemExit(f"{qcol} not numeric with visits>0 in {path}: {raw!r}") from exc
            if not math.isfinite(q):
                raise SystemExit(f"{qcol} not finite in {path}: {raw!r}")

    if has_decision_cols:
        try:
            terminal = int(row["terminal_reason"])
            best = int(row["best_action"])
        except (TypeError, ValueError) as exc:
            raise SystemExit(f"Invalid terminal_reason/best_action in {path}: {exc}") from exc
        if terminal == 0 and 0 <= best <= 5:
            if not legal >> best & 1:
                raise SystemExit(f"best_action {best} not set in legal_mask {legal} in {path}")
            if visits[best] <= 0:
                raise SystemExit(f"best_action {best} has zero visits in {path}")


def merge_chunk_files(
    *,
    chunk_paths: list[tuple[int, Path]],
    output: Path,
    tier: int,
    goal: int,
    chunk_size: int,
    expected_header: list[str] | None,
    schema_kind: str,
    validator: ChunkValidator | None = None,
) -> tuple[int, list[str]]:
    """Validate ``chunk_paths`` (``(chunk_index, path)`` pairs) and merge to ``output``.

    Returns ``(rows_written, header)``; pass ``header`` back as ``expected_header``
    for subsequent calls so every output shares one schema.
    """
    validator = validator or ChunkValidator()
    temporary_output = output.with_name(output.name + ".tmp")
    total_rows = 0

    try:
        with temporary_output.open("w", newline="", encoding="utf-8") as out_handle:
            writer: csv.DictWriter | None = None

            for chunk, path in chunk_paths:
                if not path.is_file() or path.stat().st_size == 0:
                    raise SystemExit(f"Missing or empty chunk CSV: {path}")

                start_id = chunk * chunk_size
                end_id = (chunk + 1) * chunk_size
                with path.open("r", newline="", encoding="utf-8-sig") as handle:
                    reader = csv.DictReader(handle)
                    header = reader.fieldnames
                    if not header:
                        raise SystemExit(f"CSV has no header: {path}")
                    header = list(header)
                    try:
                        validate_mcts_header(header, schema_kind, str(path))
                    except ValueError as exc:
                        raise SystemExit(str(exc)) from exc

                    if expected_header is None:
                        expected_header = header
                    elif header != expected_header:
                        raise SystemExit(f"CSV schema mismatch in {path}")

                    has_stats = check_action_stat_header(header, path)
                    has_decision_cols = "terminal_reason" in header and "best_action" in header
                    validator.on_chunk_start(path, header)

                    if writer is None:
                        writer = csv.DictWriter(out_handle, fieldnames=expected_header)
                        writer.writeheader()

                    ids: set[int] = set()
                    rows = 0
                    for row in reader:
                        try:
                            row_tier = int(row["resource_tier"])
                            row_goal = int(row["goal_id"])
                            biscuit_id = int(row["biscuit_id"])
                        except (KeyError, TypeError, ValueError) as exc:
                            raise SystemExit(f"Invalid identifying fields in {path}: {exc}") from exc

                        if row_tier != tier or row_goal != goal:
                            raise SystemExit(
                                f"Wrong tier/goal in {path}: got tier={row_tier}, goal={row_goal}"
                            )
                        if not start_id <= biscuit_id < end_id:
                            raise SystemExit(
                                f"biscuit_id {biscuit_id} is outside chunk {chunk} range "
                                f"[{start_id}, {end_id}) in {path}"
                            )
                        if has_stats:
                            check_action_stat_row(row, path, has_decision_cols)
                            try:
                                validate_mcts_row(row, schema_kind, path, reader.line_num + 1)
                            except ValueError as exc:
                                raise SystemExit(str(exc)) from exc
                        validator.on_row(row, path)

                        # Preserve every observation, including repeated decision keys.
                        writer.writerow(row)
                        ids.add(biscuit_id)
                        rows += 1

                    expected_ids = set(range(start_id, end_id))
                    missing_ids = expected_ids - ids
                    if missing_ids:
                        preview = sorted(missing_ids)[:10]
                        raise SystemExit(
                            f"Chunk {chunk} is incomplete: {len(missing_ids)} biscuit IDs "
                            f"have no CSV rows; first missing IDs: {preview}"
                        )
                    if ids != expected_ids:
                        raise SystemExit(f"Unexpected biscuit ID coverage in {path}")
                    validator.on_chunk_end(path, ids)

                total_rows += rows

        if writer is None:
            raise SystemExit(f"No CSV chunks were processed for {output.name}")
        os.replace(temporary_output, output)
    except BaseException:
        temporary_output.unlink(missing_ok=True)
        raise

    return total_rows, expected_header


def parse_int_list(value: str) -> list[int]:
    import argparse

    values = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not values or len(values) != len(set(values)):
        raise argparse.ArgumentTypeError("expected a non-empty comma-separated list without duplicates")
    return values
