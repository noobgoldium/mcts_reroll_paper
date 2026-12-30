#!/usr/bin/env python3
"""Post-hoc continuous goal-quality reconstruction from existing MCTS CSVs.

The goal specifications and option value ranges below mirror the constants in
mcts_engine.cpp and mcts_fixed_slots.cpp. This does NOT alter compute_reward()
or the MCTS search itself.

As of the goal_quality_progress CSV column (see mcts_csv_schema.GOAL_QUALITY_COLUMN),
both engines also compute this exact formula natively per decision record and
write it as an additive, opt-in trailing column. This module's
goal_quality_from_frame() remains the correct reconstruction for any CSV
written before that column existed (q1_matched_at_switch_analysis.aggregate_file
prefers the engine-native column when present and falls back to this
module otherwise); keep both implementations in sync if the formula changes.

For each required target line:
- a slot with the wrong option contributes 0;
- a slot with the correct option contributes its value relative to the
  minimum-tier threshold, clipped to [0, 1].
The best required number of slots for each goal entry are selected, then
averaged over all required lines. Thus an under-tier matching option receives
fractional credit, while a completed target line receives 1.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

# Mirrors OPT_LO / OPT_HI in both C++ engines (option indices 0..11).
OPTION_LO = np.asarray(
    [3.0, 5.0, 3.0, 3.0, 3.0, 2.0, 5.0, 4.0, 2.0, 2.0, 5.0, 8.0],
    dtype=np.float64,
)
OPTION_HI = np.asarray(
    [7.5, 7.5, 15.0, 10.0, 7.0, 6.0, 10.0, 10.0, 5.0, 5.0, 15.0, 15.0],
    dtype=np.float64,
)

# get_tier() in C++ uses normalized thresholds 0.90 for tier 4 and 0.99 for tier 5.
MIN_TIER_RATIO = {4: 0.90, 5: 0.99}

# Mirrors the GOALS arrays in mcts_engine.cpp and mcts_fixed_slots.cpp:
# each tuple is (option_index, number_of_required_lines, minimum_tier).
GOAL_SPECS = {
    0: ((5, 4, 5),),
    1: ((5, 4, 4),),
    2: ((10, 4, 5),),
    3: ((10, 4, 4),),
    4: ((3, 4, 5),),
    5: ((3, 4, 4),),
    6: ((11, 4, 5),),
    7: ((11, 4, 4),),
    8: ((4, 2, 5), (3, 2, 5)),
    9: ((4, 2, 4), (3, 2, 4)),
}


def compute_goal_quality(
    goal_ids: Sequence[float] | np.ndarray,
    opt_indices: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    """Return [0, 1] goal-quality progress for rows of four biscuit slots.

    Args:
        goal_ids: One goal ID per row (0..9).
        opt_indices: Integer option indices with shape (rows, 4).
        values: Actual option values with shape (rows, 4).
    """
    ids = np.asarray(goal_ids, dtype=np.float64).reshape(-1)
    opts = np.asarray(opt_indices, dtype=np.float64)
    vals = np.asarray(values, dtype=np.float64)

    if opts.ndim == 1:
        opts = opts.reshape(1, -1)
    if vals.ndim == 1:
        vals = vals.reshape(1, -1)
    if opts.shape != vals.shape or opts.shape != (ids.size, 4):
        raise ValueError(
            "goal quality expects goal_ids=(N,), opt_indices=(N,4), values=(N,4); "
            f"got {ids.shape}, {opts.shape}, {vals.shape}"
        )
    if ids.size == 0:
        return np.empty(0, dtype=np.float64)
    if (
        not np.isfinite(ids).all()
        or not np.equal(ids, np.floor(ids)).all()
        or not np.isfinite(opts).all()
        or not np.equal(opts, np.floor(opts)).all()
        or not np.isfinite(vals).all()
    ):
        raise ValueError("goal quality inputs must contain finite numeric values")
    if ((ids < 0) | (ids > 9)).any():
        raise ValueError("goal_id must be in [0, 9]")
    if ((opts < 0) | (opts >= len(OPTION_LO))).any():
        raise ValueError("slot option indices must be in [0, 11]")

    ids = ids.astype(np.int64)
    opts = opts.astype(np.int64)
    result = np.empty(ids.size, dtype=np.float64)

    for goal_id, spec in GOAL_SPECS.items():
        mask = ids == goal_id
        if not mask.any():
            continue

        row_opts = opts[mask]
        row_vals = vals[mask]
        total_required = sum(required for _, required, _ in spec)
        accumulated = np.zeros(row_opts.shape[0], dtype=np.float64)

        for opt_idx, required, min_tier in spec:
            lo = OPTION_LO[opt_idx]
            hi = OPTION_HI[opt_idx]
            threshold = MIN_TIER_RATIO[min_tier]
            normalized = np.clip((row_vals - lo) / (hi - lo), 0.0, 1.0)
            slot_quality = np.where(
                row_opts == opt_idx,
                np.clip(normalized / threshold, 0.0, 1.0),
                0.0,
            )
            # One physical slot can satisfy only one required line. Taking the
            # best 'required' matching slots mirrors get_matched_slots()'s
            # distinct-slot assignment while retaining fractional values.
            best = np.sort(slot_quality, axis=1)[:, -required:]
            accumulated += best.sum(axis=1)

        result[mask] = accumulated / float(total_required)

    return np.clip(result, 0.0, 1.0)


def goal_quality_from_frame(
    frame: pd.DataFrame,
    *,
    goal_column: str = "goal_id",
    opt_columns: Sequence[str] | None = None,
    value_columns: Sequence[str] | None = None,
) -> np.ndarray:
    """Convenience adapter for MCTS trajectory or Q1 paired-comparison frames."""
    if opt_columns is None:
        opt_columns = [f"slot{slot}_opt_idx" for slot in range(4)]
    if value_columns is None:
        value_columns = [f"slot{slot}_value" for slot in range(4)]

    required = [goal_column, *opt_columns, *value_columns]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"goal-quality columns missing: {missing}")

    ids = pd.to_numeric(frame[goal_column], errors="coerce").to_numpy(dtype=float)
    opts = np.column_stack([
        pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        for column in opt_columns
    ])
    vals = np.column_stack([
        pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        for column in value_columns
    ])
    return compute_goal_quality(ids, opts, vals)
