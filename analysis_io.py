#!/usr/bin/env python3
"""Shared, versioned CSV contract for Q1/Q2 summaries and plotting.

Q1 uses schema v2; pooled Q2 GO/STOP curves use schema v4. Legacy summaries are
accepted only through the documented compatibility adapters in the readers below.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

SCHEMA_VERSION = 2
Q2_SCHEMA_VERSION = 4
Q1_REQUIRED = {
    "goal_id", "resource_tier", "comparison_group", "biscuit_count",
    "success_rate", "success_ci95_low", "success_ci95_high",
}
Q2_REQUIRED_COMMON = {
    "goal_id", "resource_tier", "remaining_resource_ratio",
    "episodes", "decisions",
    "general_episodes", "fixed_1_episodes", "fixed_2_episodes",
    "mean_q_go", "q_go_ci95_low", "q_go_ci95_high",
    "mean_q_stop", "q_stop_ci95_low", "q_stop_ci95_high",
    "mean_q_margin", "q_margin_ci95_low", "q_margin_ci95_high",
    "mean_q_go_normalized", "q_go_normalized_ci95_low", "q_go_normalized_ci95_high",
    "mean_q_stop_normalized", "q_stop_normalized_ci95_low", "q_stop_normalized_ci95_high",
    "mean_q_margin_normalized", "q_margin_normalized_ci95_low", "q_margin_normalized_ci95_high",
    "mean_feynman_threshold", "meets_min_episodes",
}
Q2_AXIS_COLUMNS = {"remaining_resource_ratio"}
Q2_REQUIRED = Q2_REQUIRED_COMMON



def feynman_threshold(resource_ratio):
    """Ratio-standardized Feynman reference t(r)=sqrt(r)/(sqrt(r)+1)."""
    ratio = np.asarray(resource_ratio, dtype=np.float64)
    root = np.sqrt(np.maximum(ratio, 0.0))
    return root / (root + 1.0)


def _require_columns(df: pd.DataFrame, required: set[str], kind: str, path: str) -> None:
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path}: {kind} CSV schema columns missing: {missing}")


def _numeric(df: pd.DataFrame, columns: Iterable[str], path: str) -> None:
    for column in columns:
        if column in df.columns:
            converted = pd.to_numeric(df[column], errors="coerce")
            bad = df[column].notna() & converted.isna()
            if bad.any():
                raise ValueError(f"{path}: non-numeric values in {column}: {int(bad.sum())}")
            df[column] = converted


def _validate_integer_domain(df: pd.DataFrame, column: str, low: int, high: int, path: str) -> None:
    values = df[column].to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
        raise ValueError(f"{path}: {column} must contain finite integers")
    if ((values < low) | (values > high)).any():
        raise ValueError(f"{path}: {column} must be in [{low}, {high}]")


def _wilson_from_counts(successes: np.ndarray, totals: np.ndarray):
    """Vectorized 95% Wilson intervals reconstructed from integer counts."""
    successes = np.asarray(successes, dtype=np.float64)
    totals = np.asarray(totals, dtype=np.float64)
    if (
        not np.isfinite(successes).all()
        or not np.isfinite(totals).all()
        or (totals <= 0).any()
        or (successes < 0).any()
        or (successes > totals).any()
        or not np.equal(successes, np.floor(successes)).all()
        or not np.equal(totals, np.floor(totals)).all()
    ):
        raise ValueError("Wilson CI requires integer counts with 0 <= successes <= totals")

    z = 1.959963984540054
    p = successes / totals
    z2 = z * z
    denom = 1.0 + z2 / totals
    center = (p + z2 / (2.0 * totals)) / denom
    half = z * np.sqrt(
        p * (1.0 - p) / totals + z2 / (4.0 * totals * totals)
    ) / denom
    low = np.maximum(0.0, center - half)
    high = np.minimum(1.0, center + half)
    low[p == 0.0] = 0.0
    high[p == 1.0] = 1.0
    return p, low, high


def read_q1_summary(path: str | Path) -> pd.DataFrame:
    """Read Q1 summary; adapt v1 matched_at_switch labels to v2 comparison_group."""
    path = str(path)
    df = pd.read_csv(path)
    if "schema_version" in df.columns:
        versions = pd.to_numeric(df["schema_version"], errors="coerce").dropna().unique()
        if len(versions) and any(int(v) > SCHEMA_VERSION or int(v) < 1 for v in versions):
            raise ValueError(f"{path}: unsupported Q1 schema_version={versions.tolist()}")
    if "comparison_group" not in df.columns:
        if "matched_at_switch" not in df.columns:
            raise ValueError(f"{path}: Q1 needs comparison_group (or legacy matched_at_switch)")
        mas = pd.to_numeric(df["matched_at_switch"], errors="coerce")
        df["comparison_group"] = mas.map({1: "switch_1", 2: "switch_2"})
        df = df[df["comparison_group"].notna()].copy()
    _require_columns(df, Q1_REQUIRED, "Q1", path)
    numeric = [
        "goal_id", "resource_tier", "biscuit_count", "success_rate",
        "success_ci95_low", "success_ci95_high",
        "bg_spent_mean", "bg_spent_ci95_low", "bg_spent_ci95_high",
        "bl_spent_mean", "bl_spent_ci95_low", "bl_spent_ci95_high", "score_mean",
        "success_count", "partial_progress_count", "partial_quality_count",
        "observed_biscuit_count", "incomplete_count",
        "underexplored_stop_count", "completion_rate",
        "goal_progress_mean", "goal_progress_ci95_low", "goal_progress_ci95_high",
        "best_goal_progress_mean", "best_goal_progress_ci95_low", "best_goal_progress_ci95_high",
        "goal_quality_mean", "goal_quality_ci95_low", "goal_quality_ci95_high",
        "best_goal_quality_mean", "best_goal_quality_ci95_low", "best_goal_quality_ci95_high",
        "mcts_reward_mean", "mcts_reward_ci95_low", "mcts_reward_ci95_high",
    ]
    _numeric(df, numeric, path)
    _validate_integer_domain(df, "goal_id", 0, 9, path)
    _validate_integer_domain(df, "resource_tier", 0, 4, path)
    if (df["biscuit_count"] < 0).any():
        raise ValueError(f"{path}: biscuit_count cannot be negative")
    for count_column in (
        "success_count", "partial_progress_count", "partial_quality_count",
        "observed_biscuit_count", "incomplete_count",
        "underexplored_stop_count",
    ):
        if count_column in df.columns:
            values = df[count_column].dropna().to_numpy(dtype=float)
            if (
                not np.isfinite(values).all()
                or not np.equal(values, np.floor(values)).all()
                or (values < 0).any()
            ):
                raise ValueError(f"{path}: {count_column} must contain non-negative integers")
            if count_column in ("success_count", "partial_progress_count", "partial_quality_count"):
                if (df[count_column].dropna() > df.loc[df[count_column].notna(), "biscuit_count"]).any():
                    raise ValueError(f"{path}: {count_column} cannot exceed biscuit_count")
    if "observed_biscuit_count" in df.columns:
        observed = df["observed_biscuit_count"]
        if (observed.dropna() < df.loc[observed.notna(), "biscuit_count"]).any():
            raise ValueError(f"{path}: observed_biscuit_count cannot be smaller than completed biscuit_count")
    if {"observed_biscuit_count", "incomplete_count"}.issubset(df.columns):
        expected_incomplete = (
            df["observed_biscuit_count"] - df["biscuit_count"]
        )
        valid_counts = expected_incomplete.notna() & df["incomplete_count"].notna()
        if not np.array_equal(
            expected_incomplete.loc[valid_counts].to_numpy(dtype=float),
            df.loc[valid_counts, "incomplete_count"].to_numpy(dtype=float),
        ):
            raise ValueError(f"{path}: incomplete_count must equal observed_biscuit_count - biscuit_count")
    if {"underexplored_stop_count", "incomplete_count"}.issubset(df.columns):
        underexplored = df["underexplored_stop_count"]
        incomplete = df["incomplete_count"]
        valid_counts = underexplored.notna() & incomplete.notna()
        if (underexplored.loc[valid_counts] > incomplete.loc[valid_counts]).any():
            raise ValueError(f"{path}: underexplored_stop_count cannot exceed incomplete_count")
    if "completion_rate" in df.columns:
        values = df["completion_rate"].dropna()
        if ((values < -1e-9) | (values > 1.0 + 1e-9)).any():
            raise ValueError(f"{path}: completion_rate must be within [0, 1]")
    # Counts are the authoritative sufficient statistics. Rebuild the Wilson
    # interval here instead of trusting separately rounded CSV rate/CI fields.
    # This also repairs historical summaries whose CI was calculated with a
    # different interval implementation.
    if {"success_count", "biscuit_count"}.issubset(df.columns):
        success_counts = df["success_count"].to_numpy(dtype=float)
        totals = df["biscuit_count"].to_numpy(dtype=float)
        count_mask = (
            np.isfinite(success_counts) & np.isfinite(totals) & (totals > 0)
        )
        if count_mask.any():
            # A column read in as all-whole-number values (e.g. every rate in
            # a small CSV happens to be exactly 0.0 or 1.0) can be inferred as
            # int64 by pandas. Force float64 before writing the recomputed
            # Wilson bounds back in, or pandas >=3 raises LossySetitemError.
            for column in ("success_rate", "success_ci95_low", "success_ci95_high"):
                df[column] = df[column].astype(float)
            expected_rate, expected_low, expected_high = _wilson_from_counts(
                success_counts[count_mask], totals[count_mask]
            )
            stored_rate = df.loc[count_mask, "success_rate"].to_numpy(dtype=float)
            rate_mismatch = (
                np.isfinite(stored_rate)
                & (np.abs(stored_rate - expected_rate) > 1e-8)
            )
            if rate_mismatch.any():
                bad = df.loc[count_mask].iloc[np.flatnonzero(rate_mismatch)][
                    ["goal_id", "resource_tier", "comparison_group",
                     "success_count", "biscuit_count", "success_rate"]
                ].head(5).to_dict("records")
                raise ValueError(
                    f"{path}: success_rate inconsistent with success_count/biscuit_count: {bad}"
                )
            df.loc[count_mask, "success_rate"] = expected_rate
            df.loc[count_mask, "success_ci95_low"] = expected_low
            df.loc[count_mask, "success_ci95_high"] = expected_high

    for column in ("success_rate", "success_ci95_low", "success_ci95_high"):
        vals = df[column].dropna()
        if ((vals < -1e-9) | (vals > 1.0 + 1e-9)).any():
            raise ValueError(f"{path}: {column} must be within [0, 1]")
    ci = df[["success_ci95_low", "success_rate", "success_ci95_high"]]
    valid = ci.notna().all(axis=1)
    low = ci.loc[valid, "success_ci95_low"]
    rate = ci.loc[valid, "success_rate"]
    high = ci.loc[valid, "success_ci95_high"]
    # %.10g CSV serialization can reverse a bound and estimate by a few ulps.
    # Tolerate only that tiny representation error; material inversions still fail.
    tolerance = 2e-8
    invalid = (low > rate + tolerance) | (rate > high + tolerance) | (low > high + tolerance)
    if invalid.any():
        sample = ci.loc[valid].loc[invalid].head(5).to_dict("records")
        raise ValueError(
            f"{path}: Q1 success CI bounds must satisfy low <= rate <= high; "
            f"invalid rows={sample}"
        )
    if valid.any():
        df.loc[valid, "success_ci95_low"] = np.minimum(low.to_numpy(), rate.to_numpy())
        df.loc[valid, "success_ci95_high"] = np.maximum(high.to_numpy(), rate.to_numpy())

    progress_fields = (
        "goal_progress_mean", "goal_progress_ci95_low", "goal_progress_ci95_high",
        "best_goal_progress_mean", "best_goal_progress_ci95_low",
        "best_goal_progress_ci95_high",
        "goal_quality_mean", "goal_quality_ci95_low", "goal_quality_ci95_high",
        "best_goal_quality_mean", "best_goal_quality_ci95_low",
        "best_goal_quality_ci95_high",
    )
    for column in progress_fields:
        if column in df.columns:
            values = df[column].dropna()
            if ((values < -1e-9) | (values > 1.0 + 1e-9)).any():
                raise ValueError(f"{path}: {column} must be within [0, 1]")
    for mean_column, low_column, high_column in (
        ("goal_progress_mean", "goal_progress_ci95_low", "goal_progress_ci95_high"),
        ("best_goal_progress_mean", "best_goal_progress_ci95_low", "best_goal_progress_ci95_high"),
        ("goal_quality_mean", "goal_quality_ci95_low", "goal_quality_ci95_high"),
        ("best_goal_quality_mean", "best_goal_quality_ci95_low", "best_goal_quality_ci95_high"),
    ):
        if all(column in df.columns for column in (mean_column, low_column, high_column)):
            bounds = df[[low_column, mean_column, high_column]]
            ok = bounds.notna().all(axis=1)
            if (bounds.loc[ok, low_column] > bounds.loc[ok, mean_column]).any() or (
                bounds.loc[ok, mean_column] > bounds.loc[ok, high_column]
            ).any():
                raise ValueError(f"{path}: {mean_column} CI must satisfy low <= mean <= high")
    for column in ("mcts_reward_mean", "mcts_reward_ci95_low", "mcts_reward_ci95_high"):
        if column in df.columns and (df[column].dropna() < 0).any():
            raise ValueError(f"{path}: {column} cannot be negative")
    keys = ["goal_id", "resource_tier", "comparison_group"]
    if df.duplicated(keys).any():
        sample = df.loc[df.duplicated(keys, keep=False), keys].head(5).to_dict("records")
        raise ValueError(f"{path}: duplicate Q1 summary keys {keys}: {sample}")
    return df.sort_values(keys).reset_index(drop=True)


def _require_q2_summary_columns(df: pd.DataFrame, path: str) -> str:
    """Validate the pooled GO/STOP Q2 summary and return its ratio axis."""
    _require_columns(df, Q2_REQUIRED_COMMON, "Q2", path)
    axes = sorted(Q2_AXIS_COLUMNS.intersection(df.columns))
    if len(axes) != 1:
        raise ValueError(
            f"{path}: Q2 summary must contain exactly one curve axis "
            f"from {sorted(Q2_AXIS_COLUMNS)}; found {axes}"
        )
    return axes[0]


def _parse_bool(series: pd.Series, path: str, column: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    values = series.astype(str).str.strip().str.lower()
    mapped = values.map({"true": True, "false": False, "1": True, "0": False})
    if mapped.isna().any():
        raise ValueError(f"{path}: {column} must contain true/false values")
    return mapped.astype(bool)


def read_q2_summary(path: str | Path) -> pd.DataFrame:
    """Read and validate the pooled Q2 GO/STOP curve and ratio-based Feynman baseline."""
    path = str(path)
    df = pd.read_csv(path)
    if "schema_version" in df.columns:
        versions = pd.to_numeric(
            df["schema_version"], errors="coerce"
        ).dropna().unique()
        if len(versions) and any(
            int(version) != Q2_SCHEMA_VERSION for version in versions
        ):
            raise ValueError(
                f"{path}: expected Q2 schema_version={Q2_SCHEMA_VERSION}, "
                f"found {versions.tolist()}"
            )

    axis = _require_q2_summary_columns(df, path)
    numeric = [
        "goal_id", "resource_tier", axis, "episodes", "decisions",
        "general_episodes", "fixed_1_episodes", "fixed_2_episodes",
        "mean_q_go", "q_go_ci95_low", "q_go_ci95_high",
        "mean_q_stop", "q_stop_ci95_low", "q_stop_ci95_high",
        "mean_q_margin", "q_margin_ci95_low", "q_margin_ci95_high",
        "mean_q_go_normalized", "q_go_normalized_ci95_low", "q_go_normalized_ci95_high",
        "mean_q_stop_normalized", "q_stop_normalized_ci95_low", "q_stop_normalized_ci95_high",
        "mean_q_margin_normalized", "q_margin_normalized_ci95_low", "q_margin_normalized_ci95_high",
        "mean_feynman_threshold",
    ]
    _numeric(df, numeric, path)
    _validate_integer_domain(df, "goal_id", 0, 9, path)
    _validate_integer_domain(df, "resource_tier", 0, 4, path)
    for column in (
        "episodes", "decisions", "general_episodes",
        "fixed_1_episodes", "fixed_2_episodes",
    ):
        _validate_integer_domain(df, column, 0, 2**53, path)

    ratio = df[axis].to_numpy(dtype=float)
    if not np.isfinite(ratio).all() or ((ratio < 0.0) | (ratio > 1.0)).any():
        raise ValueError(f"{path}: {axis} must be finite and within [0, 1]")

    if df[["mean_q_go", "mean_q_stop", "mean_q_margin"]].isna().any().any():
        raise ValueError(f"{path}: mean GO/STOP Q values cannot be missing")
    if (df["decisions"] < df["episodes"]).any():
        raise ValueError(f"{path}: decisions must be >= episodes")
    source_total = (
        df["general_episodes"] + df["fixed_1_episodes"] + df["fixed_2_episodes"]
    )
    if not source_total.eq(df["episodes"]).all():
        raise ValueError(
            f"{path}: general/fixed_1/fixed_2 episode counts must sum to episodes"
        )

    # compute_reward() is bounded by 8.1: (2*1)^3 + (200/200)*0.1.
    q_reward_max = 8.1
    normalized_pairs = (
        ("mean_q_go", "mean_q_go_normalized"),
        ("mean_q_stop", "mean_q_stop_normalized"),
        ("mean_q_margin", "mean_q_margin_normalized"),
        ("q_go_ci95_low", "q_go_normalized_ci95_low"),
        ("q_go_ci95_high", "q_go_normalized_ci95_high"),
        ("q_stop_ci95_low", "q_stop_normalized_ci95_low"),
        ("q_stop_ci95_high", "q_stop_normalized_ci95_high"),
        ("q_margin_ci95_low", "q_margin_normalized_ci95_low"),
        ("q_margin_ci95_high", "q_margin_normalized_ci95_high"),
    )
    for raw_column, normalized_column in normalized_pairs:
        expected = df[raw_column].to_numpy(dtype=float) / q_reward_max
        actual = df[normalized_column].to_numpy(dtype=float)
        if not np.allclose(
            actual, expected, rtol=1e-7, atol=1e-9, equal_nan=True
        ):
            raise ValueError(
                f"{path}: {normalized_column} must equal {raw_column} / {q_reward_max}"
            )

    expected_feynman = feynman_threshold(ratio)
    actual_feynman = df["mean_feynman_threshold"].to_numpy(dtype=float)
    if not np.allclose(
        actual_feynman, expected_feynman, rtol=1e-7, atol=1e-9
    ):
        raise ValueError(
            f"{path}: Feynman threshold must be sqrt(remaining_resource_ratio) / "
            "(sqrt(remaining_resource_ratio) + 1)"
        )

    for column in (
        "mean_q_go_normalized", "q_go_normalized_ci95_low", "q_go_normalized_ci95_high",
        "mean_q_stop_normalized", "q_stop_normalized_ci95_low", "q_stop_normalized_ci95_high",
        "mean_feynman_threshold",
    ):
        values = df[column].dropna()
        if ((values < -1e-8) | (values > 1.0 + 1e-8)).any():
            raise ValueError(f"{path}: {column} must be within [0, 1]")

    if not np.allclose(
        df["mean_q_margin_normalized"].to_numpy(dtype=float),
        (
            df["mean_q_go_normalized"] - df["mean_q_stop_normalized"]
        ).to_numpy(dtype=float),
        rtol=1e-7, atol=1e-9,
    ):
        raise ValueError(
            f"{path}: normalized Q margin must equal normalized GO - STOP"
        )

    for metric in ("go", "stop", "margin"):
        low = df[f"q_{metric}_normalized_ci95_low"]
        high = df[f"q_{metric}_normalized_ci95_high"]
        valid = low.notna() & high.notna()
        if (low.loc[valid] > high.loc[valid]).any():
            raise ValueError(f"{path}: Q2 {metric} CI lower bound exceeds upper bound")

    df["meets_min_episodes"] = _parse_bool(
        df["meets_min_episodes"], path, "meets_min_episodes"
    )
    keys = ["goal_id", "resource_tier", axis]
    if df.duplicated(keys).any():
        sample = df.loc[df.duplicated(keys, keep=False), keys].head(5).to_dict("records")
        raise ValueError(f"{path}: duplicate Q2 summary keys {keys}: {sample}")
    return df.sort_values(keys).reset_index(drop=True)


def write_analysis_csv(
    df: pd.DataFrame,
    path: str | Path,
    kind: str,
    sort_by: Iterable[str] | None = None,
) -> None:
    """Write a deterministic v2 analysis CSV without pandas index columns."""
    if kind == "q1":
        _require_columns(df, Q1_REQUIRED, "Q1 output", str(path))
    elif kind == "q2":
        _require_q2_summary_columns(df, str(path))
    else:
        raise ValueError(f"unknown analysis kind: {kind}")
    out = df.copy()
    out["schema_version"] = Q2_SCHEMA_VERSION if kind == "q2" else SCHEMA_VERSION
    out = out[["schema_version"] + [column for column in out.columns if column != "schema_version"]]
    if sort_by:
        missing = set(sort_by) - set(out.columns)
        if missing:
            raise ValueError(f"{path}: sort columns missing: {sorted(missing)}")
        out = out.sort_values(list(sort_by), kind="stable")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, float_format="%.10g", lineterminator="\n")


def write_event_csv(
    df: pd.DataFrame,
    path: str | Path,
    sort_by: Iterable[str] | None = None,
) -> None:
    """Write the long-form Q2 event table using the same v2 CSV conventions."""
    _require_columns(df, Q2_EVENT_REQUIRED, "Q2 event output", str(path))
    out = df.copy()
    out["schema_version"] = SCHEMA_VERSION
    out = out[["schema_version"] + [column for column in out.columns if column != "schema_version"]]
    if sort_by:
        missing = set(sort_by) - set(out.columns)
        if missing:
            raise ValueError(f"{path}: sort columns missing: {sorted(missing)}")
        out = out.sort_values(list(sort_by), kind="stable")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, float_format="%.10g", lineterminator="\\n")
