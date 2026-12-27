#!/usr/bin/env python3
"""Shared, versioned CSV contract for Q1/Q2 summaries and plotting.

Schema v2 keeps experiment identity explicit. Legacy summaries are accepted only
through the documented compatibility adapters in the readers below.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

SCHEMA_VERSION = 2
Q1_REQUIRED = {
    "goal_id", "resource_tier", "comparison_group", "biscuit_count",
    "success_rate", "success_ci95_low", "success_ci95_high",
}
Q2_REQUIRED_COMMON = {
    "goal_id", "resource_tier", "source", "episodes", "events",
    "mean_slot_score_ratio", "score_ci95_low", "score_ci95_high",
    "mean_feynman_reference", "meets_min_episodes",
}
Q2_AXIS_COLUMNS = {"n_light_remaining", "x_light_spent"}
# Backward-compatible alias for callers that specifically expect the remaining-count form.
Q2_REQUIRED = Q2_REQUIRED_COMMON | {"n_light_remaining"}
Q2_EVENT_REQUIRED = {
    "source", "episode_id", "resource_tier", "goal_id", "biscuit_id",
    "slot", "x_light_spent", "n_light_remaining", "slot_score_ratio",
    "feynman_reference",
}


def feynman_threshold(n):
    n = np.asarray(n, dtype=np.float64)
    root = np.sqrt(np.maximum(n, 0.0))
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
    """Validate common Q2 fields and return the single independent curve axis."""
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
    """Read either remaining-count (n) or consumed-count (x) Q2 curve summaries.

    The two curve families have different independent variables. A summary must
    carry exactly one of n_light_remaining or x_light_spent; Feynman's closed-form
    threshold can be checked directly only on the remaining-count axis.
    """
    path = str(path)
    df = pd.read_csv(path)
    if "schema_version" in df.columns:
        versions = pd.to_numeric(df["schema_version"], errors="coerce").dropna().unique()
        if len(versions) and any(int(v) > SCHEMA_VERSION or int(v) < 1 for v in versions):
            raise ValueError(f"{path}: unsupported Q2 schema_version={versions.tolist()}")
    if "source" not in df.columns:
        df["source"] = "combined_legacy"

    axis = _require_q2_summary_columns(df, path)
    numeric = [
        "goal_id", "resource_tier", "n_light_remaining", "x_light_spent",
        "episodes", "events", "mean_slot_score_ratio", "score_ci95_low",
        "score_ci95_high", "mean_feynman_reference",
        "mean_difference_score_minus_feynman",
        "difference_ci95_low", "difference_ci95_high",
        "mean_goal_quality_progress", "goal_quality_ci95_low", "goal_quality_ci95_high",
    ]
    _numeric(df, numeric, path)
    _validate_integer_domain(df, "goal_id", 0, 9, path)
    _validate_integer_domain(df, "resource_tier", 0, 4, path)

    axis_values = df[axis].to_numpy(dtype=float)
    if (
        not np.isfinite(axis_values).all()
        or not np.equal(axis_values, np.floor(axis_values)).all()
        or (axis_values < 0).any()
    ):
        raise ValueError(f"{path}: {axis} must contain finite non-negative integers")

    for column in ("episodes", "events"):
        if (df[column] < 0).any():
            raise ValueError(f"{path}: {column} cannot be negative")
    for column in (
        "mean_slot_score_ratio", "score_ci95_low", "score_ci95_high",
        "mean_feynman_reference", "mean_goal_quality_progress",
        "goal_quality_ci95_low", "goal_quality_ci95_high",
    ):
        if column not in df.columns:
            continue
        vals = df[column].dropna()
        if ((vals < -1e-6) | (vals > 1.0 + 1e-6)).any():
            raise ValueError(f"{path}: {column} must be within [0, 1]")

    quality_ci_columns = {
        "goal_quality_ci95_low", "mean_goal_quality_progress",
        "goal_quality_ci95_high",
    }
    if quality_ci_columns.issubset(df.columns):
        bounds = df[[
            "goal_quality_ci95_low", "mean_goal_quality_progress",
            "goal_quality_ci95_high",
        ]]
        valid = bounds.notna().all(axis=1)
        if (
            (bounds.loc[valid, "goal_quality_ci95_low"] > bounds.loc[valid, "mean_goal_quality_progress"]).any()
            or (bounds.loc[valid, "mean_goal_quality_progress"] > bounds.loc[valid, "goal_quality_ci95_high"]).any()
        ):
            raise ValueError(f"{path}: goal-quality CI must satisfy low <= mean <= high")

    df["meets_min_episodes"] = _parse_bool(
        df["meets_min_episodes"], path, "meets_min_episodes"
    )
    if axis == "n_light_remaining":
        expected = feynman_threshold(axis_values)
        actual = df["mean_feynman_reference"].to_numpy(dtype=float)
        if not np.allclose(actual, expected, rtol=1e-6, atol=1e-6, equal_nan=False):
            raise ValueError(
                f"{path}: mean_feynman_reference does not match sqrt(n)/(sqrt(n)+1)"
            )

    keys = ["source", "goal_id", "resource_tier"]
    if "slot" in df.columns:
        keys.append("slot")
    keys.append(axis)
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
    out["schema_version"] = SCHEMA_VERSION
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
