#!/usr/bin/env python3
"""Q2: pooled MCTS GO/STOP Q-score curves over remaining light-dough ratio.

The three input cohorts (general, fixed_1, fixed_2) are pooled into one curve.
The source is retained only as an episode-identity component and as per-point
composition counts; it is not a curve grouping dimension.

X:
    current budget_l / bl_remaining_at_switch, binned in 5 percentage-point bins.
Y:
    GO   = q_continue, the largest Q among legal continue actions (light rerolls
           only while light_session_active is true).
    STOP = q_stop, the Q of ACTION_STOP.

Only complete light-session decision rows are eligible: terminal_reason == 0,
both STOP and best-GO actions have visits, and every legal light action was
visited. This avoids treating an incompletely explored action set as a valid
GO/STOP comparison.

Bootstrap unit:
    one biscuit episode, not one decision row. Multiple decisions from the same
    episode and ratio bin are averaged first, then episodes are resampled.
    Paired resamples are used for GO, STOP, and GO-minus-STOP confidence
    intervals. Resampling is batched to bound peak memory.

Stop/go threshold (practical "체감 지점"):
    reroll_light is a risk-free preview/confirm action (a reroll is kept only
    if it does not score worse), so pooled over all states GO weakly dominates
    STOP almost everywhere -- a sign-reversal boundary rarely exists. Instead
    of that boundary, this module also bins decisions by the *current* biscuit
    state (goal_quality_progress, in 10 width-0.1 bins) crossed with the
    existing remaining-resource-ratio bins, and derives a practical threshold:
    the quality level at which the GO-STOP margin has decayed to 10% of its
    best value for that remaining-resource ratio. Past that point, continuing
    is technically still weakly better but the expected gain is small enough
    that stopping is the practical choice. See summarize_quality_grid() and
    derive_stop_threshold().
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_io import write_analysis_csv
from goal_quality import goal_quality_from_frame
from mcts_csv_schema import GOAL_QUALITY_COLUMN, validate_header as validate_mcts_header

SEED = 42
CSV_CHUNK_SIZE = 250_000
RESOURCE_RATIO_BIN_WIDTH = 0.05
RESOURCE_RATIO_BIN_COUNT = 20
QUALITY_BIN_WIDTH = 0.1
QUALITY_BIN_COUNT = 10
STOP_THRESHOLD_DECAY_FRACTION = 0.10
BOOTSTRAP_MAX_ELEMENTS = 500_000
Q2_REWARD_MAX = 8.1  # upper bound of compute_reward(): 2^3 + 0.1
IDENTITY = ["resource_tier", "goal_id", "biscuit_id", "rng_seed"]
PARTIAL_COLUMNS = [
    "source", "resource_tier", "goal_id", "episode_id", "ratio_bin",
    "quality_bin", "q_go_sum", "q_stop_sum", "decisions",
]
SLOT_OPT_COLUMNS = [f"slot{slot}_opt_idx" for slot in range(4)]
SLOT_VALUE_COLUMNS = [f"slot{slot}_value" for slot in range(4)]


def _required_columns() -> set[str]:
    required = set(IDENTITY + [
        "budget_l", "bl_remaining_at_switch", "decision_step",
        "terminal_reason", "light_session_active", "q_stop", "q_continue",
        "q_stop_visits", "q_continue_visits", "legal_mask",
    ])
    required.update(f"visits_light_{slot}" for slot in range(4))
    return required


def _legacy_fixed1_integrity_mask(frame: pd.DataFrame) -> pd.Series:
    """Audit old fixed_1 rows whose CSV predates fixed_slot_policy_version."""
    required = set(IDENTITY + ["decision_step", "fixed_slot_mask"])
    for slot in range(4):
        required.update({f"slot{slot}_opt_idx", f"slot{slot}_value"})
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"legacy fixed_1 integrity audit missing columns: {missing}")

    ordered = frame.sort_values(IDENTITY + ["decision_step"], kind="stable").copy()
    grouped = ordered.groupby(IDENTITY, sort=False, dropna=False)
    mask_first = grouped["fixed_slot_mask"].transform("first")
    mask_values = pd.to_numeric(ordered["fixed_slot_mask"], errors="coerce")
    valid = mask_values.notna() & mask_values.eq(mask_first)

    for slot in range(4):
        locked = (
            pd.to_numeric(mask_first, errors="coerce").fillna(0).astype("int64")
            & (1 << slot)
        ).ne(0)
        initial_opt = grouped[f"slot{slot}_opt_idx"].transform("first")
        initial_value = grouped[f"slot{slot}_value"].transform("first")
        current_opt = pd.to_numeric(ordered[f"slot{slot}_opt_idx"], errors="coerce")
        current_value = pd.to_numeric(ordered[f"slot{slot}_value"], errors="coerce")
        same = current_opt.eq(initial_opt) & np.isclose(
            current_value.to_numpy(dtype=float),
            pd.to_numeric(initial_value, errors="coerce").to_numpy(dtype=float),
            rtol=0.0, atol=1e-5, equal_nan=False,
        )
        valid &= ~locked | same

    episode_valid = valid.groupby(
        [ordered[column] for column in IDENTITY], sort=False, dropna=False
    ).transform("all")
    rejected = int(ordered.loc[~episode_valid, IDENTITY].drop_duplicates().shape[0])
    if rejected:
        print(f"  legacy fixed_1 무결성 실패 episode {rejected:,}건 제외", flush=True)
    return episode_valid.reindex(frame.index, fill_value=False)


def _empty_partial() -> pd.DataFrame:
    return pd.DataFrame(columns=PARTIAL_COLUMNS)


def _extract_episode_bin_partial(
    frame: pd.DataFrame, source: str, source_file: str, has_quality_column: bool
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Extract fully explored light-session GO/STOP decisions and compact them.

    The returned table is already reduced to source × episode × ratio-bin
    sums, so reading large CSVs in chunks does not retain all decision rows.
    """
    stats = {
        "light_decisions": 0,
        "both_actions_visited": 0,
        "complete_go_coverage": 0,
        "eligible_decisions": 0,
    }
    if frame.empty:
        return _empty_partial(), stats

    numeric_columns = [
        "resource_tier", "goal_id", "biscuit_id", "budget_l",
        "bl_remaining_at_switch", "decision_step", "terminal_reason",
        "light_session_active", "q_stop", "q_continue", "q_stop_visits",
        "q_continue_visits", "legal_mask",
        *[f"visits_light_{slot}" for slot in range(4)],
    ]
    data = frame.copy()
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    is_light_decision = (
        data["light_session_active"].eq(1)
        & data["terminal_reason"].eq(0)
    )
    stats["light_decisions"] = int(is_light_decision.sum())
    if not is_light_decision.any():
        return _empty_partial(), stats

    data = data.loc[is_light_decision].copy()
    both_visited = (
        data["q_stop_visits"].gt(0)
        & data["q_continue_visits"].gt(0)
    )
    stats["both_actions_visited"] = int(both_visited.sum())
    data = data.loc[both_visited].copy()
    if data.empty:
        return _empty_partial(), stats

    legal_mask = data["legal_mask"].to_numpy(dtype=float)
    if (
        not np.isfinite(legal_mask).all()
        or not np.equal(legal_mask, np.floor(legal_mask)).all()
        or (legal_mask < 0).any()
        or (legal_mask > 63).any()
    ):
        raise ValueError(f"{source}:{source_file}: invalid legal_mask in Q2 decision rows")
    legal_mask = legal_mask.astype(np.int64)
    if (legal_mask & 1).any():
        raise ValueError(
            f"{source}:{source_file}: General is marked legal during light_session_active"
        )

    visited_light_mask = np.zeros(len(data), dtype=np.int64)
    for slot in range(4):
        visits = data[f"visits_light_{slot}"].to_numpy(dtype=float)
        if not np.isfinite(visits).all() or (visits < 0).any():
            raise ValueError(
                f"{source}:{source_file}: invalid visits_light_{slot} in Q2 decision rows"
            )
        visited_light_mask |= (visits > 0).astype(np.int64) << (slot + 1)

    legal_light_mask = legal_mask & 0b11110
    complete_go_coverage = (
        (legal_light_mask != 0)
        & ((legal_light_mask & ~visited_light_mask) == 0)
    )
    stats["complete_go_coverage"] = int(complete_go_coverage.sum())
    data = data.loc[complete_go_coverage].copy()
    if data.empty:
        return _empty_partial(), stats

    q_go = data["q_continue"].to_numpy(dtype=float)
    q_stop = data["q_stop"].to_numpy(dtype=float)
    if (
        not np.isfinite(q_go).all()
        or not np.isfinite(q_stop).all()
        or (q_go < 0).any()
        or (q_stop < 0).any()
    ):
        raise ValueError(
            f"{source}:{source_file}: visited GO/STOP actions have invalid Q values"
        )

    current = data["budget_l"].to_numpy(dtype=float)
    initial = data["bl_remaining_at_switch"].to_numpy(dtype=float)
    invalid_budget = (
        ~np.isfinite(current) | ~np.isfinite(initial)
        | (initial <= 0) | (current < 0)
    )
    if invalid_budget.any():
        raise ValueError(
            f"{source}:{source_file}: Q2 decision rows contain invalid remaining-resource values"
        )
    ratio = current / initial
    invalid_ratio = (ratio < -1e-6) | (ratio > 1.0 + 1e-6) | ~np.isfinite(ratio)
    if invalid_ratio.any():
        sample = ratio[invalid_ratio][:5].tolist()
        raise ValueError(
            f"{source}:{source_file}: remaining resource ratio outside [0,1]: {sample}"
        )
    ratio = np.clip(ratio, 0.0, 1.0)
    bins = np.floor(ratio / RESOURCE_RATIO_BIN_WIDTH).astype(np.int16)
    bins = np.clip(bins, 0, RESOURCE_RATIO_BIN_COUNT - 1)

    # Current biscuit state at this decision: how close the four slots already
    # are to the goal, independent of how much resource remains. Prefer the
    # engine-native column (mcts_engine.cpp's goal_quality_progress()); fall
    # back to the post-hoc reconstruction for CSVs predating that column.
    if has_quality_column:
        quality = pd.to_numeric(data[GOAL_QUALITY_COLUMN], errors="coerce").to_numpy(dtype=float)
    else:
        quality = goal_quality_from_frame(data)
    if not np.isfinite(quality).all() or (quality < -1e-6).any() or (quality > 1.0 + 1e-6).any():
        raise ValueError(
            f"{source}:{source_file}: goal_quality_progress outside [0,1] in Q2 decision rows"
        )
    quality = np.clip(quality, 0.0, 1.0)
    quality_bins = np.floor(quality / QUALITY_BIN_WIDTH).astype(np.int16)
    quality_bins = np.clip(quality_bins, 0, QUALITY_BIN_COUNT - 1)

    tier = data["resource_tier"].to_numpy(dtype=float)
    goal = data["goal_id"].to_numpy(dtype=float)
    biscuit = data["biscuit_id"].to_numpy(dtype=float)
    if (
        not np.isfinite(tier).all()
        or not np.equal(tier, np.floor(tier)).all()
        or ((tier < 0) | (tier > 4)).any()
        or not np.isfinite(goal).all()
        or not np.equal(goal, np.floor(goal)).all()
        or ((goal < 0) | (goal > 9)).any()
        or not np.isfinite(biscuit).all()
        or not np.equal(biscuit, np.floor(biscuit)).all()
    ):
        raise ValueError(f"{source}:{source_file}: invalid episode identity in Q2 rows")

    # rng_seed can be an unsigned 64-bit value; preserve its exact text form.
    episode_id = (
        source + ":"
        + data["resource_tier"].astype("int64").astype(str) + ":"
        + data["goal_id"].astype("int64").astype(str) + ":"
        + data["biscuit_id"].astype("int64").astype(str) + ":"
        + data["rng_seed"].astype("string").fillna("<missing>")
    )
    if episode_id.str.contains("<missing>", regex=False).any():
        raise ValueError(f"{source}:{source_file}: missing rng_seed in Q2 decision rows")

    stats["eligible_decisions"] = int(len(data))
    rows = pd.DataFrame({
        "source": source,
        "resource_tier": data["resource_tier"].astype("int64").to_numpy(),
        "goal_id": data["goal_id"].astype("int64").to_numpy(),
        "episode_id": episode_id.to_numpy(),
        "ratio_bin": bins,
        "quality_bin": quality_bins,
        "q_go_sum": q_go,
        "q_stop_sum": q_stop,
        "decisions": 1,
    })
    grouped = rows.groupby(
        ["source", "resource_tier", "goal_id", "episode_id", "ratio_bin", "quality_bin"],
        as_index=False, sort=False,
    ).agg(
        q_go_sum=("q_go_sum", "sum"),
        q_stop_sum=("q_stop_sum", "sum"),
        decisions=("decisions", "sum"),
    )
    return grouped.reindex(columns=PARTIAL_COLUMNS), stats


def load_decision_points(
    sources: list[tuple[str, str, str]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load all three source cohorts.

    Returns (per_episode, per_episode_quality):
      - per_episode: one row per episode × ratio bin, pooled across current
        quality state. Feeds summarize_curve()'s existing pooled curve
        (unchanged behavior).
      - per_episode_quality: one row per episode × ratio bin × quality bin
        (the current biscuit state at the decision). Feeds
        summarize_quality_grid()/derive_stop_threshold().
    """
    required = _required_columns()
    partial_frames: list[pd.DataFrame] = []
    files_by_source: dict[str, int] = {}
    stats_by_source: dict[str, dict[str, int]] = {}

    for csv_dir, pattern, source in sources:
        files = sorted(glob.glob(os.path.join(csv_dir, pattern)))
        if not files and source == "general":
            files = sorted(glob.glob(os.path.join(csv_dir, "biscuit_tier_*.csv")))
        files_by_source[source] = len(files)
        stats = {
            "light_decisions": 0,
            "both_actions_visited": 0,
            "complete_go_coverage": 0,
            "eligible_decisions": 0,
        }
        if not files:
            raise FileNotFoundError(
                f"필수 Q2 소스 파일 없음: {source} ({csv_dir}/{pattern})"
            )

        for path in files:
            header = pd.read_csv(path, nrows=0).columns.tolist()
            schema_kind = "general" if source == "general" else "fixed"
            legacy_fixed = schema_kind == "fixed" and "fixed_slot_policy_version" not in header
            validate_mcts_header(
                header, schema_kind, path, allow_legacy_fixed=legacy_fixed
            )
            missing = sorted(required - set(header))
            if missing:
                raise ValueError(f"{path}: Q2 GO/STOP 컬럼 누락: {missing}")

            has_quality_column = GOAL_QUALITY_COLUMN in header
            usecols = set(required)
            if "fixed_slot_policy_version" in header:
                usecols.add("fixed_slot_policy_version")
            if legacy_fixed and source == "fixed_1":
                usecols.add("fixed_slot_mask")
                for slot in range(4):
                    usecols.update({f"slot{slot}_opt_idx", f"slot{slot}_value"})
            if has_quality_column:
                usecols.add(GOAL_QUALITY_COLUMN)
            else:
                # Need these to reconstruct goal_quality_progress post-hoc for
                # CSVs that predate the engine-native column (goal_id is
                # already part of IDENTITY/required).
                usecols.update(SLOT_OPT_COLUMNS)
                usecols.update(SLOT_VALUE_COLUMNS)

            if legacy_fixed and source == "fixed_1":
                # The legacy integrity audit needs all rows of an episode together.
                chunks = [pd.read_csv(path, usecols=sorted(usecols))]
            else:
                chunks = pd.read_csv(
                    path, usecols=sorted(usecols), chunksize=CSV_CHUNK_SIZE
                )

            for chunk in chunks:
                if "fixed_slot_policy_version" in chunk.columns:
                    versions = pd.to_numeric(
                        chunk["fixed_slot_policy_version"], errors="coerce"
                    )
                    if versions.isna().any() or not versions.eq(1).all():
                        raise ValueError(
                            f"{path}: unsupported fixed_slot_policy_version values "
                            f"{sorted(versions.dropna().unique().tolist())}"
                        )

                if legacy_fixed and source == "fixed_1":
                    keep = _legacy_fixed1_integrity_mask(chunk)
                    before = chunk[IDENTITY].drop_duplicates().shape[0]
                    chunk = chunk.loc[keep].copy()
                    after = chunk[IDENTITY].drop_duplicates().shape[0]
                    print(
                        f"  legacy fixed_1 감사 통과 episode: {after:,}/{before:,}",
                        flush=True,
                    )
                    if chunk.empty:
                        continue

                compact, chunk_stats = _extract_episode_bin_partial(
                    chunk, source, os.path.basename(path), has_quality_column
                )
                if not compact.empty:
                    partial_frames.append(compact)
                for key, value in chunk_stats.items():
                    stats[key] += value

        stats_by_source[source] = stats

    if not partial_frames:
        raise RuntimeError(
            "세 소스에서 유효한 GO/STOP Q 표본을 찾지 못했습니다. "
            "light-session, action visit, terminal_reason 조건을 확인하십시오."
        )

    partials = pd.concat(partial_frames, ignore_index=True)
    episode_keys = [
        "source", "resource_tier", "goal_id", "episode_id", "ratio_bin"
    ]
    per_episode = partials.groupby(
        episode_keys, as_index=False, sort=True
    ).agg(
        q_go_sum=("q_go_sum", "sum"),
        q_stop_sum=("q_stop_sum", "sum"),
        decisions=("decisions", "sum"),
    )
    per_episode["mean_q_go"] = per_episode["q_go_sum"] / per_episode["decisions"]
    per_episode["mean_q_stop"] = per_episode["q_stop_sum"] / per_episode["decisions"]
    per_episode["remaining_resource_ratio"] = (
        per_episode["ratio_bin"] + 0.5
    ) * RESOURCE_RATIO_BIN_WIDTH
    per_episode = per_episode[[
        "source", "resource_tier", "goal_id", "episode_id",
        "remaining_resource_ratio", "mean_q_go", "mean_q_stop", "decisions",
    ]]

    # Same episode × ratio-bin aggregation, but keeping the current-state
    # (quality_bin) dimension instead of pooling across it. Used only by
    # summarize_quality_grid()/derive_stop_threshold(); summarize_curve()'s
    # pooled ratio-only curve above is unaffected.
    quality_episode_keys = episode_keys + ["quality_bin"]
    per_episode_quality = partials.groupby(
        quality_episode_keys, as_index=False, sort=True
    ).agg(
        q_go_sum=("q_go_sum", "sum"),
        q_stop_sum=("q_stop_sum", "sum"),
        decisions=("decisions", "sum"),
    )
    per_episode_quality["mean_q_go"] = (
        per_episode_quality["q_go_sum"] / per_episode_quality["decisions"]
    )
    per_episode_quality["mean_q_stop"] = (
        per_episode_quality["q_stop_sum"] / per_episode_quality["decisions"]
    )
    per_episode_quality["remaining_resource_ratio"] = (
        per_episode_quality["ratio_bin"] + 0.5
    ) * RESOURCE_RATIO_BIN_WIDTH
    per_episode_quality["current_quality"] = (
        per_episode_quality["quality_bin"] + 0.5
    ) * QUALITY_BIN_WIDTH
    per_episode_quality = per_episode_quality[[
        "source", "resource_tier", "goal_id", "episode_id",
        "remaining_resource_ratio", "quality_bin", "current_quality",
        "mean_q_go", "mean_q_stop", "decisions",
    ]]

    print(f"소스별 입력 CSV 수: {files_by_source}")
    for source, stats in stats_by_source.items():
        print(f"{source} GO/STOP 상태: {stats}")
    print(f"episode × 자원비율 구간 표본: {len(per_episode):,}")
    print(f"독립 biscuit episode: {per_episode['episode_id'].nunique():,}")
    return per_episode, per_episode_quality


def _paired_bootstrap_ci(
    q_go: np.ndarray,
    q_stop: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
    max_elements: int = BOOTSTRAP_MAX_ELEMENTS,
) -> tuple[float, float, float, float, float, float]:
    """Paired episode bootstrap with bounded temporary arrays."""
    q_go = np.asarray(q_go, dtype=float)
    q_stop = np.asarray(q_stop, dtype=float)
    valid = np.isfinite(q_go) & np.isfinite(q_stop)
    q_go, q_stop = q_go[valid], q_stop[valid]
    if q_go.size < 2 or n_boot <= 0:
        return (np.nan,) * 6

    margin = q_go - q_stop
    go_means = np.empty(n_boot, dtype=float)
    stop_means = np.empty(n_boot, dtype=float)
    margin_means = np.empty(n_boot, dtype=float)
    batch_size = max(1, min(128, max_elements // q_go.size))
    index_dtype = np.int32 if q_go.size <= np.iinfo(np.int32).max else np.int64

    for start in range(0, n_boot, batch_size):
        end = min(n_boot, start + batch_size)
        draws = rng.integers(
            0, q_go.size, size=(end - start, q_go.size), dtype=index_dtype
        )
        go_means[start:end] = q_go[draws].mean(axis=1)
        stop_means[start:end] = q_stop[draws].mean(axis=1)
        margin_means[start:end] = margin[draws].mean(axis=1)
        del draws

    go_low, go_high = np.quantile(go_means, [0.025, 0.975])
    stop_low, stop_high = np.quantile(stop_means, [0.025, 0.975])
    margin_low, margin_high = np.quantile(margin_means, [0.025, 0.975])
    return tuple(float(value) for value in (
        go_low, go_high, stop_low, stop_high, margin_low, margin_high
    ))


def summarize_curve(
    episode_points: pd.DataFrame,
    min_episodes: int,
    n_boot: int,
    seed: int,
) -> pd.DataFrame:
    """Pool all sources; bootstrap episode means within tier × goal × ratio bin."""
    required = {
        "source", "resource_tier", "goal_id", "episode_id",
        "remaining_resource_ratio", "mean_q_go", "mean_q_stop", "decisions",
    }
    missing = sorted(required - set(episode_points.columns))
    if missing:
        raise ValueError(f"Q2 episode-point columns missing: {missing}")

    points = episode_points.copy()
    points["q_go_weighted"] = points["mean_q_go"] * points["decisions"]
    points["q_stop_weighted"] = points["mean_q_stop"] * points["decisions"]
    grouping = [
        "resource_tier", "goal_id", "remaining_resource_ratio", "episode_id"
    ]
    per_episode = points.groupby(grouping, as_index=False, sort=True).agg(
        q_go_weighted=("q_go_weighted", "sum"),
        q_stop_weighted=("q_stop_weighted", "sum"),
        decisions=("decisions", "sum"),
        source=("source", "first"),
    )
    per_episode["mean_q_go"] = per_episode["q_go_weighted"] / per_episode["decisions"]
    per_episode["mean_q_stop"] = per_episode["q_stop_weighted"] / per_episode["decisions"]

    rng = np.random.default_rng(seed)
    output = []
    curve_groups = ["resource_tier", "goal_id", "remaining_resource_ratio"]
    for key, part in per_episode.groupby(curve_groups, dropna=False, sort=True):
        tier, goal, ratio = key
        q_go = part["mean_q_go"].to_numpy(dtype=float)
        q_stop = part["mean_q_stop"].to_numpy(dtype=float)
        (
            go_low, go_high, stop_low, stop_high, margin_low, margin_high
        ) = _paired_bootstrap_ci(q_go, q_stop, n_boot, rng)
        source_episode_counts = part.groupby("source")["episode_id"].nunique()
        episodes = int(part["episode_id"].nunique())
        mean_go = float(np.mean(q_go))
        mean_stop = float(np.mean(q_stop))
        ratio_value = float(ratio)
        ratio_root = np.sqrt(max(ratio_value, 0.0))
        feynman_at_ratio = ratio_root / (ratio_root + 1.0)
        output.append({
            "resource_tier": int(tier),
            "goal_id": int(goal),
            "remaining_resource_ratio": float(ratio),
            "episodes": episodes,
            "decisions": int(part["decisions"].sum()),
            "general_episodes": int(source_episode_counts.get("general", 0)),
            "fixed_1_episodes": int(source_episode_counts.get("fixed_1", 0)),
            "fixed_2_episodes": int(source_episode_counts.get("fixed_2", 0)),
            "mean_q_go": mean_go,
            "q_go_ci95_low": go_low,
            "q_go_ci95_high": go_high,
            "mean_q_stop": mean_stop,
            "q_stop_ci95_low": stop_low,
            "q_stop_ci95_high": stop_high,
            "mean_q_margin": mean_go - mean_stop,
            "q_margin_ci95_low": margin_low,
            "q_margin_ci95_high": margin_high,
            "mean_q_go_normalized": mean_go / Q2_REWARD_MAX,
            "q_go_normalized_ci95_low": go_low / Q2_REWARD_MAX,
            "q_go_normalized_ci95_high": go_high / Q2_REWARD_MAX,
            "mean_q_stop_normalized": mean_stop / Q2_REWARD_MAX,
            "q_stop_normalized_ci95_low": stop_low / Q2_REWARD_MAX,
            "q_stop_normalized_ci95_high": stop_high / Q2_REWARD_MAX,
            "mean_q_margin_normalized": (mean_go - mean_stop) / Q2_REWARD_MAX,
            "q_margin_normalized_ci95_low": margin_low / Q2_REWARD_MAX,
            "q_margin_normalized_ci95_high": margin_high / Q2_REWARD_MAX,
            "mean_feynman_threshold": feynman_at_ratio,
            "meets_min_episodes": episodes >= min_episodes,
        })
    return pd.DataFrame(output)


def summarize_quality_grid(
    episode_points_quality: pd.DataFrame,
    min_episodes: int,
    n_boot: int,
    seed: int,
) -> pd.DataFrame:
    """Like summarize_curve(), but keeps the current-quality dimension.

    One row per (resource_tier, goal_id, remaining_resource_ratio,
    quality_bin): the GO/STOP margin among episodes that were, at that
    decision, both at that remaining-resource ratio and at that current
    goal_quality_progress level. This is the grid derive_stop_threshold()
    searches to find the practical "체감 지점".
    """
    required = {
        "source", "resource_tier", "goal_id", "episode_id",
        "remaining_resource_ratio", "quality_bin", "current_quality",
        "mean_q_go", "mean_q_stop", "decisions",
    }
    missing = sorted(required - set(episode_points_quality.columns))
    if missing:
        raise ValueError(f"Q2 quality-grid episode-point columns missing: {missing}")

    points = episode_points_quality.copy()
    points["q_go_weighted"] = points["mean_q_go"] * points["decisions"]
    points["q_stop_weighted"] = points["mean_q_stop"] * points["decisions"]
    grouping = [
        "resource_tier", "goal_id", "remaining_resource_ratio",
        "quality_bin", "episode_id",
    ]
    per_episode = points.groupby(grouping, as_index=False, sort=True).agg(
        q_go_weighted=("q_go_weighted", "sum"),
        q_stop_weighted=("q_stop_weighted", "sum"),
        decisions=("decisions", "sum"),
        current_quality=("current_quality", "first"),
    )
    per_episode["mean_q_go"] = per_episode["q_go_weighted"] / per_episode["decisions"]
    per_episode["mean_q_stop"] = per_episode["q_stop_weighted"] / per_episode["decisions"]

    rng = np.random.default_rng(seed)
    output = []
    curve_groups = [
        "resource_tier", "goal_id", "remaining_resource_ratio", "quality_bin"
    ]
    for key, part in per_episode.groupby(curve_groups, dropna=False, sort=True):
        tier, goal, ratio, quality_bin = key
        q_go = part["mean_q_go"].to_numpy(dtype=float)
        q_stop = part["mean_q_stop"].to_numpy(dtype=float)
        (
            go_low, go_high, stop_low, stop_high, margin_low, margin_high
        ) = _paired_bootstrap_ci(q_go, q_stop, n_boot, rng)
        episodes = int(part["episode_id"].nunique())
        mean_go = float(np.mean(q_go))
        mean_stop = float(np.mean(q_stop))
        output.append({
            "resource_tier": int(tier),
            "goal_id": int(goal),
            "remaining_resource_ratio": float(ratio),
            "quality_bin": int(quality_bin),
            "current_quality": float(part["current_quality"].iloc[0]),
            "episodes": episodes,
            "decisions": int(part["decisions"].sum()),
            "mean_q_go": mean_go,
            "q_go_ci95_low": go_low,
            "q_go_ci95_high": go_high,
            "mean_q_stop": mean_stop,
            "q_stop_ci95_low": stop_low,
            "q_stop_ci95_high": stop_high,
            "mean_q_margin": mean_go - mean_stop,
            "q_margin_ci95_low": margin_low,
            "q_margin_ci95_high": margin_high,
            "meets_min_episodes": episodes >= min_episodes,
        })
    return pd.DataFrame(output)


def derive_stop_threshold(
    quality_grid: pd.DataFrame,
    decay_fraction: float = STOP_THRESHOLD_DECAY_FRACTION,
) -> pd.DataFrame:
    """Derive a practical stop/go quality threshold per (tier, goal, ratio).

    reroll_light never accepts a worse reroll, so GO weakly dominates STOP
    almost everywhere and a true sign-reversal boundary rarely exists. The
    practical threshold used here instead: among quality bins with enough
    samples (meets_min_episodes), find the best (maximum) GO-STOP margin at
    that remaining-resource ratio, then report the *lowest* current-quality
    level at which the margin has already decayed to <= decay_fraction of
    that best value -- i.e. "further rerolling is still technically not
    worse, but the expected gain from here is small enough that stopping is
    the practical choice."

    If no quality bin decays that far within the observed range, the
    threshold is reported as 1.0 with threshold_found=False: within the
    sampled data, continuing remained worthwhile all the way to a "perfect"
    state, so no practical stop point before quality=1.0 was observed.
    """
    required = {
        "resource_tier", "goal_id", "remaining_resource_ratio", "quality_bin",
        "current_quality", "mean_q_margin", "episodes", "meets_min_episodes",
    }
    missing = sorted(required - set(quality_grid.columns))
    if missing:
        raise ValueError(f"Q2 quality-grid columns missing: {missing}")
    if not (0.0 < decay_fraction < 1.0):
        raise ValueError("decay_fraction must be in (0, 1)")

    rows = []
    groups = ["resource_tier", "goal_id", "remaining_resource_ratio"]
    for key, part in quality_grid.groupby(groups, dropna=False, sort=True):
        tier, goal, ratio = key
        reliable = part.loc[part["meets_min_episodes"].astype(bool)]
        # Fall back to every sampled bin only when none meets the minimum
        # episode count; the result is then explicitly unreliable but still
        # reported rather than silently dropped.
        basis = reliable if not reliable.empty else part
        basis = basis.sort_values("quality_bin")

        max_row = basis.loc[basis["mean_q_margin"].idxmax()]
        max_margin = float(max_row["mean_q_margin"])
        max_margin_quality_bin = int(max_row["quality_bin"])

        decay_target = max_margin * decay_fraction
        decayed = basis.loc[basis["mean_q_margin"] <= decay_target]
        threshold_found = not decayed.empty
        if threshold_found:
            threshold_row = decayed.iloc[0]
            quality_threshold = float(threshold_row["current_quality"]) - QUALITY_BIN_WIDTH / 2.0
            threshold_quality_bin = int(threshold_row["quality_bin"])
            margin_at_threshold = float(threshold_row["mean_q_margin"])
            episodes_at_threshold = int(threshold_row["episodes"])
        else:
            quality_threshold = 1.0
            threshold_quality_bin = QUALITY_BIN_COUNT - 1
            margin_at_threshold = float("nan")
            episodes_at_threshold = 0

        rows.append({
            "resource_tier": int(tier),
            "goal_id": int(goal),
            "remaining_resource_ratio": float(ratio),
            "decay_fraction": float(decay_fraction),
            "max_margin": max_margin,
            "max_margin_quality_bin": max_margin_quality_bin,
            "quality_threshold": max(0.0, min(1.0, quality_threshold)),
            "threshold_quality_bin": threshold_quality_bin,
            "margin_at_threshold": margin_at_threshold,
            "episodes_at_threshold": episodes_at_threshold,
            "threshold_found": threshold_found,
            "based_on_reliable_bins_only": bool(not reliable.empty),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="general/fixed_1/fixed_2 통합 Q2 GO/STOP 임계 곡선"
    )
    parser.add_argument("--csv-dir", default="merged")
    parser.add_argument("--fixed-dir", default="fixed")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--min-episodes-per-point", type=int, default=20)
    parser.add_argument("--output-prefix", default="q2")
    parser.add_argument(
        "--stop-threshold-decay", type=float, default=STOP_THRESHOLD_DECAY_FRACTION,
        help="practical stop threshold: quality level where GO-STOP margin "
             "decays to this fraction of its best value for that remaining "
             "resource ratio (default 0.10)",
    )
    parser.add_argument(
        "--skip-stop-threshold", action="store_true",
        help="only write the pooled q2_go_stop_curve.csv (legacy behavior)",
    )
    args = parser.parse_args()

    if args.bootstrap < 0:
        parser.error("--bootstrap은 0 이상이어야 합니다.")
    if args.min_episodes_per_point < 2:
        parser.error("--min-episodes-per-point는 2 이상이어야 합니다.")
    if not args.skip_stop_threshold and not (0.0 < args.stop_threshold_decay < 1.0):
        parser.error("--stop-threshold-decay는 0과 1 사이여야 합니다.")

    sources = [
        (args.csv_dir, "biscuit_tier_*_goal_*_merged.csv", "general"),
        (args.fixed_dir, "fixed_1_tier_*_goal_*.csv", "fixed_1"),
        (args.fixed_dir, "fixed_2_tier_*_goal_*.csv", "fixed_2"),
    ]
    episode_points, episode_points_quality = load_decision_points(sources)
    summary = summarize_curve(
        episode_points, args.min_episodes_per_point, args.bootstrap, SEED
    )

    output_path = f"{args.output_prefix}_go_stop_curve.csv"
    write_analysis_csv(
        summary, output_path, "q2",
        sort_by=["goal_id", "resource_tier", "remaining_resource_ratio"],
    )
    print("\n통합 GO/STOP 임계 곡선:")
    print(summary.to_string(index=False))
    print(f"\n저장 파일: {output_path}")
    print(
        "\n해석: mean_q_go > mean_q_stop이면 GO 쪽 Q가 높고, "
        "mean_q_go < mean_q_stop이면 STOP 쪽 Q가 높습니다. "
        "두 곡선의 교차가 추정 판단 경계입니다."
    )
    print(
        "주의: meets_min_episodes=False인 점은 독립 biscuit episode가 부족한 "
        "탐색적 결과입니다."
    )

    if args.skip_stop_threshold:
        return

    quality_grid = summarize_quality_grid(
        episode_points_quality, args.min_episodes_per_point, args.bootstrap, SEED
    )
    grid_path = f"{args.output_prefix}_quality_ratio_grid.csv"
    quality_grid.sort_values(
        ["goal_id", "resource_tier", "remaining_resource_ratio", "quality_bin"]
    ).to_csv(grid_path, index=False, float_format="%.10g", lineterminator="\n")
    print(f"\n저장 파일(진단용, 상태×자원 그리드): {grid_path}")

    stop_threshold = derive_stop_threshold(quality_grid, args.stop_threshold_decay)
    threshold_path = f"{args.output_prefix}_stop_threshold.csv"
    stop_threshold.sort_values(
        ["goal_id", "resource_tier", "remaining_resource_ratio"]
    ).to_csv(threshold_path, index=False, float_format="%.10g", lineterminator="\n")
    print(f"저장 파일(실용적 stop/go 기준선): {threshold_path}")
    print(
        "\n해석: quality_threshold는 그 remaining_resource_ratio에서 GO-STOP "
        f"마진이 최댓값의 {args.stop_threshold_decay * 100:.0f}% 밑으로 떨어지는 "
        "현재 품질(goal_quality_progress) 수준입니다. 이 지점을 넘어서면 "
        "이론상으로는 여전히 GO가 근소하게 낫지만, 더 돌려서 얻는 기댓값이 "
        "작아 실용적으로는 멈추는 것이 합리적인 지점입니다. "
        "threshold_found=False는 관측 범위 안에서는 품질 1.0까지도 계속 "
        "돌리는 쪽이 나았다는 뜻이고, based_on_reliable_bins_only=False는 "
        "표본이 부족해 모든 품질 구간(신뢰 기준 미달 포함)을 사용했다는 "
        "뜻입니다."
    )


if __name__ == "__main__":
    main()
