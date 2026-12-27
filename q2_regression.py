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
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_io import write_analysis_csv
from mcts_csv_schema import validate_header as validate_mcts_header

SEED = 42
CSV_CHUNK_SIZE = 250_000
RESOURCE_RATIO_BIN_WIDTH = 0.05
RESOURCE_RATIO_BIN_COUNT = 20
BOOTSTRAP_MAX_ELEMENTS = 500_000
Q2_REWARD_MAX = 8.1  # upper bound of compute_reward(): 2^3 + 0.1
IDENTITY = ["resource_tier", "goal_id", "biscuit_id", "rng_seed"]
PARTIAL_COLUMNS = [
    "source", "resource_tier", "goal_id", "episode_id", "ratio_bin",
    "q_go_sum", "q_stop_sum", "decisions",
]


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
    frame: pd.DataFrame, source: str, source_file: str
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
        "q_go_sum": q_go,
        "q_stop_sum": q_stop,
        "decisions": 1,
    })
    grouped = rows.groupby(
        ["source", "resource_tier", "goal_id", "episode_id", "ratio_bin"],
        as_index=False, sort=False,
    ).agg(
        q_go_sum=("q_go_sum", "sum"),
        q_stop_sum=("q_stop_sum", "sum"),
        decisions=("decisions", "sum"),
    )
    return grouped.reindex(columns=PARTIAL_COLUMNS), stats


def load_decision_points(sources: list[tuple[str, str, str]]) -> pd.DataFrame:
    """Load all three source cohorts and return one row per episode × ratio bin."""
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

            usecols = set(required)
            if "fixed_slot_policy_version" in header:
                usecols.add("fixed_slot_policy_version")
            if legacy_fixed and source == "fixed_1":
                usecols.add("fixed_slot_mask")
                for slot in range(4):
                    usecols.update({f"slot{slot}_opt_idx", f"slot{slot}_value"})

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
                    chunk, source, os.path.basename(path)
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

    print(f"소스별 입력 CSV 수: {files_by_source}")
    for source, stats in stats_by_source.items():
        print(f"{source} GO/STOP 상태: {stats}")
    print(f"episode × 자원비율 구간 표본: {len(per_episode):,}")
    print(f"독립 biscuit episode: {per_episode['episode_id'].nunique():,}")
    return per_episode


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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="general/fixed_1/fixed_2 통합 Q2 GO/STOP 임계 곡선"
    )
    parser.add_argument("--csv-dir", default="merged")
    parser.add_argument("--fixed-dir", default="fixed")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--min-episodes-per-point", type=int, default=20)
    parser.add_argument("--output-prefix", default="q2")
    args = parser.parse_args()

    if args.bootstrap < 0:
        parser.error("--bootstrap은 0 이상이어야 합니다.")
    if args.min_episodes_per_point < 2:
        parser.error("--min-episodes-per-point는 2 이상이어야 합니다.")

    sources = [
        (args.csv_dir, "biscuit_tier_*_goal_*_merged.csv", "general"),
        (args.fixed_dir, "fixed_1_tier_*_goal_*.csv", "fixed_1"),
        (args.fixed_dir, "fixed_2_tier_*_goal_*.csv", "fixed_2"),
    ]
    episode_points = load_decision_points(sources)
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


if __name__ == "__main__":
    main()
