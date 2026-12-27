#!/usr/bin/env python3
"""Paired Q1-A/Q1-B analysis for merged_v3/q1_compare CSV files."""
from __future__ import annotations

import argparse
import csv
import glob
import math
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_io import write_analysis_csv
from goal_quality import compute_goal_quality
from mcts_csv_schema import validate_csv_file


def _bootstrap_ci(values: np.ndarray, n_boot: int, rng: np.random.Generator):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 2 or n_boot <= 0:
        return np.nan, np.nan
    means = np.empty(n_boot, dtype=float)
    # Bound the temporary bootstrap index matrix to roughly 8 MiB.
    batch = max(1, min(200, 1_000_000 // max(values.size, 1)))
    cursor = 0
    while cursor < n_boot:
        size = min(batch, n_boot - cursor)
        index = rng.integers(0, values.size, size=(size, values.size))
        means[cursor:cursor + size] = values[index].mean(axis=1)
        cursor += size
    return tuple(float(v) for v in np.quantile(means, [0.025, 0.975]))


def _exact_mcnemar_p(a_only: int, b_only: int) -> float:
    """Two-sided exact binomial tail evaluated in log space (large n safe)."""
    discordant = a_only + b_only
    if discordant == 0:
        return 1.0
    k = min(a_only, b_only)
    log_terms = [
        math.lgamma(discordant + 1)
        - math.lgamma(i + 1)
        - math.lgamma(discordant - i + 1)
        - discordant * math.log(2.0)
        for i in range(k + 1)
    ]
    peak = max(log_terms)
    log_tail = peak + math.log(sum(math.exp(value - peak) for value in log_terms))
    return min(1.0, math.exp(math.log(2.0) + log_tail))


# Keep these definitions synchronized with OPT_LO / OPT_HI and GOALS in mcts_engine.cpp.
OPT_LO = (3.0, 5.0, 3.0, 3.0, 3.0, 2.0, 5.0, 4.0, 2.0, 2.0, 5.0, 8.0)
OPT_HI = (7.5, 7.5, 15.0, 10.0, 7.0, 6.0, 10.0, 10.0, 5.0, 5.0, 15.0, 15.0)
GOAL_SPECS = (
    ((5, 4, 5),),
    ((5, 4, 4),),
    ((10, 4, 5),),
    ((10, 4, 4),),
    ((3, 4, 5),),
    ((3, 4, 4),),
    ((11, 4, 5),),
    ((11, 4, 4),),
    ((4, 2, 5), (3, 2, 5)),
    ((4, 2, 4), (3, 2, 4)),
)


def _get_tier(opt_idx: int, value: float) -> int:
    lo, hi = OPT_LO[opt_idx], OPT_HI[opt_idx]
    if hi <= lo or value >= hi - 1e-5:
        return 5
    ratio = (value - lo) / (hi - lo)
    if ratio >= 0.99:
        return 5
    if ratio >= 0.90:
        return 4
    if ratio >= 0.75:
        return 3
    if ratio >= 0.50:
        return 2
    return 1


def _goal_progress_from_final_row(row: dict[str, str], goal_id: int) -> float:
    """Reconstruct terminal goal progress from q1_compare final slot fields."""
    if goal_id not in range(len(GOAL_SPECS)):
        raise ValueError(f"unsupported goal_id={goal_id}")
    slots = []
    for slot in range(4):
        opt_idx = int(row[f"final_opt{slot}"])
        value = float(row[f"final_val{slot}"])
        if opt_idx not in range(len(OPT_LO)):
            raise ValueError(f"invalid final_opt{slot}={opt_idx}")
        slots.append((opt_idx, value))

    matched = [False] * 4
    total_required = sum(required for _, required, _ in GOAL_SPECS[goal_id])
    for opt_idx, required, min_tier in GOAL_SPECS[goal_id]:
        remaining = required
        for position, (actual_opt, value) in enumerate(slots):
            if matched[position]:
                continue
            if actual_opt == opt_idx and _get_tier(actual_opt, value) >= min_tier:
                matched[position] = True
                remaining -= 1
                if remaining == 0:
                    break
    return sum(matched) / total_required if total_required else 1.0


def _goal_quality_from_final_row(row: dict[str, str], goal_id: int) -> float:
    """Reconstruct continuous final-state goal quality from q1_compare fields."""
    options = np.asarray([[
        int(row[f"final_opt{slot}"]) for slot in range(4)
    ]], dtype=np.int64)
    values = np.asarray([[
        float(row[f"final_val{slot}"]) for slot in range(4)
    ]], dtype=np.float64)
    return float(compute_goal_quality([goal_id], options, values)[0])


def _read_pairs(paths: list[str]) -> pd.DataFrame:
    """Stream each merged goal file and retain only compact paired outcomes."""
    if not paths:
        raise FileNotFoundError("No Q1 paired CSV files found")

    initial_fields = [
        "initial_seed", "initial_matched", "bg_initial", "bl_initial", "initial_score",
        *[
            name
            for slot in range(4)
            for name in (f"initial_opt{slot}", f"initial_val{slot}")
        ],
    ]
    final_fields = [
        name
        for slot in range(4)
        for name in (f"final_opt{slot}", f"final_val{slot}")
    ]
    keep_fields = [
        "goal_achieved", "bg_spent", "bl_spent", "final_score",
        "switch_matched", "switch_reason", "terminal_reason",
        *initial_fields, *final_fields,
    ]
    records = []

    for path in sorted(paths):
        validate_csv_file(path, "q1_compare", check_rows=True)
        by_id: dict[int, dict[str, dict[str, str]]] = {}
        file_tier = file_goal = None
        with Path(path).open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            for line_no, row in enumerate(reader, start=2):
                tier = int(row["resource_tier"])
                goal = int(row["goal_id"])
                biscuit_id = int(row["biscuit_id"])
                if file_tier is None:
                    file_tier, file_goal = tier, goal
                if tier != file_tier or goal != file_goal:
                    raise ValueError(
                        f"{path}:{line_no}: one merged Q1 file contains multiple tier/goal groups"
                    )
                policy = row["policy"]
                pair = by_id.setdefault(biscuit_id, {})
                if policy in pair:
                    raise ValueError(
                        f"{path}:{line_no}: duplicate {policy} for biscuit_id={biscuit_id}"
                    )
                pair[policy] = {field: row[field] for field in keep_fields}

        for biscuit_id, pair in sorted(by_id.items()):
            if set(pair) != {"Q1-A", "Q1-B"}:
                raise ValueError(
                    f"incomplete Q1 pair tier={file_tier}, goal={file_goal}, "
                    f"biscuit_id={biscuit_id}: {set(pair)}"
                )
            a, b = pair["Q1-A"], pair["Q1-B"]
            for field in initial_fields:
                if a[field] != b[field]:
                    raise ValueError(
                        f"paired initial state mismatch tier={file_tier}, goal={file_goal}, "
                        f"biscuit_id={biscuit_id}, field={field}"
                    )
            progress_a = _goal_progress_from_final_row(a, file_goal)
            progress_b = _goal_progress_from_final_row(b, file_goal)
            quality_a = _goal_quality_from_final_row(a, file_goal)
            quality_b = _goal_quality_from_final_row(b, file_goal)
            final_score_a = float(a["final_score"])
            final_score_b = float(b["final_score"])
            records.append({
                "resource_tier": int(file_tier),
                "goal_id": int(file_goal),
                "biscuit_id": biscuit_id,
                "success_a": float(a["goal_achieved"]),
                "success_b": float(b["goal_achieved"]),
                "goal_progress_a": progress_a,
                "goal_progress_b": progress_b,
                "goal_quality_a": quality_a,
                "goal_quality_b": quality_b,
                "mcts_reward_a": (progress_a * 2.0) ** 3 + (final_score_a / 200.0) * 0.1,
                "mcts_reward_b": (progress_b * 2.0) ** 3 + (final_score_b / 200.0) * 0.1,
                "bg_spent_a": float(a["bg_spent"]),
                "bg_spent_b": float(b["bg_spent"]),
                "bl_spent_a": float(a["bl_spent"]),
                "bl_spent_b": float(b["bl_spent"]),
                "final_score_a": float(a["final_score"]),
                "final_score_b": float(b["final_score"]),
                "switch_matched_a": int(a["switch_matched"]),
                "switch_matched_b": int(b["switch_matched"]),
                "switch_reason_a": int(a["switch_reason"]),
                "switch_reason_b": int(b["switch_reason"]),
                "terminal_reason_a": int(a["terminal_reason"]),
                "terminal_reason_b": int(b["terminal_reason"]),
            })
        print(
            f"  {Path(path).name}: paired biscuits={len(by_id):,}",
            flush=True,
        )

    result = pd.DataFrame.from_records(records)
    if result.empty:
        raise RuntimeError("No complete Q1 pairs found")
    return result


def analyze_pairs(pairs: pd.DataFrame, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    summary_rows = []
    paired_rows = []
    for (tier, goal), all_group in pairs.groupby(["resource_tier", "goal_id"], sort=True):
        # A paired result is eligible only when both policy trajectories actually
        # entered the light-dough session. switch_matched == -1 denotes no switch.
        switched = (
            (all_group["switch_matched_a"] >= 1)
            & (all_group["switch_matched_b"] >= 1)
        )
        group = all_group.loc[switched].copy()
        excluded_no_switch = int((~switched).sum())
        print(
            f"  paired Q1 tier={tier} goal={goal}: "
            f"input={len(all_group):,}, included={len(group):,}, "
            f"excluded_no_switch_pair={excluded_no_switch:,}",
            flush=True,
        )
        if group.empty:
            continue

        for group_name, suffix in (("q1_a", "a"), ("q1_b", "b")):
            success = group[f"success_{suffix}"].to_numpy(dtype=float)
            bg = group[f"bg_spent_{suffix}"].to_numpy(dtype=float)
            bl = group[f"bl_spent_{suffix}"].to_numpy(dtype=float)
            score = group[f"final_score_{suffix}"].to_numpy(dtype=float)
            goal_progress = group[f"goal_progress_{suffix}"].to_numpy(dtype=float)
            goal_quality = (
                group[f"goal_quality_{suffix}"].to_numpy(dtype=float)
                if f"goal_quality_{suffix}" in group else np.full(len(group), np.nan)
            )
            mcts_reward = group[f"mcts_reward_{suffix}"].to_numpy(dtype=float)
            sr_lo, sr_hi = _bootstrap_ci(success, n_boot, rng)
            progress_lo, progress_hi = _bootstrap_ci(goal_progress, n_boot, rng)
            quality_lo, quality_hi = _bootstrap_ci(goal_quality, n_boot, rng)
            reward_lo, reward_hi = _bootstrap_ci(mcts_reward, n_boot, rng)
            bg_lo, bg_hi = _bootstrap_ci(bg, n_boot, rng)
            bl_lo, bl_hi = _bootstrap_ci(bl, n_boot, rng)
            summary_rows.append({
                "resource_tier": int(tier),
                "goal_id": int(goal),
                "comparison_group": group_name,
                "group_label": "Q1-A: switch after 1 matched" if suffix == "a"
                               else "Q1-B: switch after 2 matched",
                "biscuit_count": int(len(group)),
                "biscuit_pct": 100.0,
                "pairs_before_switch_filter": int(len(all_group)),
                "excluded_no_switch_pairs": excluded_no_switch,
                "success_count": int(np.count_nonzero(success == 1)),
                "partial_progress_count": int(np.count_nonzero(
                    (goal_progress > 0.0) & (goal_progress < 1.0)
                )),
                "partial_quality_count": int(np.count_nonzero(
                    (goal_quality > 0.0) & (goal_quality < 1.0)
                )),
                "success_rate": float(success.mean()),
                "success_ci95_low": sr_lo,
                "success_ci95_high": sr_hi,
                "goal_progress_mean": float(goal_progress.mean()),
                "goal_progress_ci95_low": max(0.0, progress_lo) if np.isfinite(progress_lo) else np.nan,
                "goal_progress_ci95_high": min(1.0, progress_hi) if np.isfinite(progress_hi) else np.nan,
                "goal_quality_mean": float(np.nanmean(goal_quality)) if np.isfinite(goal_quality).any() else np.nan,
                "goal_quality_ci95_low": max(0.0, quality_lo) if np.isfinite(quality_lo) else np.nan,
                "goal_quality_ci95_high": min(1.0, quality_hi) if np.isfinite(quality_hi) else np.nan,
                "mcts_reward_mean": float(mcts_reward.mean()),
                "mcts_reward_ci95_low": reward_lo,
                "mcts_reward_ci95_high": reward_hi,
                "bg_spent_mean": float(bg.mean()),
                "bg_spent_ci95_low": bg_lo,
                "bg_spent_ci95_high": bg_hi,
                "bl_spent_mean": float(bl.mean()),
                "bl_spent_ci95_low": bl_lo,
                "bl_spent_ci95_high": bl_hi,
                "score_mean": float(score.mean()),
            })

        diff = group["success_b"].to_numpy(dtype=float) - group["success_a"].to_numpy(dtype=float)
        diff_lo, diff_hi = _bootstrap_ci(diff, n_boot, rng)
        progress_diff = (
            group["goal_progress_b"].to_numpy(dtype=float)
            - group["goal_progress_a"].to_numpy(dtype=float)
        )
        progress_diff_lo, progress_diff_hi = _bootstrap_ci(progress_diff, n_boot, rng)
        if {"goal_quality_a", "goal_quality_b"}.issubset(group.columns):
            quality_a = group["goal_quality_a"].to_numpy(dtype=float)
            quality_b = group["goal_quality_b"].to_numpy(dtype=float)
            quality_diff = quality_b - quality_a
        else:
            quality_a = np.full(len(group), np.nan)
            quality_b = np.full(len(group), np.nan)
            quality_diff = np.full(len(group), np.nan)
        quality_diff_lo, quality_diff_hi = _bootstrap_ci(quality_diff, n_boot, rng)
        reward_diff = (
            group["mcts_reward_b"].to_numpy(dtype=float)
            - group["mcts_reward_a"].to_numpy(dtype=float)
        )
        reward_diff_lo, reward_diff_hi = _bootstrap_ci(reward_diff, n_boot, rng)
        a_only = int(((group["success_a"] == 1) & (group["success_b"] == 0)).sum())
        b_only = int(((group["success_a"] == 0) & (group["success_b"] == 1)).sum())
        paired_rows.append({
            "schema_version": 1,
            "resource_tier": int(tier),
            "goal_id": int(goal),
            "n_pairs": int(len(group)),
            "pairs_before_switch_filter": int(len(all_group)),
            "excluded_no_switch_pairs": excluded_no_switch,
            "success_rate_a": float(group["success_a"].mean()),
            "success_rate_b": float(group["success_b"].mean()),
            "paired_success_difference_b_minus_a": float(diff.mean()),
            "difference_ci95_low": diff_lo,
            "difference_ci95_high": diff_hi,
            "mean_goal_progress_a": float(group["goal_progress_a"].mean()),
            "mean_goal_progress_b": float(group["goal_progress_b"].mean()),
            "paired_goal_progress_difference_b_minus_a": float(progress_diff.mean()),
            "goal_progress_difference_ci95_low": progress_diff_lo,
            "goal_progress_difference_ci95_high": progress_diff_hi,
            "mean_goal_quality_a": float(np.nanmean(quality_a)) if np.isfinite(quality_a).any() else np.nan,
            "mean_goal_quality_b": float(np.nanmean(quality_b)) if np.isfinite(quality_b).any() else np.nan,
            "paired_goal_quality_difference_b_minus_a": float(np.nanmean(quality_diff)) if np.isfinite(quality_diff).any() else np.nan,
            "goal_quality_difference_ci95_low": quality_diff_lo,
            "goal_quality_difference_ci95_high": quality_diff_hi,
            "mean_mcts_reward_a": float(group["mcts_reward_a"].mean()),
            "mean_mcts_reward_b": float(group["mcts_reward_b"].mean()),
            "mean_mcts_reward_difference_b_minus_a": float(reward_diff.mean()),
            "mcts_reward_difference_ci95_low": reward_diff_lo,
            "mcts_reward_difference_ci95_high": reward_diff_hi,
            "a_only_successes": a_only,
            "b_only_successes": b_only,
            "mcnemar_exact_p": _exact_mcnemar_p(a_only, b_only),
            "mean_bg_spent_difference_b_minus_a": float(
                (group["bg_spent_b"] - group["bg_spent_a"]).mean()
            ),
            "mean_bl_spent_difference_b_minus_a": float(
                (group["bl_spent_b"] - group["bl_spent_a"]).mean()
            ),
            "mean_final_score_difference_b_minus_a": float(
                (group["final_score_b"] - group["final_score_a"]).mean()
            ),
        })
    return pd.DataFrame(summary_rows), pd.DataFrame(paired_rows)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", nargs="*", help="paired Q1 merged CSV files")
    ap.add_argument("--csv-dir", default=None, help="directory containing q1_policy_tier_*_merged.csv")
    ap.add_argument("--output-prefix", default="out/q1_paired")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.bootstrap < 0:
        ap.error("--bootstrap must be >= 0")
    paths = list(args.csv)
    if args.csv_dir:
        paths.extend(glob.glob(str(Path(args.csv_dir) / "q1_policy_tier_*_merged.csv")))
    pairs = _read_pairs(paths)
    summary, paired = analyze_pairs(pairs, args.bootstrap, args.seed)
    if summary.empty:
        print("No paired biscuits where both Q1-A and Q1-B actually switched; paired summary skipped.")
        return
    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    summary_path = Path(f"{prefix}_summary.csv")
    paired_path = Path(f"{prefix}_paired_difference.csv")
    write_analysis_csv(
        summary, summary_path, "q1",
        sort_by=["goal_id", "resource_tier", "comparison_group"],
    )
    paired.to_csv(paired_path, index=False, float_format="%.10g", lineterminator="\n")
    print(f"Pairs: {len(pairs):,}")
    print(f"Summary: {summary_path}")
    print(f"Paired differences: {paired_path}")
    print(paired.to_string(index=False))


if __name__ == "__main__":
    main()
