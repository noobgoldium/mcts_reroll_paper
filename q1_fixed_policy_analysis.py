#!/usr/bin/env python3
"""Q1 summary for the two fixed-slot experiment cohorts.

The file family (fixed_1 or fixed_2) is the experimental-group identity.
matched_at_switch is retained only as a diagnostic because a fixed-slot cohort
is not the same thing as an observed switch-threshold cohort.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from analysis_io import write_analysis_csv
from q1_matched_at_switch_analysis import aggregate_file, bootstrap_ci, proportion_ci


def load_policy(csv_dir: str, pattern: str, fixed_slots: int) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(csv_dir, pattern)))
    if not files:
        raise FileNotFoundError(f"CSV 없음: {csv_dir}/{pattern}")
    frames = []
    for i, path in enumerate(files, 1):
        header = pd.read_csv(path, nrows=0).columns.tolist()
        legacy_fixed = "fixed_slot_policy_version" not in header
        if legacy_fixed and fixed_slots == 1:
            print(
                f"  구버전 fixed_1 CSV 제외: {os.path.basename(path)}; "
                "수정된 엔진으로 재생성 필요",
                flush=True,
            )
            continue
        df = aggregate_file(
            path, schema_kind="fixed",
            allow_legacy_fixed=(legacy_fixed and fixed_slots == 2),
        )
        mismatch = df["matched_at_switch"] != fixed_slots
        if mismatch.any():
            observed = df.loc[mismatch, "matched_at_switch"].value_counts().sort_index().to_dict()
            print(
                f"  진단: {os.path.basename(path)}의 실제 switch 시점이 fixed_{fixed_slots}와 "
                f"다른 biscuit {int(mismatch.sum()):,}건; 관측값 분포={observed}. "
                "코호트는 파일 출처(fixed_1/fixed_2)로 분류합니다.",
                flush=True,
            )
        df["comparison_group"] = f"fixed_{fixed_slots}"
        frames.append(df)
        print(f"  [{i}/{len(files)}] {os.path.basename(path)}: biscuit {len(df):,}", flush=True)

    if not frames:
        raise FileNotFoundError(
            f"유효한 fixed_slot_policy_version=1 CSV가 없습니다: {csv_dir}/{pattern}. "
            "구버전 fixed 데이터는 수정된 엔진으로 재생성해야 합니다."
        )
    out = pd.concat(frames, ignore_index=True)
    key = ["resource_tier", "goal_id", "biscuit_id"]
    duplicated = out.duplicated(key, keep=False)
    if duplicated.any():
        sample = out.loc[duplicated, key].head(5).to_dict("records")
        raise ValueError(f"{pattern}: 중복 biscuit identity 발견: {sample}")
    print(
        f"{pattern}: {len(files)}개 파일, biscuit {len(out):,}건, "
        f"실험군=fixed_{fixed_slots}",
        flush=True,
    )
    return out


def analyze_fixed(biscuits: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    invalid_fixed = ~biscuits["fixed_slot_integrity"].astype(bool)
    incomplete = ~biscuits["trajectory_complete"].astype(bool)
    print(
        f"fixed-slot Q1: valid_fixed={int((~invalid_fixed).sum()):,}/observed={len(biscuits):,}, "
        f"censored={int(incomplete.sum()):,}, "
        f"fixed_slot_violations={int(invalid_fixed.sum()):,}",
        flush=True,
    )
    biscuits = biscuits.loc[~invalid_fixed & ~incomplete].copy()
    if biscuits.empty:
        raise RuntimeError("fixed-slot Q1 has no completed MCTS trajectories")
    rng = np.random.default_rng(seed)
    rows = []
    for (tier, goal, comparison_group), group in biscuits.groupby(
        ["resource_tier", "goal_id", "comparison_group"], sort=True
    ):
        achieved = group["goal_achieved"].to_numpy(dtype=float)
        bg = group["bg_spent"].to_numpy(dtype=float)
        bl = group["bl_spent"].to_numpy(dtype=float)
        score = group["biscuit_score"].to_numpy(dtype=float)
        switch = group["matched_at_switch"].to_numpy(dtype=float)
        goal_progress = group["goal_progress"].to_numpy(dtype=float)
        best_goal_progress = group["best_goal_progress"].to_numpy(dtype=float)
        goal_quality = group["goal_quality"].to_numpy(dtype=float)
        best_goal_quality = group["best_goal_quality"].to_numpy(dtype=float)
        mcts_reward = group["mcts_reward"].to_numpy(dtype=float)

        success_rate = float(np.nanmean(achieved))
        success_lo, success_hi = proportion_ci(achieved)
        progress_lo, progress_hi = bootstrap_ci(goal_progress, n_boot, rng)
        best_progress_lo, best_progress_hi = bootstrap_ci(best_goal_progress, n_boot, rng)
        quality_lo, quality_hi = bootstrap_ci(goal_quality, n_boot, rng)
        best_quality_lo, best_quality_hi = bootstrap_ci(best_goal_quality, n_boot, rng)
        reward_lo, reward_hi = bootstrap_ci(mcts_reward, n_boot, rng)
        bg_lo, bg_hi = bootstrap_ci(bg, n_boot, rng)
        bl_lo, bl_hi = bootstrap_ci(bl, n_boot, rng)
        total = len(biscuits[
            (biscuits["resource_tier"] == tier) & (biscuits["goal_id"] == goal)
        ])

        rows.append({
            "resource_tier": int(tier),
            "goal_id": int(goal),
            "comparison_group": comparison_group,
            "group_label": f"{comparison_group} fixed-slot cohort",
            "biscuit_count": len(group),
            "biscuit_pct": round(len(group) / total * 100, 1) if total else np.nan,
            "success_count": int(np.nansum(achieved)),
            "partial_progress_count": int(np.count_nonzero(
                (goal_progress > 0.0) & (goal_progress < 1.0)
            )),
            "partial_quality_count": int(np.count_nonzero(
                (goal_quality > 0.0) & (goal_quality < 1.0)
            )),
            "success_rate": success_rate,
            "success_ci95_low": success_lo,
            "success_ci95_high": success_hi,
            "goal_progress_mean": float(np.nanmean(goal_progress)),
            "goal_progress_ci95_low": max(0.0, progress_lo) if np.isfinite(progress_lo) else np.nan,
            "goal_progress_ci95_high": min(1.0, progress_hi) if np.isfinite(progress_hi) else np.nan,
            "best_goal_progress_mean": float(np.nanmean(best_goal_progress)),
            "best_goal_progress_ci95_low": max(0.0, best_progress_lo) if np.isfinite(best_progress_lo) else np.nan,
            "best_goal_progress_ci95_high": min(1.0, best_progress_hi) if np.isfinite(best_progress_hi) else np.nan,
            "goal_quality_mean": float(np.nanmean(goal_quality)),
            "goal_quality_ci95_low": max(0.0, quality_lo) if np.isfinite(quality_lo) else np.nan,
            "goal_quality_ci95_high": min(1.0, quality_hi) if np.isfinite(quality_hi) else np.nan,
            "best_goal_quality_mean": float(np.nanmean(best_goal_quality)),
            "best_goal_quality_ci95_low": max(0.0, best_quality_lo) if np.isfinite(best_quality_lo) else np.nan,
            "best_goal_quality_ci95_high": min(1.0, best_quality_hi) if np.isfinite(best_quality_hi) else np.nan,
            "mcts_reward_mean": float(np.nanmean(mcts_reward)),
            "mcts_reward_ci95_low": reward_lo,
            "mcts_reward_ci95_high": reward_hi,
            "bg_spent_mean": float(np.nanmean(bg)),
            "bg_spent_ci95_low": bg_lo,
            "bg_spent_ci95_high": bg_hi,
            "bl_spent_mean": float(np.nanmean(bl)),
            "bl_spent_ci95_low": bl_lo,
            "bl_spent_ci95_high": bl_hi,
            "score_mean": float(np.nanmean(score)),
            "observed_matched_at_switch_mean": float(np.nanmean(switch)),
            "observed_switch_1_pct": float(np.mean(switch == 1) * 100),
            "observed_switch_2_pct": float(np.mean(switch == 2) * 100),
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixed1-dir", default="merged_v2")
    ap.add_argument("--fixed2-dir", default="merged_v2")
    ap.add_argument("--output", default="q1_switch_summary_fixed.csv")
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.bootstrap < 0:
        ap.error("--bootstrap은 0 이상이어야 합니다.")

    a = load_policy(args.fixed1_dir, "fixed_1_tier_*_goal_*.csv", fixed_slots=1)
    b = load_policy(args.fixed2_dir, "fixed_2_tier_*_goal_*.csv", fixed_slots=2)
    biscuits = pd.concat([a, b], ignore_index=True)
    summary = analyze_fixed(biscuits, args.bootstrap, args.seed)

    write_analysis_csv(
        summary, args.output, "q1",
        sort_by=["goal_id", "resource_tier", "comparison_group"],
    )
    print(f"\n저장: {args.output}")
    print(summary.to_string(index=False))
    print(
        "\n주의: fixed_1/fixed_2는 서로 다른 실행에서 생성된 독립 표본입니다. "
        "comparison_group은 fixed 파일 출처로 결정하며, matched_at_switch는 실제 전환 시점 "
        "진단값일 뿐 fixed 실험군을 재분류하는 데 사용하지 않습니다."
    )


if __name__ == "__main__":
    main()
