#!/usr/bin/env python3
"""Post-hoc Q1 transition analysis across general, fixed_1 and fixed_2 trajectories.

Every biscuit with an observed light-dough transition (matched_at_switch >= 1)
is included, regardless of goal achievement or trajectory completion. Goal
quality is reconstructed from the persisted four slot option/value pairs.
The recalculated Q-like score is a post-hoc return proxy, not an MCTS tree Q:
    relative_goal_q = (2 * best_relative_goal_quality)^3
                      + (biscuit_score_at_best_quality / 200) * 0.1
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from goal_quality import goal_quality_from_frame
from mcts_csv_schema import validate_header

REQUIRED = [
    "biscuit_id", "resource_tier", "goal_id", "decision_step",
    "matched_at_switch", "goal_achieved", "terminal_reason",
    "bg_spent", "bl_spent", "biscuit_score", "progress",
]
SLOT_COLUMNS = [
    name for slot in range(4)
    for name in (f"slot{slot}_opt_idx", f"slot{slot}_value")
]


def _fixed_integrity(frame: pd.DataFrame) -> pd.Series:
    keys = ["resource_tier", "goal_id", "biscuit_id"]
    first_mask = frame.groupby(keys, sort=False)["fixed_slot_mask"].transform("first")
    ok = frame["fixed_slot_mask"].eq(first_mask)
    for slot in range(4):
        locked = (first_mask.astype("int64") & (1 << slot)).ne(0)
        first_opt = frame.groupby(keys, sort=False)[f"slot{slot}_opt_idx"].transform("first")
        first_val = frame.groupby(keys, sort=False)[f"slot{slot}_value"].transform("first")
        same = frame[f"slot{slot}_opt_idx"].eq(first_opt) & np.isclose(
            frame[f"slot{slot}_value"].to_numpy(float),
            first_val.to_numpy(float), rtol=0.0, atol=1e-5,
        )
        ok &= ~locked | same
    return ok


def load_file(path: str, source: str) -> pd.DataFrame:
    kind = "general" if source == "general" else "fixed"
    header = pd.read_csv(path, nrows=0).columns.tolist()
    validate_header(header, kind, path, allow_legacy_fixed=(kind == "fixed" and
                    "fixed_slot_policy_version" not in header))
    missing = set(REQUIRED + SLOT_COLUMNS) - set(header)
    if missing:
        raise ValueError(f"{path}: missing required columns {sorted(missing)}")
    extra_fixed = ["fixed_slot_mask"]
    if kind == "fixed":
        if "fixed_slot_mask" not in header:
            raise ValueError(f"{path}: fixed_slot_mask missing")
    columns = REQUIRED + SLOT_COLUMNS + (extra_fixed if kind == "fixed" else [])
    if "fixed_slot_policy_version" in header:
        columns.append("fixed_slot_policy_version")
    frame = pd.read_csv(path, usecols=columns)
    for col in columns:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if "fixed_slot_policy_version" in frame:
        versions = frame["fixed_slot_policy_version"].dropna().unique()
        if frame["fixed_slot_policy_version"].isna().any() or not np.isin(versions, [1]).all():
            raise ValueError(f"{path}: unsupported fixed_slot_policy_version")
    frame = frame.dropna(subset=[
        "biscuit_id", "resource_tier", "goal_id", "decision_step", "matched_at_switch"
    ]).copy()
    frame["goal_quality"] = goal_quality_from_frame(frame)
    frame["source"] = source
    frame["fixed_slot_integrity"] = _fixed_integrity(frame) if kind == "fixed" else True
    return frame


def load_records(general_dir: str, fixed1_dir: str, fixed2_dir: str) -> pd.DataFrame:
    specs = [
        (general_dir, "biscuit_tier_*_goal_*_merged.csv", "general"),
        (fixed1_dir, "fixed_1_tier_*_goal_*.csv", "fixed_1"),
        (fixed2_dir, "fixed_2_tier_*_goal_*.csv", "fixed_2"),
    ]
    frames = []
    for directory, pattern, source in specs:
        paths = sorted(glob.glob(os.path.join(directory, pattern)))
        print(f"{source}: {len(paths)} CSV file(s)", flush=True)
        for i, path in enumerate(paths, 1):
            part = load_file(path, source)
            frames.append(part)
            print(f"  [{i}/{len(paths)}] {Path(path).name}: {len(part):,} rows", flush=True)
    if not frames:
        raise FileNotFoundError("general/fixed_1/fixed_2 merged_v3 CSV를 찾지 못했습니다.")
    return pd.concat(frames, ignore_index=True)


def bootstrap_mean(values: np.ndarray, n_boot: int, rng: np.random.Generator):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan
    if len(x) == 1 or n_boot <= 0:
        return np.nan, np.nan
    # Bounded batches keep memory predictable for large tiers.
    means = []
    remaining = n_boot
    while remaining:
        batch = min(100, remaining)
        idx = rng.integers(0, len(x), size=(batch, len(x)))
        means.append(x[idx].mean(axis=1))
        remaining -= batch
    lo, hi = np.quantile(np.concatenate(means), [0.025, 0.975])
    return float(lo), float(hi)


def aggregate(frame: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    keys = ["source", "resource_tier", "goal_id", "biscuit_id"]
    frame = frame.sort_values(keys + ["decision_step"], kind="stable").copy()
    grouped = frame.groupby(keys, sort=False)
    frame["best_quality"] = grouped["goal_quality"].cummax()
    # Select the actual observed state with maximum relative goal quality.
    best_idx = frame.groupby(keys, sort=False)["goal_quality"].idxmax()
    best = frame.loc[best_idx].copy()
    last = frame.groupby(keys, sort=False).tail(1).copy()
    integrity_all = (
        frame.groupby(keys, sort=False)["fixed_slot_integrity"]
        .all().rename("fixed_slot_integrity_all").reset_index()
    )
    keep = [
        "matched_at_switch", "goal_achieved", "terminal_reason",
        "bg_spent", "bl_spent", "progress", "fixed_slot_integrity",
    ]
    episodes = last[keys + keep].merge(
        best[keys + ["goal_quality", "biscuit_score", "decision_step"]],
        on=keys, suffixes=("_last", "_best"), validate="one_to_one",
    ).merge(integrity_all, on=keys, validate="one_to_one")
    episodes = episodes.rename(columns={
        "goal_quality": "best_relative_goal_quality",
        "biscuit_score": "score_at_best_quality",
        "decision_step": "best_quality_step",
        "goal_achieved": "goal_achieved_last",
        "terminal_reason": "terminal_reason_last",
        "bg_spent": "bg_spent_last",
        "bl_spent": "bl_spent_last",
        "progress": "engine_progress_last",
        "fixed_slot_integrity": "fixed_slot_integrity_last",
    })
    episodes["relative_goal_q"] = (
        np.power(2.0 * episodes["best_relative_goal_quality"].clip(0, 1), 3.0)
        + (episodes["score_at_best_quality"] / 200.0) * 0.1
    )
    episodes["transition_observed"] = episodes["matched_at_switch"].ge(1)
    episodes = episodes.loc[episodes["transition_observed"]].copy()
    episodes["trajectory_complete"] = episodes["terminal_reason_last"].isin([1, 2])
    episodes["goal_achieved_last"] = pd.to_numeric(
        episodes["goal_achieved_last"], errors="coerce"
    )
    rng = np.random.default_rng(seed)
    rows = []
    for (source, tier, goal, matched), part in episodes.groupby(
        ["source", "resource_tier", "goal_id", "matched_at_switch"], sort=True
    ):
        q = part["relative_goal_q"].to_numpy(float)
        quality = part["best_relative_goal_quality"].to_numpy(float)
        qlo, qhi = bootstrap_mean(q, n_boot, rng)
        glo, ghi = bootstrap_mean(quality, n_boot, rng)
        rows.append({
            "source": source, "resource_tier": int(tier), "goal_id": int(goal),
            "matched_at_switch": int(matched), "comparison_group": str(source),
            "biscuit_count": int(len(part)),
            "goal_achieved_count_diagnostic": int(part["goal_achieved_last"].fillna(0).sum()),
            "completed_count_diagnostic": int(part["trajectory_complete"].sum()),
            "fixed_slot_integrity_violations_diagnostic": int(
                (~part["fixed_slot_integrity_all"].astype(bool)).sum()
            ),
            "best_relative_goal_quality_mean": float(np.nanmean(quality)),
            "best_relative_goal_quality_ci95_low": glo,
            "best_relative_goal_quality_ci95_high": ghi,
            "relative_goal_q_mean": float(np.nanmean(q)),
            "relative_goal_q_ci95_low": qlo,
            "relative_goal_q_ci95_high": qhi,
            "bg_spent_mean": float(part["bg_spent_last"].mean()),
            "bl_spent_mean": float(part["bl_spent_last"].mean()),
        })
        print(
            f"{source} tier={tier} goal={goal} switch={matched}: "
            f"n={len(part):,}, relative_quality={np.mean(quality):.4f}, "
            f"recalculated_Q={np.mean(q):.4f}",
            flush=True,
        )
    return pd.DataFrame(rows)


def plot_metric(summary: pd.DataFrame, mean_col: str, low_col: str, high_col: str,
                ylabel: str, title: str, out_path: str):
    sources = ["general", "fixed_1", "fixed_2"]
    goals = sorted(summary["goal_id"].unique())
    tiers = sorted(summary["resource_tier"].unique())
    fig, axes = plt.subplots(2, 5, figsize=(17, 7), squeeze=False, constrained_layout=True)
    markers = {"general": "o", "fixed_1": "s", "fixed_2": "^"}
    for i, goal in enumerate(range(10)):
        ax = axes.flat[i]
        subset_goal = summary[summary.goal_id == goal]
        for source in sources:
            for tier in tiers:
                p = subset_goal[(subset_goal.source == source) &
                                (subset_goal.resource_tier == tier)].sort_values("matched_at_switch")
                if p.empty:
                    continue
                x = p["matched_at_switch"].to_numpy(float)
                y = p[mean_col].to_numpy(float)
                lo = p[low_col].to_numpy(float)
                hi = p[high_col].to_numpy(float)
                yerr = np.vstack([np.maximum(0, y-lo), np.maximum(0, hi-y)])
                ax.errorbar(x, y, yerr=yerr, marker=markers[source],
                            linestyle="-", linewidth=0.9, markersize=3,
                            label=f"{source} T{tier}")
        ax.set_title(f"Goal {goal}")
        ax.set_xlabel("Matched slots at light-dough transition")
        ax.set_ylabel(ylabel)
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlim(0.8, 4.2)
        if mean_col == "best_relative_goal_quality_mean":
            ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25)
    handles, labels = [], []
    for ax in axes.flat:
        h, lab = ax.get_legend_handles_labels()
        for handle, label in zip(h, lab):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    if handles:
        fig.legend(handles, labels, loc="outside lower center", ncol=6, fontsize=7)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--general-dir", default="merged")
    parser.add_argument("--fixed1-dir", default="fixed_1")
    parser.add_argument("--fixed2-dir", default="fixed_2")
    parser.add_argument("--output", default="out/q1_transition_quality.csv")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plot-summary", default=None,
                        help="Plot an already combined summary CSV without loading raw data")
    args = parser.parse_args()
    if args.plot_summary:
        summary = pd.read_csv(args.plot_summary)
        out_dir = Path(args.plot_summary).parent
        plot_metric(summary, "best_relative_goal_quality_mean",
                    "best_relative_goal_quality_ci95_low",
                    "best_relative_goal_quality_ci95_high",
                    "Relative goal quality (0-1)",
                    "Q1 — Relative goal quality at best observed state",
                    str(out_dir / "q1_relative_goal_quality.png"))
        plot_metric(summary, "relative_goal_q_mean", "relative_goal_q_ci95_low",
                    "relative_goal_q_ci95_high", "Recalculated relative-goal Q proxy",
                    "Q1 — Recalculated Q from relative goal quality",
                    str(out_dir / "q1_recalculated_q.png"))
        return
    records = load_records(args.general_dir, args.fixed1_dir, args.fixed2_dir)
    summary = aggregate(records, args.bootstrap, args.seed)
    if summary.empty:
        raise SystemExit("실제 빛도우 전환(matched_at_switch >= 1) 표본이 없습니다.")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary.insert(0, "analysis_schema_version", 1)
    summary.to_csv(output, index=False, float_format="%.10g", lineterminator="\\n")
    plot_metric(summary, "best_relative_goal_quality_mean",
                "best_relative_goal_quality_ci95_low",
                "best_relative_goal_quality_ci95_high",
                "Relative goal quality (0-1)",
                "Q1 — Relative goal quality at best observed state",
                str(output.parent / "q1_relative_goal_quality.png"))
    plot_metric(summary, "relative_goal_q_mean", "relative_goal_q_ci95_low",
                "relative_goal_q_ci95_high", "Recalculated relative-goal Q proxy",
                "Q1 — Recalculated Q from relative goal quality",
                str(output.parent / "q1_recalculated_q.png"))
    print(f"Summary saved: {output}")
    print("Interpretation: conditional observational comparison, not a randomized causal effect.")
    

if __name__ == "__main__":
    main()
