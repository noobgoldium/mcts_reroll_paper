#!/usr/bin/env python3
"""Create Q1 and Q2 report figures from the versioned analysis CSV contracts."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker
import numpy as np
import pandas as pd

from analysis_io import read_q1_summary, read_q2_summary

TIER_COLORS = {
    0: "#257de0",
    1: "#f47230",
    2: "#00b894",
    3: "#f2a600",
    4: "#ee7fac",
}
TEXT_PRI = "#191919"
TEXT_SEC = "#666666"
GRID_COLOR = "#e7e7e7"
FEYNMAN_COLOR = "#191919"

SOURCE_MARKERS = {
    "general": "o",
    "fixed_1": "s",
    "fixed_2": "^",
    "combined_legacy": "D",
}

Q1_GROUPS = {
    "general_switch_1": ("General · switch after 1 match", "#257de0"),
    "general_switch_2": ("General · switch after 2 matches", "#f47230"),
    "fixed_1_switch_1": ("Fixed-1 · switch after 1 match", "#00b894"),
    "fixed_1_switch_2": ("Fixed-1 · switch after 2 matches", "#f2a600"),
    "switch_1": ("Switch after 1 match (observed)", "#257de0"),
    "switch_2": ("Switch after 2 matches (observed)", "#f47230"),
    "q1_a": ("Q1-A paired policy", "#257de0"),
    "q1_b": ("Q1-B paired policy", "#f47230"),
    "fixed_1": ("Fixed-1-slot cohort", "#257de0"),
    "fixed_2": ("Fixed-2-slot cohort", "#f47230"),
}

plt.rcParams.update({
    "font.family": ["DejaVu Sans", "sans-serif"],
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "axes.edgecolor": "#c2c2c2",
    "axes.grid": True,
    "grid.color": GRID_COLOR,
    "grid.linewidth": 0.6,
    "text.color": TEXT_PRI,
    "axes.labelcolor": TEXT_SEC,
    "xtick.color": TEXT_SEC,
    "ytick.color": TEXT_SEC,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 10,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
})


def _q1_groups(df: pd.DataFrame) -> list[str]:
    available = set(df["comparison_group"].astype(str))
    source_groups = [
        "general_switch_1", "general_switch_2",
        "fixed_1_switch_1", "fixed_1_switch_2",
    ]
    observed_source_groups = [key for key in source_groups if key in available]
    if observed_source_groups:
        return observed_source_groups

    for pair in (["switch_1", "switch_2"], ["fixed_1", "fixed_2"], ["q1_a", "q1_b"]):
        if set(pair).issubset(available):
            return pair
    known = [key for key in Q1_GROUPS if key in available]
    if known:
        return known
    raise ValueError(f"Q1 summary contains no recognized comparison groups: {sorted(available)}")


def plot_q1(df: pd.DataFrame, out_path: str) -> None:
    """Grouped success-rate bars; comparison_group, not row order, defines cohorts."""
    groups = _q1_groups(df)
    goals = sorted(df["goal_id"].unique())
    tiers = list(range(5))
    ncols = 5
    nrows = max(1, (len(goals) + ncols - 1) // ncols)

    fig, axes = plt.subplots(
        nrows, ncols, figsize=(14, 5.5 * nrows),
        sharey=False, squeeze=False, constrained_layout=True,
    )
    fig.suptitle(
        "Q1 — Goal achievement rate by comparison group\n(resource tier × goal spec)",
        fontsize=13, fontweight="bold", color=TEXT_PRI,
    )

    bar_w = min(0.35, 0.82 / len(groups))
    x = np.arange(len(tiers))
    lookup = df.set_index(["goal_id", "resource_tier", "comparison_group"])
    if not lookup.index.is_unique:
        raise ValueError("duplicate (goal_id, resource_tier, comparison_group) rows in Q1 summary")

    for idx, goal in enumerate(goals):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        tops = []
        for group_idx, group_name in enumerate(groups):
            heights, lo_errs, hi_errs, labels = [], [], [], []
            for tier in tiers:
                key = (goal, tier, group_name)
                if key not in lookup.index:
                    heights.append(np.nan)
                    lo_errs.append(0.0)
                    hi_errs.append(0.0)
                    labels.append("")
                    continue
                record = lookup.loc[key]
                rate = float(record["success_rate"])
                ci_low = record["success_ci95_low"]
                ci_high = record["success_ci95_high"]
                lo = max(0.0, rate - float(ci_low)) if pd.notna(ci_low) else 0.0
                hi = max(0.0, float(ci_high) - rate) if pd.notna(ci_high) else 0.0
                heights.append(rate)
                lo_errs.append(lo)
                hi_errs.append(hi)
                count = int(record["biscuit_count"])
                labels.append(f"{rate * 100:.0f}%\nn={count:,}")
                tops.append(min(1.0, rate + hi))

            offset = bar_w * (group_idx - (len(groups) - 1) / 2)
            label, color = Q1_GROUPS.get(group_name, (group_name, "#777777"))
            bars = ax.bar(
                x + offset, heights, bar_w * 0.84,
                color=color, alpha=0.88, label=label, zorder=3,
            )
            ax.errorbar(
                x + offset, heights, yerr=[lo_errs, hi_errs],
                fmt="none", color=TEXT_PRI, linewidth=0.8, capsize=2, zorder=4,
            )
            for bar, height, text_label in zip(bars, heights, labels):
                if np.isfinite(height):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        min(1.045, height + 0.018),
                        text_label, ha="center", va="bottom",
                        fontsize=5.2, color=TEXT_PRI,
                    )

        ax.set_title(f"Goal {goal}", fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([f"T{tier}" for tier in tiers])
        ax.set_xlabel("Resource tier")
        ax.set_ylabel("Goal achievement rate")
        ax.set_ylim(0, 1.08)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1, decimals=0))

    for idx in range(len(goals), nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    handles = []
    for group_name in groups:
        label, color = Q1_GROUPS.get(group_name, (group_name, "#777777"))
        handles.append(mpatches.Patch(color=color, label=label))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02))

    if any(group.startswith(("general_switch_", "fixed_1_switch_")) for group in groups):
        note = (
            "Only observed switch-at-1/switch-at-2 biscuits from general and fixed_1 are included; "
            "no-switch and fixed_2 samples are excluded."
        )
    elif all(group.startswith("switch_") for group in groups):
        note = "Observed MCTS trajectories; not a randomized causal comparison."
    elif all(group.startswith("fixed_") for group in groups):
        note = "Fixed-slot groups are independent cohorts; not a paired-biscuit comparison."
    else:
        note = "Q1-A/Q1-B share the same initial biscuit; paired policy comparison."
    fig.text(
        0.5, -0.045,
        note + " Labels show success rate and biscuit count; error bars are 95% CI.",
        ha="center", fontsize=7.5, color=TEXT_SEC,
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Q1 그래프 저장: {out_path}")


def plot_q1_progress(
    df: pd.DataFrame,
    out_path: str,
    *,
    mean_column: str = "goal_progress_mean",
    low_column: str = "goal_progress_ci95_low",
    high_column: str = "goal_progress_ci95_high",
    title: str = "Q1 — Mean terminal goal progress",
    y_label: str = "Mean terminal goal progress",
    caption: str = "Progress is the terminal matched-slot fraction, not the binary success flag.",
) -> None:
    """Plot a Q1 terminal-state quality metric with 95% confidence intervals."""
    required = {
        mean_column, low_column, high_column,
        "biscuit_count", "goal_id", "resource_tier", "comparison_group",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Q1 progress summary missing columns: {sorted(missing)}")

    groups = _q1_groups(df)
    goals = sorted(df["goal_id"].unique())
    tiers = list(range(5))
    ncols = 5
    nrows = max(1, (len(goals) + ncols - 1) // ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(14, 5.5 * nrows),
        sharey=False, squeeze=False, constrained_layout=True,
    )
    fig.suptitle(
        title,
        fontsize=13, fontweight="bold", color=TEXT_PRI,
    )

    bar_w = min(0.35, 0.82 / len(groups))
    x = np.arange(len(tiers))
    lookup = df.set_index(["goal_id", "resource_tier", "comparison_group"])
    if not lookup.index.is_unique:
        raise ValueError("duplicate (goal_id, resource_tier, comparison_group) rows in Q1 summary")
    for idx, goal in enumerate(goals):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        for group_idx, group_name in enumerate(groups):
            heights, lo_errs, hi_errs, labels = [], [], [], []
            for tier in tiers:
                key = (goal, tier, group_name)
                if key not in lookup.index:
                    heights.append(np.nan)
                    lo_errs.append(0.0)
                    hi_errs.append(0.0)
                    labels.append("")
                    continue
                record = lookup.loc[key]
                mean = float(record[mean_column])
                lo = record[low_column]
                hi = record[high_column]
                lo_errs.append(max(0.0, mean - float(lo)) if pd.notna(lo) else 0.0)
                hi_errs.append(max(0.0, float(hi) - mean) if pd.notna(hi) else 0.0)
                heights.append(mean)
                labels.append(f"{mean * 100:.1f}%\nn={int(record['biscuit_count']):,}")

            offset = bar_w * (group_idx - (len(groups) - 1) / 2)
            label, color = Q1_GROUPS.get(group_name, (group_name, "#777777"))
            bars = ax.bar(
                x + offset, heights, bar_w * 0.84,
                color=color, alpha=0.88, label=label, zorder=3,
            )
            ax.errorbar(
                x + offset, heights, yerr=[lo_errs, hi_errs],
                fmt="none", color=TEXT_PRI, linewidth=0.8, capsize=2, zorder=4,
            )
            for bar, height, text_label in zip(bars, heights, labels):
                if np.isfinite(height):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        min(1.045, height + 0.018),
                        text_label, ha="center", va="bottom",
                        fontsize=5.2, color=TEXT_PRI,
                    )
        ax.set_title(f"Goal {goal}", fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([f"T{tier}" for tier in tiers])
        ax.set_xlabel("Resource tier")
        ax.set_ylabel(y_label)
        ax.set_ylim(0, 1.08)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1, decimals=0))

    for idx in range(len(goals), nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)
    handles = [
        mpatches.Patch(
            color=Q1_GROUPS.get(group, (group, "#777777"))[1],
            label=Q1_GROUPS.get(group, (group, "#777777"))[0],
        )
        for group in groups
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=max(1, len(handles)),
        frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.02),
    )
    fig.text(
        0.5, -0.045,
        caption + " Error bars are 95% CI.",
        ha="center", fontsize=7.5, color=TEXT_SEC,
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Q1 metric 그래프 저장: {out_path}")


def plot_q1_quality(df: pd.DataFrame, out_path: str) -> None:
    """Plot continuous under-tier credit reconstructed from existing slot values."""
    plot_q1_progress(
        df,
        out_path,
        mean_column="goal_quality_mean",
        low_column="goal_quality_ci95_low",
        high_column="goal_quality_ci95_high",
        title="Q1 — Mean terminal continuous goal quality",
        y_label="Continuous goal quality",
        caption=(
            "Correct-option values receive fractional credit up to the required "
            "tier threshold; wrong options receive zero."
        ),
    )


def plot_q2(df: pd.DataFrame, out_path: str) -> None:
    """Plot pooled normalized GO/STOP Q curves and the ratio-based Feynman curve."""
    required = {
        "goal_id", "resource_tier", "remaining_resource_ratio",
        "mean_q_go_normalized", "q_go_normalized_ci95_low", "q_go_normalized_ci95_high",
        "mean_q_stop_normalized", "q_stop_normalized_ci95_low", "q_stop_normalized_ci95_high",
        "mean_feynman_threshold", "episodes", "meets_min_episodes",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Q2 GO/STOP/Feynman summary missing columns: {sorted(missing)}"
        )

    goals = sorted(df["goal_id"].unique())
    tiers = sorted(df["resource_tier"].unique())
    ncols = 5
    nrows = max(1, (len(goals) + ncols - 1) // ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(15, 5 * nrows),
        sharey=False, squeeze=False, constrained_layout=True,
    )
    fig.suptitle(
        "Q2 — Pooled GO / STOP Q scores and Feynman baseline\n"
        "(general + fixed_1 + fixed_2; all scores ratio-normalized)",
        fontsize=13, fontweight="bold", color=TEXT_PRI,
    )

    feynman_x = np.linspace(0.0, 1.0, 201)
    feynman_root = np.sqrt(feynman_x)
    feynman_y = feynman_root / (feynman_root + 1.0)

    for idx, goal in enumerate(goals):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        goal_frame = df[df["goal_id"] == goal]

        # The analytic baseline depends only on the normalized resource ratio,
        # so it is a single shared curve across tiers and goal specifications.
        ax.plot(
            feynman_x, feynman_y, color=FEYNMAN_COLOR, linestyle=":",
            linewidth=1.7, label="Feynman: sqrt(r)/(sqrt(r)+1)", zorder=2,
        )

        for tier in tiers:
            points = goal_frame[
                goal_frame["resource_tier"] == tier
            ].sort_values("remaining_resource_ratio")
            if points.empty:
                continue
            color = TIER_COLORS.get(int(tier), "#777777")
            x = points["remaining_resource_ratio"].to_numpy(dtype=float)
            enough = points["meets_min_episodes"].to_numpy(dtype=bool)

            for metric, label, linestyle, marker in (
                ("go", "GO: best continue Q / 8.1", "-", "o"),
                ("stop", "STOP: stop Q / 8.1", "--", "s"),
            ):
                mean = points[f"mean_q_{metric}_normalized"].to_numpy(dtype=float)
                low = points[f"q_{metric}_normalized_ci95_low"].to_numpy(dtype=float)
                high = points[f"q_{metric}_normalized_ci95_high"].to_numpy(dtype=float)
                finite_ci = np.isfinite(low) & np.isfinite(high)
                if finite_ci.any():
                    ax.fill_between(
                        x[finite_ci], low[finite_ci], high[finite_ci],
                        color=color, alpha=0.09, linewidth=0,
                    )
                ax.plot(
                    x, mean, color=color, linestyle=linestyle,
                    marker=marker, markersize=3.5, linewidth=1.15,
                    label=f"Tier {tier} {label}", zorder=3,
                )
                insufficient = ~enough
                if insufficient.any():
                    ax.scatter(
                        x[insufficient], mean[insufficient],
                        marker=marker, s=26, facecolors="none",
                        edgecolors=color, linewidths=1.0, zorder=5,
                    )

        ax.set_title(f"Goal {goal}", fontweight="bold")
        ax.set_xlabel("Remaining light-dough resource ratio")
        ax.set_ylabel("Normalized score (GO/STOP Q ÷ 8.1; Feynman 0–1)")
        ax.set_xlim(0.0, 1.0)
        ax.set_xticks(
            np.linspace(0.0, 1.0, 6),
            [f"{int(value * 100)}%" for value in np.linspace(0.0, 1.0, 6)],
        )
        ax.set_ylim(0.0, 1.02)
        ax.grid(alpha=0.18, linewidth=0.6)

    for idx in range(len(goals), nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    handles = [
        plt.Line2D(
            [0], [0], color=FEYNMAN_COLOR, linestyle=":",
            linewidth=1.7, label="Feynman baseline: sqrt(r)/(sqrt(r)+1)",
        ),
        plt.Line2D(
            [0], [0], color=TEXT_PRI, linestyle="-", marker="o",
            markersize=4, label="GO: best legal continue Q / 8.1",
        ),
        plt.Line2D(
            [0], [0], color=TEXT_PRI, linestyle="--", marker="s",
            markersize=4, label="STOP: stop-action Q / 8.1",
        ),
        *[
            mpatches.Patch(
                color=TIER_COLORS.get(int(tier), "#777777"),
                label=f"Resource tier {tier}",
            )
            for tier in tiers
        ],
        plt.Line2D(
            [0], [0], color=TEXT_PRI, marker="o", linestyle="none",
            markerfacecolor=TEXT_PRI, markersize=4,
            label="Meets minimum episode count",
        ),
        plt.Line2D(
            [0], [0], color=TEXT_PRI, marker="o", linestyle="none",
            markerfacecolor="none", markersize=4,
            label="Insufficient episode count",
        ),
    ]
    fig.legend(
        handles=handles, loc="lower center",
        ncol=min(6, len(handles)), frameon=False,
        fontsize=8, bbox_to_anchor=(0.5, -0.035),
    )
    fig.text(
        0.5, -0.085,
        "All three sources are pooled. r=current remaining light dough / session-entry "
        "remaining light dough. GO and STOP Q values are divided by the theoretical "
        "compute_reward upper bound 8.1. The Feynman line uses the same normalized "
        "ratio directly: sqrt(r)/(sqrt(r)+1); no raw resource count enters this curve. "
        "GO/STOP bands are paired episode-bootstrap 95% CIs.",
        ha="center", fontsize=7.2, color=TEXT_SEC,
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Q2 GO/STOP/Feynman 그래프 저장: {out_path}")


def plot_q2_goal_quality(df: pd.DataFrame, out_path: str) -> None:
    """Plot whole-biscuit continuous goal quality at observed Q2 match events."""
    required = {
        "mean_goal_quality_progress", "goal_quality_ci95_low",
        "goal_quality_ci95_high", "meets_min_episodes",
        "source", "resource_tier", "goal_id",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Q2 goal-quality summary missing columns: {sorted(missing)}")

    x_key = "n_light_remaining" if "n_light_remaining" in df.columns else "x_light_spent"
    if x_key not in df.columns:
        raise ValueError("Q2 summary needs n_light_remaining or x_light_spent")

    goals = sorted(df["goal_id"].unique())
    tiers = sorted(df["resource_tier"].unique())
    sources = sorted(df["source"].astype(str).unique())
    ncols = 5
    nrows = max(1, (len(goals) + ncols - 1) // ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(14, 5 * nrows),
        sharey=False, squeeze=False, constrained_layout=True,
    )
    x_label = (
        "Remaining light-dough count n" if x_key == "n_light_remaining"
        else "Light-dough rerolls spent x"
    )
    fig.suptitle(
        "Q2 — Whole-biscuit continuous goal quality\n"
        "(at observed light-dough slot-match events)",
        fontsize=13, fontweight="bold", color=TEXT_PRI,
    )

    for idx, goal in enumerate(goals):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        goal_part = df[df["goal_id"] == goal]
        for source in sources:
            marker = SOURCE_MARKERS.get(source, "X")
            for tier in tiers:
                part = goal_part[
                    (goal_part["source"].astype(str) == source)
                    & (goal_part["resource_tier"] == tier)
                ].sort_values(x_key)
                if part.empty:
                    continue
                color = TIER_COLORS.get(int(tier), "#777777")
                for sufficient in (True, False):
                    points = part[part["meets_min_episodes"] == sufficient]
                    if points.empty:
                        continue
                    mean = points["mean_goal_quality_progress"].to_numpy(dtype=float)
                    low = points["goal_quality_ci95_low"].to_numpy(dtype=float)
                    high = points["goal_quality_ci95_high"].to_numpy(dtype=float)
                    lower = np.where(np.isfinite(low), np.maximum(0.0, mean - low), 0.0)
                    upper = np.where(np.isfinite(high), np.maximum(0.0, high - mean), 0.0)
                    ax.errorbar(
                        points[x_key].to_numpy(dtype=float), mean,
                        yerr=np.vstack([lower, upper]),
                        fmt=marker, linestyle="none", color=color,
                        markerfacecolor=color if sufficient else "none",
                        markeredgecolor=color, markersize=4, capsize=2,
                        elinewidth=0.8,
                    )
        ax.set_title(f"Goal {goal}", fontweight="bold")
        ax.set_xlabel(x_label)
        ax.set_ylabel("Whole-biscuit goal quality")
        ax.set_ylim(0, 1.02)
        ax.set_xlim(left=0)

    for idx in range(len(goals), nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    tier_handles = [
        mpatches.Patch(color=TIER_COLORS.get(int(t), "#777777"), label=f"Tier {t}")
        for t in tiers
    ]
    source_handles = [
        plt.Line2D(
            [0], [0], marker=SOURCE_MARKERS.get(source, "X"), linestyle="none",
            color=TEXT_PRI, markerfacecolor="white", markeredgecolor=TEXT_PRI,
            markersize=5, label=f"Source: {source}",
        )
        for source in sources
    ]
    sample_handles = [
        plt.Line2D([0], [0], marker="o", linestyle="none", color=TEXT_PRI,
                   markerfacecolor=TEXT_PRI, markersize=4, label="Meets minimum episodes"),
        plt.Line2D([0], [0], marker="o", linestyle="none", color=TEXT_PRI,
                   markerfacecolor="none", markersize=4, label="Insufficient episodes"),
    ]
    fig.legend(
        handles=tier_handles + source_handles + sample_handles,
        loc="lower center", ncol=min(6, len(tier_handles + source_handles + sample_handles)),
        frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.035),
    )
    fig.text(
        0.5, -0.085,
        "Mean whole-biscuit target quality across independent episodes; "
        "error bars are episode-bootstrap 95% CI. Color=tier, shape=source.",
        ha="center", fontsize=7.2, color=TEXT_SEC,
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Q2 목표 품질 그래프 저장: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--q1", help="Q1 summary CSV path")
    parser.add_argument("--q2", help="Q2 remaining-count curve CSV path")
    parser.add_argument("--out-dir", default=".", help="output directory")
    args = parser.parse_args()
    if not args.q1 and not args.q2:
        parser.error("--q1 또는 --q2 중 하나 이상 필요")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.q1:
        q1_df = read_q1_summary(args.q1)
        plot_q1(q1_df, str(out / "q1_plot.png"))
        if "goal_progress_mean" in q1_df.columns:
            plot_q1_progress(q1_df, str(out / "q1_progress_plot.png"))
        if "goal_quality_mean" in q1_df.columns:
            plot_q1_quality(q1_df, str(out / "q1_goal_quality_plot.png"))
    if args.q2:
        q2_df = read_q2_summary(args.q2)
        plot_q2(q2_df, str(out / "q2_plot.png"))
        if "mean_goal_quality_progress" in q2_df.columns:
            plot_q2_goal_quality(q2_df, str(out / "q2_goal_quality_plot.png"))


if __name__ == "__main__":
    main()
