#!/usr/bin/env python3
"""
보고서용 그래프 생성.

Q1: q1_switch_summary.csv  → q1_plot.png
Q2: q2_curve_by_remaining.csv → q2_plot.png

Usage:
  python plot_results.py --q1 q1_switch_summary.csv --q2 q2_curve_by_remaining.csv
  python plot_results.py --q1 q1_switch_summary.csv          # Q1만
  python plot_results.py --q2 q2_curve_by_remaining.csv      # Q2만
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

# ── 팔레트 (tier 0~4, adjacent validated) ──────────────────────────────────
TIER_COLORS = {
    0: "#257de0",   # blue
    1: "#f47230",   # orange
    2: "#00b894",   # aqua
    3: "#f2a600",   # yellow
    4: "#ee7fac",   # magenta
}
TIER_LABELS = {t: f"Tier {t}" for t in range(5)}

SURFACE    = "#ffffff"
GRID_COLOR = "#e7e7e7"
TEXT_PRI   = "#191919"
TEXT_SEC   = "#666666"
FEYNMAN_COLOR = "#191919"   # 기준선은 검정 점선

SWITCH_COLORS = {
    1: "#257de0",   # Q1-A (1개)
    2: "#f47230",   # Q1-B (2개)
}
SWITCH_LABELS = {
    1: "Switch after 1 matched (Q1-A)",
    2: "Switch after 2 matched (Q1-B)",
}

# 한글 폰트 미설치 환경에서 글자가 깨지는 것을 막기 위해 그래프 텍스트는 전부 영어만 쓴다.
plt.rcParams.update({
    "font.family": ["DejaVu Sans", "sans-serif"],
    "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE,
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


# ── Q1 ─────────────────────────────────────────────────────────────────────

def plot_q1(df: pd.DataFrame, out_path: str) -> None:
    """
    10칸 (goal 0~9), 각 칸에 tier별 1개 vs 2개 완성 성공률 grouped bar + CI.
    x축: tier (0~4), 색: 전환 시점 (1개/2개)
    """
    goals = sorted(df["goal_id"].unique())
    tiers = sorted(df["resource_tier"].unique())
    n_goals = len(goals)
    ncols = 5
    nrows = (n_goals + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 5.5 * nrows),
                             sharey=False, squeeze=False)
    fig.suptitle("Q1 — Goal achievement rate by light-dough switch timing\n(resource tier × goal spec)",
                 fontsize=13, fontweight="bold", color=TEXT_PRI, y=1.01)

    bar_w = 0.35
    x = np.arange(len(tiers))

    for idx, goal in enumerate(goals):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        g = df[df["goal_id"] == goal]
        tops = []

        for si, mas in enumerate([1, 2]):
            part = g[g["matched_at_switch"] == mas].set_index("resource_tier")
            heights, lo_errs, hi_errs = [], [], []
            for t in tiers:
                if t in part.index:
                    sr   = part.loc[t, "success_rate"]
                    ci_lo = part.loc[t, "success_ci95_low"]
                    ci_hi = part.loc[t, "success_ci95_high"]
                    heights.append(sr)
                    lo_errs.append(sr - ci_lo if pd.notna(ci_lo) else 0)
                    hi_errs.append(ci_hi - sr if pd.notna(ci_hi) else 0)
                else:
                    heights.append(np.nan)
                    lo_errs.append(0)
                    hi_errs.append(0)

            offset = bar_w * (si - 0.5)
            bars = ax.bar(
                x + offset, heights, bar_w - 0.04,
                color=SWITCH_COLORS[mas], alpha=0.88,
                label=SWITCH_LABELS[mas], zorder=3,
            )
            ax.errorbar(
                x + offset, heights,
                yerr=[lo_errs, hi_errs],
                fmt="none", color="#191919", linewidth=1, capsize=3, zorder=4,
            )
            # 직접 레이블 (대비 WARN 해소)
            for bar, h, hi in zip(bars, heights, hi_errs):
                if np.isfinite(h):
                    ax.text(bar.get_x() + bar.get_width() / 2, h + hi + 0.008,
                            f"{h * 100:.0f}", ha="center", va="bottom",
                            fontsize=5.5, color=TEXT_PRI)
            tops.extend(h + hi for h, hi in zip(heights, hi_errs) if np.isfinite(h))

        ax.set_title(f"Goal {goal}", fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([f"T{t}" for t in tiers])
        ax.set_xlabel("Resource tier")
        ax.set_ylabel("Goal achievement rate")
        ax.set_ylim(0, min(1.0, max(tops) * 1.18) if tops else 1.0)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1, decimals=0))

    # 빈 칸 숨기기
    for idx in range(n_goals, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    # 공통 범례
    handles = [
        mpatches.Patch(color=SWITCH_COLORS[1], label=SWITCH_LABELS[1]),
        mpatches.Patch(color=SWITCH_COLORS[2], label=SWITCH_LABELS[2]),
    ]
    fig.tight_layout(rect=[0, 0.07, 1, 0.97])
    fig.legend(handles=handles, loc="lower center", ncol=2,
               frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.03))
    fig.text(0.5, 0.004,
             "Note: observational comparison from MCTS trajectories, not a randomized causal experiment. "
             "Numbers above bars = achievement rate (%), error bars = 95% CI.",
             ha="center", fontsize=7.5, color=TEXT_SEC)

    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Q1 그래프 저장: {out_path}")


# ── Q2 ─────────────────────────────────────────────────────────────────────

def plot_q2(df: pd.DataFrame, out_path: str) -> None:
    """
    10칸 (goal 0~9), 각 칸에 tier별 슬롯 점수 선 + Feynman 기준선.
    x축: 잔여 빛도우 수 n, y축: 평균 슬롯 점수 비율 (0~1).
    meets_min_episodes=False 점은 점선으로 표시.
    """
    goals = sorted(df["goal_id"].unique())
    tiers = sorted(df["resource_tier"].unique())
    n_goals = len(goals)
    ncols = 5
    nrows = (n_goals + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 5 * nrows),
                             sharey=False, squeeze=False)
    fig.suptitle("Q2 — Slot match score ratio by remaining light-dough count vs Feynman baseline\n(goal spec × resource tier)",
                 fontsize=13, fontweight="bold", color=TEXT_PRI, y=1.01)

    lows = pd.concat([df["mean_slot_score_ratio"], df["mean_feynman_reference"]]).dropna()
    y_lo = float(max(0.0, np.floor((lows.min() - 0.05) * 10) / 10)) if len(lows) else 0.0

    for idx, goal in enumerate(goals):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        g = df[df["goal_id"] == goal].copy()

        # Feynman 기준선 (goal/tier 무관, n 범위만 맞춤)
        all_n = g["n_light_remaining"].dropna()
        if not all_n.empty:
            n_range = np.linspace(all_n.min(), all_n.max(), 200)
            feynman = np.sqrt(np.maximum(n_range, 0)) / (np.sqrt(np.maximum(n_range, 0)) + 1)
            ax.plot(n_range, feynman, color=FEYNMAN_COLOR, linewidth=1.2,
                    linestyle="--", label="Feynman baseline", zorder=5)

        for tier in tiers:
            t = g[g["resource_tier"] == tier].sort_values("n_light_remaining")
            if t.empty:
                continue
            color = TIER_COLORS[tier]

            # meets_min_episodes 구분
            solid = t[t["meets_min_episodes"] == True]
            dashed = t[t["meets_min_episodes"] == False]

            if not solid.empty:
                ax.plot(solid["n_light_remaining"], solid["mean_slot_score_ratio"],
                        color=color, linewidth=1.8, label=TIER_LABELS[tier], zorder=4)
                # CI 밴드
                if "score_ci95_low" in solid.columns and "score_ci95_high" in solid.columns:
                    ax.fill_between(
                        solid["n_light_remaining"],
                        solid["score_ci95_low"], solid["score_ci95_high"],
                        color=color, alpha=0.15, zorder=3,
                    )
            if not dashed.empty:
                ax.plot(dashed["n_light_remaining"], dashed["mean_slot_score_ratio"],
                        color=color, linewidth=1.2, linestyle=":", zorder=3,
                        label=None)

        ax.set_title(f"Goal {goal}", fontweight="bold")
        ax.set_xlabel("Remaining light-dough count n")
        ax.set_ylabel("Slot score ratio")
        ax.set_ylim(y_lo, 1.02)
        ax.set_xlim(left=0)

    # 빈 칸 숨기기
    for idx in range(n_goals, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    # 공통 범례
    tier_handles = [
        plt.Line2D([0], [0], color=TIER_COLORS[t], linewidth=2, label=TIER_LABELS[t])
        for t in tiers
    ]
    feynman_handle = plt.Line2D([0], [0], color=FEYNMAN_COLOR, linewidth=1.5,
                                linestyle="--", label="Feynman baseline")
    dashed_handle = plt.Line2D([0], [0], color="#888888", linewidth=1.2,
                               linestyle=":", label="Insufficient-sample region")
    fig.tight_layout(rect=[0, 0.08, 1, 0.97])
    fig.legend(handles=tier_handles + [feynman_handle, dashed_handle],
               loc="lower center", ncol=7, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.03))
    fig.text(0.5, 0.004,
             "Dotted = meets_min_episodes=False (insufficient samples, exploratory only).\n"
             "CI band = 95% bootstrap. Feynman baseline: t_n = sqrt(n) / (sqrt(n) + 1).",
             ha="center", fontsize=7.5, color=TEXT_SEC)

    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Q2 그래프 저장: {out_path}")


# ── main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--q1", help="q1_switch_summary.csv 경로")
    parser.add_argument("--q2", help="q2_curve_by_remaining.csv 경로")
    parser.add_argument("--out-dir", default=".", help="출력 디렉터리")
    args = parser.parse_args()

    if not args.q1 and not args.q2:
        parser.error("--q1 또는 --q2 중 하나 이상 필요")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.q1:
        df = pd.read_csv(args.q1)
        required = {"goal_id", "resource_tier", "matched_at_switch",
                    "success_rate", "success_ci95_low", "success_ci95_high"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Q1 CSV 컬럼 누락: {sorted(missing)}")
        df = df[df["matched_at_switch"].isin([1, 2])]
        plot_q1(df, str(out / "q1_plot.png"))

    if args.q2:
        df = pd.read_csv(args.q2)
        required = {"goal_id", "resource_tier", "n_light_remaining",
                    "mean_slot_score_ratio", "mean_feynman_reference",
                    "meets_min_episodes"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Q2 CSV 컬럼 누락: {sorted(missing)}")
        plot_q2(df, str(out / "q2_plot.png"))


if __name__ == "__main__":
    main()
