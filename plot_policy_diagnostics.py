#!/usr/bin/env python3
"""슬롯 정책 모델 학습 진단 그래프 (q1_classifier.py --arch slot 의 출력용).

입력: training_output/ 의 history_<stage>.csv, metrics_<stage>.json
출력: policy_training.png (학습 곡선), policy_behavior.png (행동·슬롯·Q 진단, 대상 stage 하나)

Usage:
  python plot_policy_diagnostics.py --run-dir training_output --stage mixed --out-dir out
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STAGES = ["baseline", "fixed_1", "fixed_2", "mixed"]
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
SHORT = ["GEN", "L0", "L1", "L2", "L3", "STOP"]
# 한글 폰트 미설치 환경에서 글자가 깨지는 것을 막기 위해 그래프 텍스트는 전부 영어만 쓴다.
plt.rcParams.update({
    "font.family": ["DejaVu Sans", "sans-serif"],
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED,
})
ACTION_NAMES = ["GENERAL_REROLL", "LIGHT_REROLL_SLOT_0", "LIGHT_REROLL_SLOT_1",
                "LIGHT_REROLL_SLOT_2", "LIGHT_REROLL_SLOT_3", "STOP"]


def plot_training(run_dir: Path, out: Path) -> bool:
    frames = []
    for st in STAGES:
        f = run_dir / f"history_{st}.csv"
        if f.exists():
            h = pd.read_csv(f); h["stage"] = st; frames.append(h)
    if not frames:
        return False
    h = pd.concat(frames, ignore_index=True)
    h["step"] = np.arange(len(h))                       # 단계가 이어지도록 누적 epoch
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for st, g in h.groupby("stage", sort=False):
        for a, (col, ttl) in zip(ax, (("train_loss", "Loss (train=solid, val CE=dashed)"),
                                      ("val_macro_f1", "Val macro-F1"),
                                      ("val_q_mae_norm", "Val Q MAE (normalized)"))):
            if col in g and g[col].notna().any():
                a.plot(g["step"], g[col], color=BLUE, lw=1.6)
                if col == "train_loss" and "val_loss" in g:
                    a.plot(g["step"], g["val_loss"], color=ORANGE, lw=1.4, ls="--")
            a.set_title(ttl)
        for a in ax:
            a.axvline(g["step"].iloc[0] - 0.5, color=MUTED, lw=0.6)
            a.text(g["step"].iloc[0] - 0.4, 1.01, st, fontsize=7, color=MUTED, va="bottom",
                   transform=a.get_xaxis_transform())
    for a in ax:
        a.set_xlabel("Cumulative epoch (vertical line = stage change)")
    for a in ax:
        a.set_title(a.get_title(), pad=16)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.text(0.5, 0.005, "Note: each stage has a different train/val data mix, so absolute values "
             "(loss especially) are not comparable across stages. Interpret trends within a stage only.",
             ha="center", fontsize=7.5, color=MUTED)
    fig.savefig(out, dpi=170, bbox_inches="tight"); plt.close(fig)
    return True


def plot_behavior(m: dict, out: Path) -> None:
    d = m["diagnostics"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
    x = np.arange(6)

    ax = axes[0, 0]                                                       # 행동 선호
    ad = m["action_diagnostics"]
    t = np.array([ad["true_counts"][n] for n in ACTION_NAMES], float)
    p = np.array([ad["predicted_counts"][n] for n in ACTION_NAMES], float)
    ax.bar(x - 0.2, t / t.sum() * 100, 0.4, color=BLUE, label="MCTS (true)")
    ax.bar(x + 0.2, p / p.sum() * 100, 0.4, color=ORANGE, label="Model pred")
    ax.set_xticks(x, SHORT); ax.set_ylabel("Share (%)"); ax.legend(frameon=False)
    ax.set_title("Action share (test set)")

    ax = axes[0, 1]                                                       # 혼동행렬
    cm = np.array(d["confusion_matrix"], float)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.grid(False); ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.55 else INK)
    ax.set_xticks(x, SHORT); ax.set_yticks(x, SHORT)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True (row-normalized)"); ax.set_title("Confusion matrix (recall)")

    ax = axes[0, 2]                                                       # 매칭 슬롯 수별 선택
    bm = d["by_matched_slots"]
    keys = sorted(set(bm["true"]) | set(bm["pred"]), key=int)
    base = np.arange(len(keys))
    gen_t = [bm["true"].get(k, {}).get("GENERAL_REROLL", np.nan) * 100 for k in keys]
    gen_p = [bm["pred"].get(k, {}).get("GENERAL_REROLL", np.nan) * 100 for k in keys]
    ax.bar(base - 0.2, gen_t, 0.4, color=BLUE, label="MCTS (true)")
    ax.bar(base + 0.2, gen_p, 0.4, color=ORANGE, label="Model pred")
    ax.set_xticks(base, [f"{k} matched" for k in keys]); ax.set_ylabel("GENERAL chosen (%)")
    ax.set_title("GENERAL selection rate by matched-slot count"); ax.legend(frameon=False)

    ax = axes[1, 0]                                                       # 옵션별 슬롯 선택률
    s = d["light_slot_selection"]["by_option"]
    ok = [i for i, c in enumerate(s["candidates"]) if c > 0]
    xo = np.arange(len(ok))
    ax.bar(xo - 0.2, [(s["true_rate"][i] or 0) * 100 for i in ok], 0.4, color=BLUE, label="MCTS (true)")
    ax.bar(xo + 0.2, [(s["pred_rate"][i] or 0) * 100 for i in ok], 0.4, color=ORANGE, label="Model pred")
    ax.set_xticks(xo, [str(i) for i in ok]); ax.set_xlabel("Slot option type idx")
    ax.set_ylabel("Selection rate (%) = chosen / offered"); ax.legend(frameon=False)
    ax.set_title("Light-reroll target slot selection by option type")

    ax = axes[1, 1]                                                       # 평균 Q 비교
    q = d["q_value"]["per_action"]
    mt = [q[n]["mean_true_q"] if q[n]["n"] else np.nan for n in ACTION_NAMES]
    mp = [q[n]["mean_pred_q"] if q[n]["n"] else np.nan for n in ACTION_NAMES]
    ax.bar(x - 0.2, mt, 0.4, color=BLUE, label="MCTS Q"); ax.bar(x + 0.2, mp, 0.4, color=ORANGE, label="Predicted Q")
    ax.set_xticks(x, SHORT); ax.set_ylabel("Mean Q (visited & legal only)"); ax.legend(frameon=False)
    ax.set_title("Mean Q by action: MCTS vs predicted")

    ax = axes[1, 2]                                                       # 방문 횟수별 Q 오차
    bk = d["q_value"]["mae_by_visit_bucket"]
    names = [k for k, v in bk.items() if v["n"]]
    ax.bar(range(len(names)), [bk[k]["mae"] for k in names], color=BLUE)
    for i, k in enumerate(names):
        ax.text(i, bk[k]["mae"], f"n={bk[k]['n']:,}", ha="center", va="bottom", fontsize=6, color=MUTED)
    ax.set_xticks(range(len(names)), names); ax.set_xlabel("Visit-count bucket")
    ax.set_ylabel("Q MAE (raw scale)"); ax.set_title("Q prediction error by visit count (fewer visits = noisier true Q)")

    fig.suptitle(f"Policy model diagnostics — stage={m['stage']}  acc={m['test_accuracy']:.3f}  "
                 f"macro-F1={m['test_macro_f1']:.3f}", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out, dpi=170, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=Path("training_output"))
    ap.add_argument("--stage", choices=STAGES, default="mixed")
    ap.add_argument("--out-dir", type=Path, default=Path("."))
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if plot_training(a.run_dir, a.out_dir / "policy_training.png"):
        print(f"저장: {a.out_dir / 'policy_training.png'}")
    mp = a.run_dir / f"metrics_{a.stage}.json"
    if not mp.exists():
        raise SystemExit(f"{mp} 없음")
    m = json.loads(mp.read_text(encoding="utf-8"))
    if "diagnostics" not in m:
        raise SystemExit("diagnostics 없음: --arch slot 으로 학습한 metrics 만 지원합니다.")
    plot_behavior(m, a.out_dir / "policy_behavior.png")
    print(f"저장: {a.out_dir / 'policy_behavior.png'}")


if __name__ == "__main__":
    main()
