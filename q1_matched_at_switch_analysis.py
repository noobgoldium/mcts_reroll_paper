#!/usr/bin/env python3
"""
Q1 관측 분석: matched_at_switch 기준으로 전환 시점별 효율 비교.

기존 merged CSV의 MCTS 경로 관측값에서:
- matched_at_switch == 1: 슬롯 1개 완성 후 빛도우 전환 (Q1-A 해당)
- matched_at_switch == 2: 슬롯 2개 완성 후 빛도우 전환 (Q1-B 해당)
- matched_at_switch >= 3: 3개 이상 완성 후 전환
- matched_at_switch == -1: 빛도우 미사용 종료

biscuit_id 단위로 중복 제거 후 집계.
주의: 인과 실험이 아니라 MCTS 관측 경로의 비교임.

Usage:
  python q1_matched_at_switch_analysis.py --csv-dir merged --output q1_switch_summary.csv
"""
import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from mcts_csv_schema import validate_header as validate_mcts_header

from analysis_io import write_analysis_csv

REQUIRED = [
    "biscuit_id", "resource_tier", "goal_id", "decision_step",
    "matched_at_switch", "goal_achieved",
    "bg_spent", "bl_spent", "biscuit_score",
]


def aggregate_file(path: str, schema_kind: str = "general") -> pd.DataFrame:
    """한 CSV(tier x goal)를 biscuit 단위 결과 1행으로 축약한다.

    각 행의 bg_spent/bl_spent/biscuit_score/goal_achieved는 그 결정 시점의 '현재 값'이다.
    decision_step==0 행은 항상 소비 0, 초기 점수이므로 biscuit의 최종 결과는
    최대 decision_step 행(경로의 마지막 상태)에서 읽어야 한다.
    행 순서에 의존하지 않도록 decision_step 으로 선택한다.
    """
    header = pd.read_csv(path, nrows=0).columns.tolist()
    validate_mcts_header(header, schema_kind, path)
    missing = set(REQUIRED) - set(header)
    if missing:
        raise ValueError(f"{path}: 필수 컬럼 누락 {sorted(missing)}")
    df = pd.read_csv(path, usecols=REQUIRED)
    for col in REQUIRED:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["biscuit_id", "decision_step", "matched_at_switch"])

    key = ["resource_tier", "goal_id", "biscuit_id"]
    # 동일 키가 여러 청크에서 반복되어도 (같은 biscuit 경로) 마지막 단계 행을 선택한다.
    last = df.sort_values("decision_step", kind="stable").groupby(key, sort=False).tail(1)
    achieved = df.groupby(key, sort=False)["goal_achieved"].max().rename("goal_achieved_any")
    out = last.set_index(key).join(achieved).reset_index()
    out["goal_achieved"] = out["goal_achieved_any"]
    out = out[key + ["matched_at_switch", "goal_achieved", "bg_spent", "bl_spent", "biscuit_score"]]
    out["matched_at_switch"] = out["matched_at_switch"].astype(int)
    return out.dropna(subset=["goal_achieved"])


def load_biscuit_records(csv_dir: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(csv_dir, "biscuit_tier_*_goal_*_merged.csv")))
    if not files:
        raise FileNotFoundError(f"CSV 없음: {csv_dir}/biscuit_tier_*_goal_*_merged.csv")

    # 파일 단위로 biscuit 축약 후 합쳐 메모리를 제한한다 (전체 행 concat 금지).
    frames = []
    for i, path in enumerate(files, 1):
        frames.append(aggregate_file(path))
        print(f"  [{i}/{len(files)}] {os.path.basename(path)}: biscuit {len(frames[-1]):,}", flush=True)

    biscuits = pd.concat(frames, ignore_index=True)
    print(f"CSV {len(files)}개 로드: 고유 biscuit 수 {len(biscuits):,}", flush=True)
    return biscuits


BOOT_MAX_N = 20_000   # 이보다 크면 CLT(정규근사) 95% CI 사용 (표본 수가 커서 부트스트랩과 동등)
BOOT_BATCH = 200      # 한 번에 만드는 재표본 수 (메모리 제한)


def bootstrap_ci(values: np.ndarray, n_boot: int, rng: np.random.Generator):
    values = values[np.isfinite(values)]
    if values.size < 2 or n_boot <= 0:
        return np.nan, np.nan
    if values.size > BOOT_MAX_N:
        mean = values.mean()
        half = 1.96 * values.std(ddof=1) / np.sqrt(values.size)
        return float(mean - half), float(mean + half)
    means = []
    remaining = n_boot
    while remaining > 0:
        b = min(BOOT_BATCH, remaining)
        idx = rng.integers(0, values.size, size=(b, values.size))
        means.append(values[idx].mean(axis=1))
        remaining -= b
    lo, hi = np.quantile(np.concatenate(means), [0.025, 0.975])
    return float(lo), float(hi)


def label(mas: int) -> str:
    if mas == -1:
        return "no_switch"
    if mas == 1:
        return "switch_at_1 (Q1-A)"
    if mas == 2:
        return "switch_at_2 (Q1-B)"
    return f"switch_at_{mas}"


def analyze(biscuits: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []

    for (tier, goal), group in biscuits.groupby(["resource_tier", "goal_id"]):
        counts = group["matched_at_switch"].value_counts().to_dict()
        total = len(group)

        for mas in sorted(group["matched_at_switch"].unique()):
            part = group[group["matched_at_switch"] == mas]
            achieved = part["goal_achieved"].to_numpy(dtype=float)
            bg = part["bg_spent"].to_numpy(dtype=float)
            bl = part["bl_spent"].to_numpy(dtype=float)
            score = part["biscuit_score"].to_numpy(dtype=float)

            success_rate = float(achieved.mean())
            sr_lo, sr_hi = bootstrap_ci(achieved, n_boot, rng)
            bg_lo, bg_hi = bootstrap_ci(bg, n_boot, rng)
            bl_lo, bl_hi = bootstrap_ci(bl, n_boot, rng)

            rows.append({
                "resource_tier": int(tier),
                "goal_id": int(goal),
                "matched_at_switch": int(mas),
                "comparison_group": f"switch_{int(mas)}",
                "group_label": label(int(mas)),
                "biscuit_count": len(part),
                "biscuit_pct": round(len(part) / total * 100, 1),
                "success_rate": success_rate,
                "success_ci95_low": sr_lo,
                "success_ci95_high": sr_hi,
                "bg_spent_mean": float(np.nanmean(bg)),
                "bg_spent_ci95_low": bg_lo,
                "bg_spent_ci95_high": bg_hi,
                "bl_spent_mean": float(np.nanmean(bl)),
                "bl_spent_ci95_low": bl_lo,
                "bl_spent_ci95_high": bl_hi,
                "score_mean": float(np.nanmean(score)),
            })

    return pd.DataFrame(rows)


def print_verdict(summary: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("결론: tier/goal별 전환 시점 효율 비교")
    print("=" * 60)

    for (tier, goal), group in summary.groupby(["resource_tier", "goal_id"]):
        a = group[group["matched_at_switch"] == 1]
        b = group[group["matched_at_switch"] == 2]
        if a.empty or b.empty:
            print(f"tier={tier} goal={goal}: Q1-A 또는 Q1-B 관측 없음")
            continue

        sr_a = a["success_rate"].values[0]
        sr_b = b["success_rate"].values[0]
        diff = sr_b - sr_a
        winner = "Q1-B (2개)" if diff > 0.01 else ("Q1-A (1개)" if diff < -0.01 else "동등")
        print(
            f"tier={tier} goal={goal}: "
            f"Q1-A={sr_a:.3f} Q1-B={sr_b:.3f} diff={diff:+.3f} → {winner}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-dir", default="merged")
    parser.add_argument("--output", default="q1_switch_summary.csv")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    biscuits = load_biscuit_records(args.csv_dir)
    summary = analyze(biscuits, args.bootstrap, args.seed)

    write_analysis_csv(
        summary, args.output, "q1",
        sort_by=["goal_id", "resource_tier", "comparison_group"],
    )
    print(f"\n저장: {args.output}")
    print(summary.to_string(index=False))
    print_verdict(summary)
    print("\n주의: MCTS 관측 경로 기반 비교이며 무작위 배정 인과 실험이 아님.")


if __name__ == "__main__":
    main()
