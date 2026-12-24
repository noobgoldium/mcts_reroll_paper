#!/usr/bin/env python3
"""
Q1 paired policy comparison using the EXPLICIT fixed-slot experiments.

fixed_1 = 모든 biscuit이 매칭 슬롯 1개에서 빛도우로 강제 전환 (Q1-A)
fixed_2 = 모든 biscuit이 매칭 슬롯 2개에서 빛도우로 강제 전환 (Q1-B)

q1_matched_at_switch_analysis.py 는 baseline MCTS가 '자연스럽게' 선택한
전환 시점을 관찰하는 방식이라, 보상 함수가 편향되면 한쪽 전환 시점 데이터가
거의 없어진다(실제로 관측된 문제). 이 스크립트는 그 대신 fixed_1/fixed_2를
각각 독립적으로 강제 생성한 데이터를 쓰므로, MCTS의 전환 선호와 무관하게
두 정책을 항상 비교할 수 있다.

주의: fixed_1과 fixed_2는 서로 다른 실행에서 생성된 독립 표본이다
(동일 biscuit_id paired 비교가 아니라 group 간 비교). 보상 함수 자체가
편향돼 있으면 성공률/점수의 절대값도 영향을 받을 수 있으므로, 이 비교는
'두 강제 정책 중 상대적으로 어느 쪽이 나은가'를 보는 용도로만 쓴다.

Usage:
  python q1_fixed_policy_analysis.py --fixed1-dir merged_v2 --fixed2-dir merged_v2 \
      --output out/q1_switch_summary_fixed.csv
"""
import argparse
import glob
import os

import pandas as pd

from q1_matched_at_switch_analysis import aggregate_file, analyze, print_verdict


def load_policy(csv_dir: str, pattern: str, forced_mas: int) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(csv_dir, pattern)))
    if not files:
        raise FileNotFoundError(f"CSV 없음: {csv_dir}/{pattern}")
    frames = []
    for i, path in enumerate(files, 1):
        df = aggregate_file(path)
        bad = df["matched_at_switch"] != forced_mas
        if bad.any():
            print(
                f"  경고: {os.path.basename(path)} 에서 matched_at_switch != {forced_mas} "
                f"인 행 {int(bad.sum())}개 (강제 전환이 적용 안 된 biscuit일 수 있음, 그대로 포함)",
                flush=True,
            )
        frames.append(df)
        print(f"  [{i}/{len(files)}] {os.path.basename(path)}: biscuit {len(df):,}", flush=True)
    out = pd.concat(frames, ignore_index=True)
    print(f"{pattern}: {len(files)}개 파일, biscuit {len(out):,}건", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixed1-dir", default="merged_v2")
    ap.add_argument("--fixed2-dir", default="merged_v2")
    ap.add_argument("--output", default="q1_switch_summary_fixed.csv")
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    a = load_policy(args.fixed1_dir, "fixed_1_tier_*_goal_*.csv", forced_mas=1)
    b = load_policy(args.fixed2_dir, "fixed_2_tier_*_goal_*.csv", forced_mas=2)
    biscuits = pd.concat([a, b], ignore_index=True)

    summary = analyze(biscuits, args.bootstrap, args.seed)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    summary.to_csv(args.output, index=False)
    print(f"\n저장: {args.output}")
    print(summary.to_string(index=False))
    print_verdict(summary)
    print(
        "\n주의: fixed_1/fixed_2는 서로 다른 실행에서 생성된 독립 표본이다 "
        "(동일 biscuit_id paired 비교가 아님). 신뢰구간은 각 그룹의 독립 bootstrap이다. "
        "보상함수 편향이 있는 동안에는 절대 성공률보다 두 정책 간 상대적 차이 위주로 해석할 것."
    )


if __name__ == "__main__":
    main()
