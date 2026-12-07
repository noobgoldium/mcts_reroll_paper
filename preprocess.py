#!/usr/bin/env python3
"""
CSV → Parquet 전처리.

merged/ 폴더의 CSV를 읽어 학습에 필요한 컬럼만 추려
parquet/ 폴더에 그룹별로 저장한다.

출력 파일:
  parquet/baseline.parquet   — biscuit_tier_*_goal_*_merged.csv
  parquet/fixed_1.parquet    — fixed_1_tier_*_goal_*.csv
  parquet/fixed_2.parquet    — fixed_2_tier_*_goal_*.csv

Usage:
  python preprocess.py --csv-dir merged --out-dir parquet
"""
import argparse
import glob
import os
import sys
from pathlib import Path

import pandas as pd

REQUIRED = [
    "state_progress_mean", "state_matched_mean", "state_bg_mean",
    "state_bl_mean", "state_score_mean",
    "resource_tier", "goal_id", "best_action", "biscuit_id",
    "state_samples", "terminal_reason",
]

GROUPS = {
    "baseline": "biscuit_tier_*_goal_*_merged.csv",
    "fixed_1":  "fixed_1_tier_*_goal_*.csv",
    "fixed_2":  "fixed_2_tier_*_goal_*.csv",
}


def valid_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    for col in REQUIRED:
        chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
    chunk = chunk.dropna(subset=REQUIRED)
    mask = (
        (chunk["state_samples"] > 0)
        & (chunk["terminal_reason"] == 0)
        & chunk["best_action"].between(0, 5)
        & chunk["resource_tier"].between(0, 4)
        & chunk["goal_id"].between(0, 9)
    )
    chunk = chunk.loc[mask].copy()
    if chunk.empty:
        return chunk
    import numpy as np
    cont = ["state_progress_mean", "state_matched_mean", "state_bg_mean",
            "state_bl_mean", "state_score_mean"]
    finite = np.isfinite(chunk[cont].to_numpy(dtype="float64")).all(axis=1)
    return chunk.loc[finite, REQUIRED].copy()


def convert_group(csv_dir: str, pattern: str, out_path: Path,
                  chunksize: int) -> int:
    files = sorted(glob.glob(os.path.join(csv_dir, pattern)))
    if not files:
        print(f"  파일 없음: {pattern} — 건너뜀")
        return 0

    frames = []
    total_raw = total_valid = 0
    for i, path in enumerate(files, 1):
        for chunk in pd.read_csv(path, usecols=REQUIRED, chunksize=chunksize):
            total_raw += len(chunk)
            clean = valid_chunk(chunk)
            if not clean.empty:
                frames.append(clean)
            total_valid += len(clean)
        print(f"  [{i}/{len(files)}] {os.path.basename(path)} "
              f"raw={total_raw:,} valid={total_valid:,}", flush=True)

    if not frames:
        print(f"  유효 행 없음: {pattern}")
        return 0

    df = pd.concat(frames, ignore_index=True)
    # 타입 최적화
    df["resource_tier"] = df["resource_tier"].astype("uint8")
    df["goal_id"]       = df["goal_id"].astype("uint8")
    df["best_action"]   = df["best_action"].astype("uint8")
    df["biscuit_id"]    = df["biscuit_id"].astype("int64")
    for col in ["state_progress_mean", "state_matched_mean", "state_bg_mean",
                "state_bl_mean", "state_score_mean"]:
        df[col] = df[col].astype("float32")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False, engine="pyarrow", compression="snappy")
    size_mb = out_path.stat().st_size / 1024 / 1024
    print(f"  → {out_path} ({len(df):,}행, {size_mb:.1f} MB)")
    return len(df)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-dir", default="merged")
    parser.add_argument("--out-dir", default="parquet")
    parser.add_argument("--chunksize", type=int, default=100_000)
    args = parser.parse_args()

    total = 0
    for name, pattern in GROUPS.items():
        print(f"\n[{name}] {pattern}")
        out_path = Path(args.out_dir) / f"{name}.parquet"
        n = convert_group(args.csv_dir, pattern, out_path, args.chunksize)
        total += n

    print(f"\n완료: 전체 유효 행 {total:,}")


if __name__ == "__main__":
    main()
