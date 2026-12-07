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
    import pyarrow as pa
    import pyarrow.parquet as pq

    files = sorted(glob.glob(os.path.join(csv_dir, pattern)))
    if not files:
        print(f"  파일 없음: {pattern} — 건너뜀")
        return 0

    # 스키마 고정 (청크마다 타입 일관성 보장)
    schema = pa.schema([
        ("state_progress_mean", pa.float32()),
        ("state_matched_mean",  pa.float32()),
        ("state_bg_mean",       pa.float32()),
        ("state_bl_mean",       pa.float32()),
        ("state_score_mean",    pa.float32()),
        ("resource_tier",       pa.uint8()),
        ("goal_id",             pa.uint8()),
        ("best_action",         pa.uint8()),
        ("biscuit_id",          pa.int64()),
        ("state_samples",       pa.float32()),
        ("terminal_reason",     pa.float32()),
    ])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_raw = total_valid = 0

    # ParquetWriter: 청크마다 append → concat 없음, RAM = 청크 1개분만 사용
    with pq.ParquetWriter(str(out_path), schema, compression="snappy") as writer:
        for i, path in enumerate(files, 1):
            for chunk in pd.read_csv(path, usecols=REQUIRED, chunksize=chunksize):
                total_raw += len(chunk)
                clean = valid_chunk(chunk)
                if clean.empty:
                    continue
                # 타입 변환
                clean["resource_tier"] = clean["resource_tier"].astype("uint8")
                clean["goal_id"]       = clean["goal_id"].astype("uint8")
                clean["best_action"]   = clean["best_action"].astype("uint8")
                clean["biscuit_id"]    = clean["biscuit_id"].astype("int64")
                for col in ["state_progress_mean", "state_matched_mean",
                            "state_bg_mean", "state_bl_mean", "state_score_mean",
                            "state_samples", "terminal_reason"]:
                    clean[col] = clean[col].astype("float32")
                table = pa.Table.from_pandas(clean[list(schema.names)],
                                             schema=schema, preserve_index=False)
                writer.write_table(table)
                total_valid += len(clean)
            print(f"  [{i}/{len(files)}] {os.path.basename(path)} "
                  f"raw={total_raw:,} valid={total_valid:,}", flush=True)

    if total_valid == 0:
        out_path.unlink(missing_ok=True)
        print(f"  유효 행 없음: {pattern}")
        return 0

    size_mb = out_path.stat().st_size / 1024 / 1024
    print(f"  → {out_path} ({total_valid:,}행, {size_mb:.1f} MB)")
    return total_valid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-dir", default="merged")
    parser.add_argument("--out-dir", default="parquet")
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument("--group", choices=list(GROUPS.keys()),
                        default=None, help="변환할 그룹 1개만 지정 (기본: 전체)")
    args = parser.parse_args()

    targets = {args.group: GROUPS[args.group]} if args.group else GROUPS

    total = 0
    for name, pattern in targets.items():
        print(f"\n[{name}] {pattern}")
        out_path = Path(args.out_dir) / f"{name}.parquet"
        n = convert_group(args.csv_dir, pattern, out_path, args.chunksize)
        total += n

    print(f"\n완료: 유효 행 {total:,}")


if __name__ == "__main__":
    main()
