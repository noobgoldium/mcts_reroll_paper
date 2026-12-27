#!/usr/bin/env python3
"""
CSV → Parquet 전처리 (슬롯 상태 + 행동별 MCTS 가치 보존).

merged_v3/ 폴더의 raw schema v4 CSV를 읽어 parquet_v3/ 폴더에 저장한다.

출력 파일:
  <out-dir>/baseline.parquet   — biscuit_tier_*_goal_*_merged.csv
  <out-dir>/fixed_1.parquet    — fixed_1_tier_*_goal_*.csv
  <out-dir>/fixed_2.parquet    — fixed_2_tier_*_goal_*.csv

컬럼 구성
  [기존 11열]  state_*_mean, resource_tier, goal_id, best_action, biscuit_id,
               state_samples, terminal_reason  (이름/dtype 불변: 기존 q1_classifier 호환)
  [전역]       progress, goal_quality_progress, budget_g, budget_l, tier_0..4, opt0..11_tier
  [슬롯]       slot{0..3}_{opt_idx,value,tier,matched}
  [행동 가치]  best_q, q_general, q_light_0..3, q_stop  (무효 = NaN)
               visits_general, visits_light_0..3, visits_stop, legal_mask
  [분석용]     slot{X}_match_*, matched_count, goal_achieved, bg_spent, bl_spent,
               decision_step, matched_at_switch, fixed_slot_mask  (모델 입력 아님)

가치 무효 규칙: 기존 sentinel(-1), 빈 필드, visits==0 은 모두 NaN 으로 통일한다.
레거시 CSV(새 11열 없음)는 visits/legal_mask 를 상태·기존 열에서 유도한다.

Usage:
  python preprocess.py --csv-dir merged_v3 --out-dir parquet_v3 [--group baseline] [--tier 0] [--verify 1000]
"""
import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ── 컬럼 정의 ────────────────────────────────────────────────────────────────
F32, U8, U16, U32, I8, I16, I32, I64 = "f32", "u8", "u16", "u32", "i8", "i16", "i32", "i64"
NP = {F32: "float32", U8: "uint8", U16: "uint16", U32: "uint32",
      I8: "int8", I16: "int16", I32: "int32", I64: "int64"}

CONTINUOUS = [
    "state_progress_mean", "state_matched_mean", "state_bg_mean",
    "state_bl_mean", "state_score_mean",
]
# 기존 호환 필수 컬럼 (q1_classifier.REQUIRED 와 동일)
REQUIRED = CONTINUOUS + [
    "resource_tier", "goal_id", "best_action", "biscuit_id",
    "state_samples", "terminal_reason",
]

Q_LIGHT = [f"q_light_{i}" for i in range(4)]
V_COLS = ["visits_general"] + [f"visits_light_{i}" for i in range(4)] + ["visits_stop"]
Q_COLS = ["q_general"] + Q_LIGHT + ["q_stop"]          # 행동 0..5 순서 (visits 와 1:1)
NEW_SCHEMA_COLS = Q_LIGHT + V_COLS + ["legal_mask"]    # 엔진이 CSV 끝에 추가하는 11열

SPEC: list[tuple[str, str]] = (
    [(c, F32) for c in CONTINUOUS]
    + [("resource_tier", U8), ("goal_id", U8), ("best_action", U8),
       ("biscuit_id", I64), ("state_samples", F32), ("terminal_reason", F32)]
    + [("progress", F32), ("goal_quality_progress", F32),
       ("budget_g", U32), ("budget_l", U32)]
    + [(f"tier_{i}", U8) for i in range(5)]
    + [(f"opt{i}_tier", U8) for i in range(12)]
    + [(f"slot{s}_{k}", t) for s in range(4)
       for k, t in (("opt_idx", U8), ("value", F32), ("tier", U8), ("matched", U8))]
    + [("best_q", F32)] + [(c, F32) for c in Q_COLS]
    + [(c, U32) for c in V_COLS] + [("legal_mask", U8)]
    + [(f"slot{s}_{k}", t) for s in range(4)
       for k, t in (("match_event", U8), ("match_action", I8),
                    ("match_x", I16), ("match_step", I16), ("match_score", F32))]
    + [("matched_count", U8), ("goal_achieved", U8), ("bg_spent", U32),
       ("bl_spent", U32), ("decision_step", U16), ("matched_at_switch", I8),
       ("bl_remaining_at_switch", I32), ("light_session_active", U8),
       ("fixed_slot_mask", U8)]
)
SPEC_NAMES = [n for n, _ in SPEC]
SPEC_TYPE = dict(SPEC)

GROUPS = {
    "baseline": "biscuit_tier_*_goal_*_merged.csv",
    "fixed_1":  "fixed_1_tier_*_goal_*.csv",
    "fixed_2":  "fixed_2_tier_*_goal_*.csv",
}

VIOLATION_LIMIT = 0.001   # 새 스키마 행 중 비정상 행동 비율 허용 한계 (0.1%)


def arrow_schema():
    import pyarrow as pa
    amap = {F32: pa.float32(), U8: pa.uint8(), U16: pa.uint16(), U32: pa.uint32(),
            I8: pa.int8(), I16: pa.int16(), I32: pa.int32(), I64: pa.int64()}
    return pa.schema(
        [(n, amap[t]) for n, t in SPEC],
        metadata={b"mcts_csv_schema_version": b"4", b"parquet_schema_version": b"4"},
    )


def needed_columns(header: list[str]) -> list[str]:
    """CSV에서 읽어야 하는 컬럼 (SPEC 컬럼 + q 유도에 필요한 보조 컬럼)."""
    extra = ["q_stop_visits", "fixed_slot_policy_version"]
    want = set(SPEC_NAMES) | set(extra)
    return [c for c in header if c in want]


def _col(df: pd.DataFrame, name: str, default: float) -> np.ndarray:
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype="float64", copy=True)
    return np.full(len(df), default, dtype="float64")


def _int(df: pd.DataFrame, name: str, kind: str, default: float | None = None) -> np.ndarray:
    if default is None:
        default = -1 if (name.endswith(("match_action", "match_step"))
                         or name in ("matched_at_switch", "bl_remaining_at_switch")
                         or name.endswith("_match_x")) else 0
    arr = _col(df, name, default)
    arr = np.where(np.isfinite(arr), arr, default)
    info = np.iinfo(NP[kind])
    # 조용히 잘리면(예: tier 4 의 budget_g ≈ 10만 > uint16) 학습 입력이 오염되므로 즉시 중단한다.
    if arr.size and (arr.min() < info.min or arr.max() > info.max):
        raise SystemExit(f"컬럼 {name}: 값 범위 [{arr.min():.0f}, {arr.max():.0f}] 가 "
                         f"{NP[kind]} 범위를 벗어납니다. preprocess.SPEC 의 dtype 을 넓히세요.")
    return arr.astype(NP[kind])


def transform(df: pd.DataFrame) -> tuple[dict, dict]:
    """원본 청크(float64) → (Parquet 컬럼 dict, 통계). 유효하지 않은 행은 제거."""
    stats = {"raw": len(df), "valid": 0, "new_rows": 0, "new_violations": 0,
             "legacy_rows": 0, "legacy_best_not_legal": 0}
    if "fixed_slot_policy_version" in df.columns:
        versions = pd.to_numeric(df["fixed_slot_policy_version"], errors="coerce")
        if versions.isna().any() or not versions.eq(1).all():
            raise ValueError(
                "unsupported fixed_slot_policy_version values: "
                f"{sorted(versions.dropna().unique().tolist())}"
            )
    for col in REQUIRED:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    mask = (
        df[REQUIRED].notna().all(axis=1)
        & (df["state_samples"] > 0)
        & (df["terminal_reason"] == 0)
        & df["best_action"].between(0, 5)
        & df["resource_tier"].between(0, 4)
        & df["goal_id"].between(0, 9)
    )
    mask &= np.isfinite(df[CONTINUOUS].to_numpy(dtype="float64")).all(axis=1)
    df = df.loc[mask]
    n = len(df)
    stats["valid"] = n
    if n == 0:
        return {}, stats

    has_new = all(c in df.columns for c in V_COLS) and "legal_mask" in df.columns
    out: dict[str, np.ndarray] = {}

    # 슬롯 matched 먼저 (legal_mask 유도에 사용)
    matched = np.stack([_col(df, f"slot{s}_matched", 0) for s in range(4)], axis=1)
    matched = np.where(np.isfinite(matched), matched, 0).astype(np.int64)
    bg = np.where(np.isfinite(_col(df, "budget_g", 0)), _col(df, "budget_g", 0), 0)
    bl = np.where(np.isfinite(_col(df, "budget_l", 0)), _col(df, "budget_l", 0), 0)
    mcount = matched.sum(axis=1)
    best = df["best_action"].to_numpy(dtype="int64")

    # ── 방문 횟수 / Q / legal_mask ──────────────────────────────────────────
    qraw = {c: _col(df, c, np.nan) for c in ["best_q"] + Q_COLS}
    if has_new:
        visits = np.stack([np.nan_to_num(_col(df, c, 0), nan=0.0) for c in V_COLS], axis=1)
        visits = np.maximum(visits, 0).astype(np.int64)
        legal = np.nan_to_num(_col(df, "legal_mask", 0), nan=0.0).astype(np.int64)
        # 새 스키마: 빈 필드/visits==0 → NaN. q_general/q_stop 의 -1 sentinel 도 NaN.
        for k, qc in enumerate(Q_COLS):
            q = qraw[qc]
            bad = ~np.isfinite(q) | (q < 0) | (visits[:, k] == 0)
            qraw[qc] = np.where(bad, np.nan, q)
        ok_bit = ((legal >> best) & 1) == 1
        ok_vis = visits[np.arange(n), best] > 0
        stats["new_rows"] = n
        stats["new_violations"] = int((~(ok_bit & ok_vis)).sum())
    else:
        # 레거시: q 유효성은 sentinel(<0)로 판단, visits 는 보수적으로 유도
        for qc in Q_COLS:
            q = qraw[qc]
            qraw[qc] = np.where(~np.isfinite(q) | (q < 0), np.nan, q)
        visits = np.zeros((n, 6), dtype=np.int64)
        visits[:, 0] = np.isfinite(qraw["q_general"]).astype(np.int64)
        qsv = np.nan_to_num(_col(df, "q_stop_visits", 0), nan=0.0).astype(np.int64)
        visits[:, 5] = np.where(np.isfinite(qraw["q_stop"]), np.maximum(qsv, 1), 0)
        legal = np.zeros(n, dtype=np.int64)
        legal |= ((bg >= 1) & (mcount < 2)).astype(np.int64)
        for s in range(4):
            legal |= (((bl >= 1) & (mcount > 0) & (matched[:, s] == 0)).astype(np.int64)) << (s + 1)
        legal |= 1 << 5
        stats["legacy_rows"] = n
        stats["legacy_best_not_legal"] = int((((legal >> best) & 1) == 0).sum())
        # 레거시에는 슬롯별 Q 가 없다 (q_light_* 는 NaN)
    qraw["best_q"] = np.where(np.isfinite(qraw["best_q"]) & (qraw["best_q"] >= 0),
                              qraw["best_q"], np.nan)

    # ── 컬럼 채우기 ─────────────────────────────────────────────────────────
    special = set(Q_COLS) | {"best_q"} | set(V_COLS) | {"legal_mask"}
    for name, kind in SPEC:
        if name in special:
            continue
        if kind in (F32,):
            out[name] = df[name].to_numpy(dtype="float32") if name in df.columns \
                else np.full(n, np.nan, dtype="float32")
        elif name == "fixed_slot_mask":
            out[name] = _int(df, name, kind, 0)
        else:
            out[name] = _int(df, name, kind)
    for qc in ["best_q"] + Q_COLS:
        out[qc] = qraw[qc].astype("float32")
    for k, vc in enumerate(V_COLS):
        out[vc] = np.clip(visits[:, k], 0, np.iinfo("uint32").max).astype("uint32")
    out["legal_mask"] = (legal & 0x3F).astype("uint8")
    out["best_action"] = best.astype("uint8")
    return out, stats


def convert_group(
    csv_dir: str,
    pattern: str,
    out_path: Path,
    chunksize: int,
    kind: str,
    allow_legacy_fixed: bool = False,
) -> tuple[int, dict]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    files = sorted(glob.glob(os.path.join(csv_dir, pattern)))
    if not files:
        print(f"  파일 없음: {pattern} — 건너뜀")
        return 0, {}

    schema = arrow_schema()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tot = {"raw": 0, "valid": 0, "new_rows": 0, "new_violations": 0,
           "legacy_rows": 0, "legacy_best_not_legal": 0}

    # ParquetWriter: 청크마다 append → concat 없음, RAM = 청크 1개분만 사용
    with pq.ParquetWriter(str(out_path), schema, compression="snappy") as writer:
        for i, path in enumerate(files, 1):
            header = pd.read_csv(path, nrows=0).columns.tolist()
            from mcts_csv_schema import validate_header
            legacy_fixed = kind == "fixed" and "fixed_slot_policy_version" not in header
            if legacy_fixed and not allow_legacy_fixed:
                print(
                    f"  구버전 fixed CSV 제외: {os.path.basename(path)} "
                    "(fixed_slot_policy_version 없음)",
                    flush=True,
                )
                continue
            validate_header(
                header, kind, str(path),
                allow_legacy_fixed=(legacy_fixed and allow_legacy_fixed),
                allow_legacy_reward=True,
            )
            missing = set(REQUIRED) - set(header)
            if missing:
                raise ValueError(f"{path}: 필수 학습 컬럼 누락 {sorted(missing)}")
            usecols = needed_columns(header)
            for chunk in pd.read_csv(path, usecols=usecols, dtype="float64",
                                     chunksize=chunksize):
                cols, st = transform(chunk)
                for k in tot:
                    tot[k] += st[k]
                if not cols:
                    continue
                writer.write_table(pa.Table.from_pydict(cols, schema=schema))
            print(f"  [{i}/{len(files)}] {os.path.basename(path)} "
                  f"raw={tot['raw']:,} valid={tot['valid']:,}", flush=True)

    if tot["valid"] == 0:
        out_path.unlink(missing_ok=True)
        print(f"  유효 행 없음: {pattern}")
        return 0, tot

    if tot["legacy_rows"]:
        r = tot["legacy_best_not_legal"] / tot["legacy_rows"]
        print(f"  [레거시 {tot['legacy_rows']:,}행] 유도 legal_mask 에 best_action 미포함: "
              f"{tot['legacy_best_not_legal']:,} ({r:.4%})")
    if tot["new_rows"]:
        r = tot["new_violations"] / tot["new_rows"]
        print(f"  [신규 스키마 {tot['new_rows']:,}행] best_action 비정상(legal/visits) "
              f"{tot['new_violations']:,} ({r:.4%})")
        if r > VIOLATION_LIMIT:
            out_path.unlink(missing_ok=True)
            raise SystemExit(f"비정상 행 비율 {r:.4%} > {VIOLATION_LIMIT:.2%}: {pattern}")
        if tot["new_violations"]:
            print("  경고: 일부 행에서 best_action 이 legal_mask/visits 와 불일치")

    size_mb = out_path.stat().st_size / 1024 / 1024
    print(f"  → {out_path} ({tot['valid']:,}행, {size_mb:.1f} MB)")
    return tot["valid"], tot


def verify_group(csv_dir: str, pattern: str, out_path: Path, n_check: int,
                 chunksize: int = 100_000) -> None:
    """첫 CSV 의 앞 청크를 독립적으로 필터링해 Parquet 앞부분과 첫 N행/무작위 N행 비교."""
    import pyarrow.parquet as pq

    files = sorted(glob.glob(os.path.join(csv_dir, pattern)))
    if not files or not out_path.exists():
        return
    header = pd.read_csv(files[0], nrows=0).columns.tolist()
    raw = pd.read_csv(files[0], usecols=needed_columns(header), dtype="float64", nrows=chunksize)
    ok = (
        (raw["state_samples"] > 0) & (raw["terminal_reason"] == 0)
        & raw["best_action"].between(0, 5) & raw["resource_tier"].between(0, 4)
        & raw["goal_id"].between(0, 9)
        & np.isfinite(raw[CONTINUOUS].to_numpy()).all(axis=1)
    )
    ref = raw.loc[ok].reset_index(drop=True)
    batch = next(pq.ParquetFile(out_path).iter_batches(batch_size=len(ref)))
    got = batch.to_pandas()
    assert len(got) == len(ref), f"verify: 행 수 불일치 {len(got)} != {len(ref)}"

    direct = [c for c in SPEC_NAMES if c in ref.columns and c not in
              set(Q_COLS) | {"best_q", "legal_mask"} | set(V_COLS)]
    rng = np.random.default_rng(0)
    idx = np.unique(np.concatenate([
        np.arange(min(n_check, len(ref))),
        rng.choice(len(ref), size=min(n_check, len(ref)), replace=False)]))
    for c in direct:
        a = ref.loc[idx, c].to_numpy(dtype="float64")
        b = got.loc[idx, c].to_numpy(dtype="float64")
        a = np.where(np.isfinite(a), a, np.nan)
        if not np.allclose(a, b, rtol=1e-5, atol=1e-5, equal_nan=True):
            raise AssertionError(f"verify: 컬럼 {c} 불일치")
    for qc in Q_COLS + ["best_q"]:
        if qc not in ref.columns:
            continue
        a = ref.loc[idx, qc].to_numpy(dtype="float64")
        b = got.loc[idx, qc].to_numpy(dtype="float64")
        exp = np.where(np.isfinite(a) & (a >= 0), a, np.nan)
        if qc in Q_COLS and "visits_general" in ref.columns:
            vk = V_COLS[Q_COLS.index(qc)]
            exp = np.where(ref.loc[idx, vk].to_numpy() > 0, exp, np.nan)
        if not np.allclose(exp, b, rtol=1e-5, atol=1e-5, equal_nan=True):
            raise AssertionError(f"verify: 컬럼 {qc} (Q 무효 규칙) 불일치")
    print(f"  verify OK: {len(idx)}행 × {len(direct) + len(Q_COLS) + 1}컬럼 비교")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-dir", default="merged_v3")
    parser.add_argument("--out-dir", default="parquet_v3")
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument("--group", choices=list(GROUPS.keys()),
                        default=None, help="변환할 그룹 1개만 지정 (기본: 전체)")
    parser.add_argument("--tier", type=int, default=None, metavar="T",
                        help="자원 티어 1개만 변환 (디스크 보호용 — 생략 시 전체 티어). "
                             "출력 파일명이 {group}_t{T}.parquet 로 바뀐다.")
    parser.add_argument("--verify", type=int, default=0, metavar="N",
                        help="변환 후 CSV↔Parquet 첫 N행/무작위 N행 일치 검사")
    args = parser.parse_args()

    targets = {args.group: GROUPS[args.group]} if args.group else GROUPS

    total = 0
    for name, pattern in targets.items():
        if args.tier is not None:
            assert "tier_*_goal_*" in pattern, f"--tier 미지원 패턴: {pattern}"
            pattern = pattern.replace("tier_*_goal_*", f"tier_{args.tier}_goal_*")
            out_name = f"{name}_t{args.tier}.parquet"
        else:
            out_name = f"{name}.parquet"
        print(f"\n[{name}] {pattern}")
        out_path = Path(args.out_dir) / out_name
        kind = "general" if name == "baseline" else "fixed"
        n, _ = convert_group(
            args.csv_dir, pattern, out_path, args.chunksize, kind,
            allow_legacy_fixed=(name == "fixed_2"),
        )
        if n and args.verify > 0:
            verify_group(args.csv_dir, pattern, out_path, args.verify)
        total += n

    print(f"\n완료: 유효 행 {total:,}")


if __name__ == "__main__":
    main()
