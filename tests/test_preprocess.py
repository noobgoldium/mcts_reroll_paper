#!/usr/bin/env python3
"""preprocess.py 검증. 실행: python tests/test_preprocess.py [--rows 300000]

실제 레거시 CSV(merged/biscuit_tier_0_goal_0_merged.csv, fixed_1_tier_0_goal_0.csv)의
앞 N행을 임시 디렉터리에 잘라 사용한다 (원본은 읽기 전용).
"""
import argparse
import itertools
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import preprocess as P  # noqa: E402

SRC = {
    "baseline": ROOT / "merged" / "biscuit_tier_0_goal_0_merged.csv",
    "fixed_1": ROOT / "merged" / "fixed_1_tier_0_goal_0.csv",
}


def old_valid_rows(df: pd.DataFrame) -> int:
    """기존(11열) preprocess.valid_chunk 와 동일한 필터의 행 수."""
    for c in P.REQUIRED:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    d = df.dropna(subset=P.REQUIRED)
    m = ((d.state_samples > 0) & (d.terminal_reason == 0) & d.best_action.between(0, 5)
         & d.resource_tier.between(0, 4) & d.goal_id.between(0, 9))
    d = d.loc[m]
    return int(np.isfinite(d[P.CONTINUOUS].to_numpy(dtype="float64")).all(axis=1).sum())


def truncate(name: str, rows: int, dst: Path) -> Path:
    out = dst / SRC[name].name
    with open(SRC[name]) as f, open(out, "w") as g:
        g.writelines(itertools.islice(f, rows + 1))
    return out


def add_new_schema(src: Path, dst: Path) -> None:
    """레거시 CSV 에 합성 새 11열을 붙임 (일부 행은 일부러 비정상/미방문으로 만든다)."""
    df = pd.read_csv(src)
    n = len(df)
    rng = np.random.default_rng(1)
    mc = df["matched_count"].to_numpy()
    legal = np.zeros(n, dtype=int)
    legal |= ((df.budget_g >= 1) & (mc < 2)).to_numpy().astype(int)
    for s in range(4):
        legal |= (((df.budget_l >= 1) & (mc > 0) & (df[f"slot{s}_matched"] == 0))
                  .to_numpy().astype(int)) << (s + 1)
    legal |= 1 << 5
    best = df["best_action"].to_numpy()
    visits = rng.integers(1, 500, size=(n, 6))
    visits[(legal[:, None] >> np.arange(6)) & 1 == 0] = 0       # 불법 → 0
    # best_action 은 항상 방문됨; 합법인 다른 행동 일부는 미방문
    miss = rng.random((n, 6)) < 0.3
    visits[miss] = 0
    ok = best >= 0
    visits[np.arange(n)[ok], best[ok]] = np.maximum(visits[np.arange(n)[ok], best[ok]], 5)
    legal[ok] |= 1 << best[ok]
    for k, c in enumerate(P.V_COLS):
        df[c] = visits[:, k]
    q = rng.random((n, 6)) * 3
    for i in range(4):
        col = df.get("_x", None)
        df[f"q_light_{i}"] = np.where(visits[:, 1 + i] > 0, q[:, 1 + i], np.nan)
    df["legal_mask"] = legal
    # 기존 q_general/q_stop 은 sentinel -1 유지(엔진과 동일)
    df["q_general"] = np.where(visits[:, 0] > 0, q[:, 0], -1.0)
    df["q_stop"] = np.where(visits[:, 5] > 0, q[:, 5], -1.0)
    df.to_csv(dst, index=False)


def convert(csv_dir: Path, group: str, out_dir: Path, verify: int = 500):
    pat = P.GROUPS[group]
    out = out_dir / f"{group}.parquet"
    n, st = P.convert_group(str(csv_dir), pat, out, 50_000)
    P.verify_group(str(csv_dir), pat, out, verify, chunksize=50_000)
    return out, n, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=300_000)
    args = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="pp_test_"))

    # (a) 레거시 실데이터
    for name in SRC:
        d = tmp / f"legacy_{name}"
        d.mkdir()
        src = truncate(name, args.rows, d)
        raw = pd.read_csv(src, usecols=P.needed_columns(pd.read_csv(src, nrows=0).columns.tolist()),
                          dtype="float64")
        expect = old_valid_rows(raw.copy())
        out, n, st = convert(d, name, tmp / f"pq_legacy_{name}")
        assert n == expect, f"{name}: 행 수 {n} != 기존 로직 {expect}"
        t = pq.read_table(out).to_pandas()
        assert len(t) == n
        # 슬롯 값 일치
        ref = raw.loc[(raw.state_samples > 0) & (raw.terminal_reason == 0)
                      & raw.best_action.between(0, 5)].reset_index(drop=True)
        for s in range(4):
            assert np.array_equal(t[f"slot{s}_opt_idx"].to_numpy(), ref[f"slot{s}_opt_idx"].to_numpy()[:n])
            assert np.allclose(t[f"slot{s}_value"].to_numpy(), ref[f"slot{s}_value"].to_numpy()[:n])
        miss = st["legacy_best_not_legal"] / st["legacy_rows"]
        print(f"(a) {name}: rows={n:,} (기존 로직 {expect:,}) 유도 legal_mask 미포함 비율={miss:.4%}")
        assert miss < 0.001, "유도 legal_mask 가 best_action 을 놓침"
        # 레거시: q_light 전부 NaN, 일반/ stop q 는 -1 → NaN
        assert t[P.Q_LIGHT].isna().all().all()
        assert not (t[["q_general", "q_stop", "best_q"]].stack() < 0).any()
        print(f"    columns={len(t.columns)} dtypes ok; q_general 유효 {t.q_general.notna().mean():.3f}")

    # (b) 합성 신규 스키마
    d = tmp / "new_schema"
    d.mkdir()
    src = truncate("baseline", 60_000, d)
    new_csv = d / "biscuit_tier_0_goal_0_merged.csv"
    add_new_schema(src, new_csv)
    out, n, st = convert(d, "baseline", tmp / "pq_new")
    t = pq.read_table(out).to_pandas()
    assert st["new_rows"] == n and st["new_violations"] == 0, st
    for k in range(6):
        qc, vc = P.Q_COLS[k], P.V_COLS[k]
        assert (t.loc[t[vc] == 0, qc].isna()).all(), f"{qc}: visits==0 인데 값 존재"
        assert (t.loc[t[vc] > 0, qc].notna()).all(), f"{qc}: visits>0 인데 NaN"
        assert (t[qc].dropna() >= 0).all()
    assert (((t.legal_mask.to_numpy().astype(int) >> t.best_action.to_numpy().astype(int)) & 1) == 1).all()
    assert t.q_light_0.isna().any() and t.q_light_0.notna().any()
    print(f"(b) 신규 스키마: rows={n:,}, q_light_0 NaN 비율={t.q_light_0.isna().mean():.3f}, 위반=0")

    # (b2) 위반 비율이 한계를 넘으면 비정상 종료
    df = pd.read_csv(new_csv)
    df.loc[df.index[: len(df) // 2], "legal_mask"] = 32  # STOP 만 합법 → 대부분 위반
    bad = tmp / "bad"
    bad.mkdir()
    df.to_csv(bad / "biscuit_tier_0_goal_0_merged.csv", index=False)
    try:
        P.convert_group(str(bad), P.GROUPS["baseline"], tmp / "pq_bad" / "baseline.parquet", 50_000)
        raise AssertionError("위반 과다인데 종료되지 않음")
    except SystemExit as e:
        print(f"(b2) 위반 과다 → 비정상 종료 확인: {str(e)[:60]}")

    # (c) 기존 q1_classifier 로더 호환 (REQUIRED projection)
    try:
        import q1_classifier as Q
        pdir = tmp / "pq_new"
        cont, tier, goal, act, bid, n2 = Q.load_parquet_to_memmap(pdir, "baseline", tmp / "cache")
        assert n2 == n and cont.shape == (n, 5)
        print(f"(c) q1_classifier.load_parquet_to_memmap OK: {n2:,}행")
    except ImportError as e:
        print(f"(c) 건너뜀(의존성 없음): {e}")

    # (d) 회귀: tier 4 처럼 budget_g 가 uint16 을 넘어도 값이 보존되어야 한다
    big = pd.read_csv(new_csv, nrows=2000)
    big["budget_g"] = 103_286
    big["bg_spent"] = 70_000
    cols, _ = P.transform(big.copy())
    assert int(cols["budget_g"].max()) == 103_286 and int(cols["bg_spent"].max()) == 70_000
    print("(d) 큰 budget_g/bg_spent 보존 OK")

    # 크기 추정
    row_bytes = sum(np.dtype(P.NP[k]).itemsize for _, k in P.SPEC)
    comp = (tmp / "pq_new" / "baseline.parquet").stat().st_size / n
    print(f"컬럼 {len(P.SPEC)}개, 행당 압축 전 {row_bytes}B, 압축 후(합성 데이터) {comp:.0f}B")
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
