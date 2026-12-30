#!/usr/bin/env python3
"""
Q1 관측 분석: general/fixed_1 데이터에서 실제 빛도우 전환이 일어난 비스킷만 비교.

분석 규칙:
- 입력 출처는 general과 fixed_1만 허용한다. fixed_2는 Q1에서 제외한다.
- matched_at_switch == 1과 == 2만 Q1 비교군으로 사용한다.
- matched_at_switch == -1(무전환), 3 이상(1/2 매칭 전환 비교 범위 밖)은 제외하고 건수를 출력한다.
- source × matched_at_switch로 분리해 general과 fixed_1을 서로 섞어 집계하지 않는다.
- 성공률 CI는 Wilson score interval을 사용해 항상 [0, 1] 범위를 보장한다.

주의: 인과 실험이 아니라 MCTS 관측 경로의 비교임.

Usage:
  python q1_matched_at_switch_analysis.py --csv-dir merged --fixed1-dir fixed_1 --output q1_switch_summary.csv
분석 규칙(추가, 효율):
- bg_spent(일반도우 리롤 수)와 bl_spent(빛도우 리롤 수)는 서로 다른 자원이라
  단순히 더해서 "총 소모량"으로 쓸 수 없다. 실제 게임 교환비를 바탕으로 한
  general-dough-equivalent 비용으로 환산해 효율(품질/비용)을 계산한다
  (GENERAL_DOUGH_PER_LIGHT_DOUGH 참고).
- 효율은 그룹 평균의 비율(ratio-of-means)로 추정하고, 동일 에피소드를 쌍으로
  재표본해 신뢰구간을 구한다(개별 에피소드 비율은 비용이 0에 가까울 때
  발산하므로 쓰지 않는다).
"""
import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from mcts_csv_schema import (
    validate_header as validate_mcts_header,
    GOAL_QUALITY_COLUMN,
)
from goal_quality import goal_quality_from_frame

from analysis_io import write_analysis_csv

REQUIRED = [
    "biscuit_id", "resource_tier", "goal_id", "decision_step",
    "matched_at_switch", "goal_achieved", "terminal_reason",
    "best_action", "legal_mask",
    "visits_general", "visits_light_0", "visits_light_1",
    "visits_light_2", "visits_light_3", "visits_stop",
    "bg_spent", "bl_spent", "biscuit_score", "progress",
]

# 실제 게임 경제 기반 교환비: "구린"(최하위) 비스킷 1개를 분해하면
#   - 100% 확률로 일반도우 120개
#   - 1/2 확률로 빛도우 3개 (기댓값 1.5개)
# 를 얻는다. 같은 분해 행위에서 고정 비율로 함께 나오므로, 두 자원의
# 상대적 획득 비용(교환비)은 120 / 1.5 = 80, 즉 빛도우 1개 ≈ 일반도우 80개다.
# 이 비율로 bl_spent를 일반도우 단위로 환산해 bg_spent와 더한다.
TRASH_BISCUIT_GENERAL_DOUGH_YIELD = 120.0
TRASH_BISCUIT_LIGHT_DOUGH_YIELD = 3.0
TRASH_BISCUIT_LIGHT_DOUGH_PROBABILITY = 0.5
GENERAL_DOUGH_PER_LIGHT_DOUGH = TRASH_BISCUIT_GENERAL_DOUGH_YIELD / (
    TRASH_BISCUIT_LIGHT_DOUGH_YIELD * TRASH_BISCUIT_LIGHT_DOUGH_PROBABILITY
)  # == 80.0


def aggregate_file(
    path: str,
    schema_kind: str = "general",
    allow_legacy_fixed: bool = False,
) -> pd.DataFrame:
    """한 CSV(tier x goal)를 biscuit 단위 결과 1행으로 축약한다.

    progress/bg_spent/bl_spent/biscuit_score/goal_achieved는 각 결정 시점의
    현재 값이므로 최대 decision_step 행에서 읽는다. best_goal_progress는 경로
    전체의 최대 progress다. 마지막 행의 terminal_reason와 직전 STOP 결정의
    legal_mask/visits를 함께 검사해 실제 완료 경로인지 판정한다.
    """
    header = pd.read_csv(path, nrows=0).columns.tolist()
    validate_mcts_header(
        header, schema_kind, path,
        allow_legacy_fixed=allow_legacy_fixed,
    )
    missing = set(REQUIRED) - set(header)
    if missing:
        raise ValueError(f"{path}: 필수 컬럼 누락 {sorted(missing)}")
    slot_columns = [
        name
        for slot in range(4)
        for name in (f"slot{slot}_opt_idx", f"slot{slot}_value")
    ]
    fixed_columns = (
        ["fixed_slot_mask"]
        + (["fixed_slot_policy_version"] if "fixed_slot_policy_version" in header else [])
    ) if schema_kind == "fixed" else []
    has_engine_quality_column = GOAL_QUALITY_COLUMN in header
    quality_columns = [GOAL_QUALITY_COLUMN] if has_engine_quality_column else []
    read_columns = REQUIRED + slot_columns + fixed_columns + quality_columns
    df = pd.read_csv(path, usecols=read_columns)
    for col in read_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "fixed_slot_policy_version" in df.columns:
        versions = df["fixed_slot_policy_version"].dropna().unique()
        if df["fixed_slot_policy_version"].isna().any() or not np.isin(versions, [1]).all():
            raise ValueError(
                f"{path}: unsupported fixed_slot_policy_version values "
                f"{sorted(versions.tolist())}"
            )
    df = df.dropna(subset=[
        "biscuit_id", "decision_step", "matched_at_switch", "terminal_reason"
    ])
    if not df["terminal_reason"].isin([0, 1, 2, 3]).all():
        raise ValueError(f"{path}: terminal_reason must be one of 0, 1, 2, 3")
    invalid_progress = (
        df["progress"].isna()
        | ~np.isfinite(df["progress"].to_numpy(dtype=float))
        | (df["progress"] < -1e-6)
        | (df["progress"] > 1.0 + 1e-6)
    )
    if invalid_progress.any():
        raise ValueError(
            f"{path}: progress must be finite and within [0, 1]; "
            f"invalid rows={int(invalid_progress.sum())}"
        )

    key = ["resource_tier", "goal_id", "biscuit_id"]
    df = df.sort_values(key + ["decision_step"], kind="stable").copy()
    if has_engine_quality_column:
        # The engine now records this continuous diagnostic directly
        # (mcts_engine.cpp's goal_quality_progress(), computed with the exact
        # same formula as goal_quality_from_frame() below); prefer it so we
        # don't recompute from the slot columns when the authoritative value
        # is already there.
        df["goal_quality_progress"] = pd.to_numeric(
            df[GOAL_QUALITY_COLUMN], errors="coerce"
        ).clip(0.0, 1.0)
    else:
        # Legacy CSVs predate the engine-native column: reconstruct continuous
        # target quality from the four persisted slot option/value pairs.
        # Diagnostic-only; does not alter the historical MCTS reward.
        df["goal_quality_progress"] = goal_quality_from_frame(df)

    # The fixed-slot generator records which physical positions were designated
    # as immutable. Audit old fixed CSVs because the historical general-reroll
    # implementation did not honor this mask.
    if schema_kind == "fixed":
        mask_first = df.groupby(key, sort=False)["fixed_slot_mask"].transform("first")
        fixed_ok = df["fixed_slot_mask"].eq(mask_first)
        for slot in range(4):
            bit_locked = (mask_first.astype("int64") & (1 << slot)).ne(0)
            initial_opt = df.groupby(key, sort=False)[f"slot{slot}_opt_idx"].transform("first")
            initial_value = df.groupby(key, sort=False)[f"slot{slot}_value"].transform("first")
            current_opt = df[f"slot{slot}_opt_idx"]
            current_value = df[f"slot{slot}_value"]
            same_slot = current_opt.eq(initial_opt) & np.isclose(
                current_value.to_numpy(dtype=float),
                initial_value.to_numpy(dtype=float),
                rtol=0.0,
                atol=1e-5,
            )
            fixed_ok &= ~bit_locked | same_slot
        fixed_integrity = (
            df.assign(__fixed_ok=fixed_ok)
            .groupby(key, sort=False)["__fixed_ok"].all()
            .rename("fixed_slot_integrity")
        )
    else:
        fixed_integrity = None

    # Preserve the immediately preceding policy decision so old CSVs can be
    # audited for a STOP chosen while a legal continuation remained unvisited.
    df = df.sort_values(key + ["decision_step"], kind="stable").copy()
    previous_columns = [
        "best_action", "legal_mask", "visits_general",
        "visits_light_0", "visits_light_1", "visits_light_2",
        "visits_light_3", "visits_stop",
    ]
    grouped = df.groupby(key, sort=False)
    for column in previous_columns:
        df[f"previous_{column}"] = grouped[column].shift(1)

    last = df.groupby(key, sort=False).tail(1)
    grouped = df.groupby(key, sort=False)
    best_progress = grouped["progress"].max().rename("best_goal_progress_any")
    best_quality = grouped["goal_quality_progress"].max().rename("best_goal_quality_any")
    out = (
        last.set_index(key)
        .join(best_progress)
        .join(best_quality)
        .reset_index()
    )
    if fixed_integrity is not None:
        out = out.set_index(key).join(fixed_integrity).reset_index()
    else:
        out["fixed_slot_integrity"] = True

    # A STOP terminal is valid only when the preceding decision selected STOP,
    # visited STOP itself, and visited every legal continuation at least once.
    stopped = out["terminal_reason"].eq(1)
    previous_action = pd.to_numeric(out["previous_best_action"], errors="coerce")
    previous_mask = pd.to_numeric(out["previous_legal_mask"], errors="coerce")
    previous_stop_visits = pd.to_numeric(out["previous_visits_stop"], errors="coerce")
    underexplored_stop = stopped & ~(
        previous_action.eq(5) & previous_mask.notna() &
        previous_stop_visits.fillna(0).gt(0)
    )
    visit_columns = (
        (0, "previous_visits_general"),
        (1, "previous_visits_light_0"),
        (2, "previous_visits_light_1"),
        (3, "previous_visits_light_2"),
        (4, "previous_visits_light_3"),
    )
    for action, visits_column in visit_columns:
        legal = (
            previous_mask.fillna(0).astype("int64") & (1 << action)
        ).ne(0)
        unvisited = pd.to_numeric(
            out[visits_column], errors="coerce"
        ).fillna(0).le(0)
        underexplored_stop |= stopped & legal & unvisited

    out["underexplored_stop"] = underexplored_stop
    # Reasons 1/2 are terminal by mechanics, but an unvisited alternative means
    # the policy's voluntary STOP is not a trustworthy search conclusion.
    out["trajectory_complete"] = (
        out["terminal_reason"].isin([1, 2]) & ~out["underexplored_stop"]
    )
    # The raw MCTS CSV already stores terminal progress at every decision state.
    # Reconstruct the exact reward formula used by compute_reward() without rerunning MCTS.
    out["goal_progress"] = out["progress"].clip(0.0, 1.0)
    out["best_goal_progress"] = out["best_goal_progress_any"].clip(0.0, 1.0)
    out["goal_quality"] = out["goal_quality_progress"].clip(0.0, 1.0)
    out["best_goal_quality"] = out["best_goal_quality_any"].clip(0.0, 1.0)
    out["mcts_reward"] = (
        np.power(out["goal_progress"] * 2.0, 3.0)
        + (out["biscuit_score"] / 200.0) * 0.1
    )
    # General-dough-equivalent total cost; see GENERAL_DOUGH_PER_LIGHT_DOUGH.
    out["resource_cost_g_equiv"] = (
        out["bg_spent"] + out["bl_spent"] * GENERAL_DOUGH_PER_LIGHT_DOUGH
    )
    out = out[key + [
        "matched_at_switch", "goal_achieved", "terminal_reason",
        "trajectory_complete", "underexplored_stop", "fixed_slot_integrity",
        "decision_step", "goal_progress",
        "best_goal_progress", "goal_quality", "best_goal_quality", "mcts_reward",
        "bg_spent", "bl_spent", "resource_cost_g_equiv", "biscuit_score",
    ]]
    out["matched_at_switch"] = out["matched_at_switch"].astype(int)
    out["terminal_reason"] = out["terminal_reason"].astype(int)
    return out.dropna(subset=["goal_achieved", "goal_progress", "mcts_reward"])


def _load_source_records(
    csv_dir: str,
    pattern: str,
    schema_kind: str,
    source: str,
) -> list[pd.DataFrame]:
    files = sorted(glob.glob(os.path.join(csv_dir, pattern)))
    if not files:
        print(f"  {source}: 파일 없음 ({csv_dir}/{pattern})", flush=True)
        return []

    frames = []
    for i, path in enumerate(files, 1):
        legacy_fixed = False
        if schema_kind == "fixed":
            header = pd.read_csv(path, nrows=0).columns.tolist()
            legacy_fixed = "fixed_slot_policy_version" not in header
            if legacy_fixed:
                print(
                    f"  {source}: 구버전 fixed CSV 무결성 사후검사 "
                    f"({os.path.basename(path)})",
                    flush=True,
                )
        # Legacy fixed files are accepted only with the exact known legacy
        # header. aggregate_file independently audits that locked slots never
        # changed; invalid episodes are excluded from Q1 aggregation.
        frame = aggregate_file(
            path,
            schema_kind=schema_kind,
            allow_legacy_fixed=legacy_fixed,
        )
        frame["source"] = source
        frames.append(frame)
        print(
            f"  [{source} {i}/{len(files)}] {os.path.basename(path)}: "
            f"biscuit {len(frame):,}",
            flush=True,
        )
    return frames


def load_biscuit_records(
    csv_dir: str,
    fixed1_dir: str | None = None,
) -> pd.DataFrame:
    """Load only general and fixed_1 cohorts; fixed_2 is never searched."""
    frames = _load_source_records(
        csv_dir, "biscuit_tier_*_goal_*_merged.csv", "general", "general"
    )
    if fixed1_dir:
        frames.extend(_load_source_records(
            fixed1_dir, "fixed_1_tier_*_goal_*.csv", "fixed", "fixed_1"
        ))

    if not frames:
        raise FileNotFoundError(
            "Q1 입력 CSV 없음: general 또는 fixed_1 merged_v3 파일을 확인하세요."
        )

    biscuits = pd.concat(frames, ignore_index=True)
    key = ["source", "resource_tier", "goal_id", "biscuit_id"]
    duplicated = biscuits.duplicated(key, keep=False)
    if duplicated.any():
        sample = biscuits.loc[duplicated, key].head(5).to_dict("records")
        raise ValueError(f"중복 biscuit identity 발견: {sample}")

    print(
        f"Q1 입력: general/fixed_1만 사용, biscuit {len(biscuits):,}건 "
        f"(fixed_2 미로드)",
        flush=True,
    )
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


RATIO_BOOT_MAX_N = 20_000
RATIO_BOOT_BATCH = 200


def ratio_bootstrap(
    numerator: np.ndarray,
    denominator: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
):
    """Point estimate and CI for mean(numerator)/mean(denominator).

    A ratio of per-episode means (not the mean of per-episode ratios): an
    individual episode's cost can be 0 or near 0 (e.g. it never left the
    initial state), which makes a per-episode quality/cost ratio diverge.
    Resampling episodes jointly (same draw indexes both arrays) keeps the
    numerator/denominator pairing intact across the bootstrap.
    """
    numerator = np.asarray(numerator, dtype=np.float64)
    denominator = np.asarray(denominator, dtype=np.float64)
    valid = np.isfinite(numerator) & np.isfinite(denominator)
    numerator, denominator = numerator[valid], denominator[valid]
    if numerator.size < 2 or denominator.sum() <= 0:
        return np.nan, np.nan, np.nan

    point = float(numerator.mean() / denominator.mean())
    if n_boot <= 0:
        return point, np.nan, np.nan

    size = numerator.size
    if size > RATIO_BOOT_MAX_N:
        # Delta-method normal approximation for the ratio of two means,
        # equivalent to the bootstrap at this sample size but far cheaper.
        num_mean, den_mean = numerator.mean(), denominator.mean()
        num_var, den_var = numerator.var(ddof=1), denominator.var(ddof=1)
        cov = np.cov(numerator, denominator, ddof=1)[0, 1]
        ratio_var = (
            num_var / (num_mean ** 2)
            + den_var / (den_mean ** 2)
            - 2.0 * cov / (num_mean * den_mean)
        ) * (point ** 2) / size
        half = 1.96 * np.sqrt(max(ratio_var, 0.0))
        return point, point - half, point + half

    ratios = []
    remaining = n_boot
    while remaining > 0:
        b = min(RATIO_BOOT_BATCH, remaining)
        idx = rng.integers(0, size, size=(b, size))
        num_means = numerator[idx].mean(axis=1)
        den_means = denominator[idx].mean(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            ratios.append(np.where(den_means > 0, num_means / den_means, np.nan))
        remaining -= b
    ratios = np.concatenate(ratios)
    ratios = ratios[np.isfinite(ratios)]
    if ratios.size == 0:
        return point, np.nan, np.nan
    lo, hi = np.quantile(ratios, [0.025, 0.975])
    return point, float(lo), float(hi)


def proportion_ci(values: np.ndarray, confidence_z: float = 1.959963984540054):
    """Wilson score interval for a binary proportion; always remains in [0, 1]."""
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan, np.nan
    if not np.isin(values, (0.0, 1.0)).all():
        raise ValueError("proportion_ci expects only binary 0/1 observations")

    n = float(values.size)
    p = float(values.mean())
    z2 = confidence_z * confidence_z
    denominator = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denominator
    half = confidence_z * np.sqrt(
        p * (1.0 - p) / n + z2 / (4.0 * n * n)
    ) / denominator
    lower = max(0.0, center - half)
    upper = min(1.0, center + half)
    # Wilson's interval touches the domain boundary exactly for all-zero/all-one
    # samples. Floating-point cancellation can otherwise leave a tiny positive
    # lower bound at p=0 (or upper bound below 1 at p=1).
    if p == 0.0:
        lower = 0.0
    if p == 1.0:
        upper = 1.0
    return lower, upper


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

    if "source" not in biscuits.columns:
        biscuits = biscuits.copy()
        biscuits["source"] = "general"

    # Keep the public analyze() helper usable with compact in-memory records too;
    # aggregate_file() always supplies these audited fields for real CSV inputs.
    defaults = {
        "fixed_slot_integrity": True,
        "trajectory_complete": True,
        "underexplored_stop": False,
        "goal_quality": np.nan,
        "best_goal_quality": np.nan,
    }
    for column, default in defaults.items():
        if column not in biscuits.columns:
            biscuits[column] = default
    if "resource_cost_g_equiv" not in biscuits.columns:
        if {"bg_spent", "bl_spent"}.issubset(biscuits.columns):
            biscuits["resource_cost_g_equiv"] = (
                biscuits["bg_spent"] + biscuits["bl_spent"] * GENERAL_DOUGH_PER_LIGHT_DOUGH
            )
        else:
            biscuits["resource_cost_g_equiv"] = np.nan

    allowed_sources = {"general", "fixed_1"}
    unsupported = ~biscuits["source"].astype(str).isin(allowed_sources)
    if unsupported.any():
        excluded = biscuits.loc[unsupported, "source"].value_counts().to_dict()
        print(f"  Q1 제외 출처(허용: general/fixed_1): {excluded}", flush=True)
    eligible_sources = biscuits.loc[~unsupported].copy()
    invalid_fixed = (
        eligible_sources["source"].eq("fixed_1")
        & ~eligible_sources["fixed_slot_integrity"].astype(bool)
    )
    if invalid_fixed.any():
        print(
            f"  Q1 제외: fixed_1에서 고정 슬롯이 변경된 biscuit "
            f"{int(invalid_fixed.sum()):,}건 (기존 fixed generator mask 버그)",
            flush=True,
        )
        eligible_sources = eligible_sources.loc[~invalid_fixed].copy()

    for (source, tier, goal), all_group in eligible_sources.groupby(
        ["source", "resource_tier", "goal_id"], sort=True
    ):
        switch_values = all_group["matched_at_switch"]
        count_1 = int((switch_values == 1).sum())
        count_2 = int((switch_values == 2).sum())
        no_switch = int((switch_values == -1).sum())
        other_switch = int((~switch_values.isin([-1, 1, 2])).sum())
        print(
            f"  Q1 filter source={source} tier={tier} goal={goal}: "
            f"total={len(all_group):,}, switch_1={count_1:,}, "
            f"switch_2={count_2:,}, no_switch_excluded={no_switch:,}, "
            f"other_switch_excluded={other_switch:,}",
            flush=True,
        )

        # Q1 is specifically the 1-match versus 2-match transition decision.
        # Never let no-switch or >=3-match initial/session cases dilute these groups.
        for matched in (1, 2):
            observed_part = all_group[switch_values == matched]
            if observed_part.empty:
                continue
            # Include every observed switch trajectory, even when the trajectory
            # ended before a valid terminal state. Completion is reported as a
            # separate diagnostic; it must not decide sample inclusion.
            part = observed_part.copy()
            incomplete_count = int((~part["trajectory_complete"].astype(bool)).sum())
            completed_count = int(len(part) - incomplete_count)
            underexplored_stop_count = int(part["underexplored_stop"].sum())
            print(
                f"  Q1 observed switch source={source} tier={tier} goal={goal} "
                f"switch={matched}: included={len(part):,}, "
                f"completed={completed_count:,}, censored={incomplete_count:,}, "
                f"underexplored_STOP={underexplored_stop_count:,}",
                flush=True,
            )
            if part.empty:
                nan = float("nan")
                rows.append({
                    "resource_tier": int(tier),
                    "goal_id": int(goal),
                    "source": str(source),
                    "matched_at_switch": int(matched),
                    "comparison_group": f"{source}_switch_{matched}",
                    "group_label": (
                        f"{source}: switch after {matched} matched slot"
                        f"{'s' if matched != 1 else ''}"
                    ),
                    "biscuit_count": 0,
                    "observed_biscuit_count": len(observed_part),
                    "incomplete_count": incomplete_count,
                    "underexplored_stop_count": underexplored_stop_count,
                    "completion_rate": 0.0,
                    "biscuit_pct": 0.0,
                    "success_count": 0,
                    "partial_progress_count": 0,
                    "partial_quality_count": 0,
                    "success_rate": nan,
                    "success_ci95_low": nan,
                    "success_ci95_high": nan,
                    "goal_progress_mean": nan,
                    "goal_progress_ci95_low": nan,
                    "goal_progress_ci95_high": nan,
                    "best_goal_progress_mean": nan,
                    "best_goal_progress_ci95_low": nan,
                    "best_goal_progress_ci95_high": nan,
                    "goal_quality_mean": nan,
                    "goal_quality_ci95_low": nan,
                    "goal_quality_ci95_high": nan,
                    "best_goal_quality_mean": nan,
                    "best_goal_quality_ci95_low": nan,
                    "best_goal_quality_ci95_high": nan,
                    "mcts_reward_mean": nan,
                    "mcts_reward_ci95_low": nan,
                    "mcts_reward_ci95_high": nan,
                    "bg_spent_mean": nan,
                    "bg_spent_ci95_low": nan,
                    "bg_spent_ci95_high": nan,
                    "bl_spent_mean": nan,
                    "bl_spent_ci95_low": nan,
                    "bl_spent_ci95_high": nan,
                    "resource_cost_g_equiv_mean": nan,
                    "resource_cost_g_equiv_ci95_low": nan,
                    "resource_cost_g_equiv_ci95_high": nan,
                    "efficiency_quality_per_1k_cost": nan,
                    "efficiency_quality_ci95_low": nan,
                    "efficiency_quality_ci95_high": nan,
                    "efficiency_success_per_1k_cost": nan,
                    "efficiency_success_ci95_low": nan,
                    "efficiency_success_ci95_high": nan,
                    "score_mean": nan,
                })
                continue

            achieved = part["goal_achieved"].to_numpy(dtype=float)
            bg = part["bg_spent"].to_numpy(dtype=float)
            bl = part["bl_spent"].to_numpy(dtype=float)
            cost = part["resource_cost_g_equiv"].to_numpy(dtype=float)
            score = part["biscuit_score"].to_numpy(dtype=float)
            goal_progress = part["goal_progress"].to_numpy(dtype=float)
            best_goal_progress = part["best_goal_progress"].to_numpy(dtype=float)
            goal_quality = part["goal_quality"].to_numpy(dtype=float)
            best_goal_quality = part["best_goal_quality"].to_numpy(dtype=float)
            mcts_reward = part["mcts_reward"].to_numpy(dtype=float)

            success_rate = float(np.mean(achieved))
            sr_lo, sr_hi = proportion_ci(achieved)
            progress_lo, progress_hi = bootstrap_ci(goal_progress, n_boot, rng)
            best_progress_lo, best_progress_hi = bootstrap_ci(best_goal_progress, n_boot, rng)
            quality_lo, quality_hi = bootstrap_ci(goal_quality, n_boot, rng)
            best_quality_lo, best_quality_hi = bootstrap_ci(best_goal_quality, n_boot, rng)
            reward_lo, reward_hi = bootstrap_ci(mcts_reward, n_boot, rng)
            bg_lo, bg_hi = bootstrap_ci(bg, n_boot, rng)
            bl_lo, bl_hi = bootstrap_ci(bl, n_boot, rng)
            cost_lo, cost_hi = bootstrap_ci(cost, n_boot, rng)
            # Efficiency = outcome per unit of general-dough-equivalent resource
            # spent, expressed per 1000 cost units for a readable scale (tier
            # budgets range from ~3.2k to ~103k general dough). Estimated as a
            # ratio of means (not mean of per-episode ratios): see
            # ratio_bootstrap()'s docstring for why.
            quality_for_ratio = np.where(np.isfinite(goal_quality), goal_quality, 0.0)
            eff_q, eff_q_lo, eff_q_hi = ratio_bootstrap(
                quality_for_ratio * 1000.0, cost, n_boot, rng
            )
            eff_s, eff_s_lo, eff_s_hi = ratio_bootstrap(
                achieved * 1000.0, cost, n_boot, rng
            )

            rows.append({
                "resource_tier": int(tier),
                "goal_id": int(goal),
                "source": str(source),
                "matched_at_switch": int(matched),
                "comparison_group": f"{source}_switch_{matched}",
                "group_label": (
                    f"{source}: switch after {matched} matched slot"
                    f"{'s' if matched != 1 else ''}"
                ),
                "biscuit_count": len(part),
                "observed_biscuit_count": len(observed_part),
                "incomplete_count": incomplete_count,
                "underexplored_stop_count": underexplored_stop_count,
                "completion_rate": completed_count / len(observed_part),
                "biscuit_pct": round(len(part) / len(all_group) * 100, 1),
                "success_count": int(np.sum(achieved)),
                "partial_progress_count": int(np.count_nonzero(
                    (goal_progress > 0.0) & (goal_progress < 1.0)
                )),
                "partial_quality_count": int(np.count_nonzero(
                    (goal_quality > 0.0) & (goal_quality < 1.0)
                )),
                "success_rate": success_rate,
                "success_ci95_low": sr_lo,
                "success_ci95_high": sr_hi,
                "goal_progress_mean": float(np.mean(goal_progress)),
                "goal_progress_ci95_low": max(0.0, progress_lo) if np.isfinite(progress_lo) else np.nan,
                "goal_progress_ci95_high": min(1.0, progress_hi) if np.isfinite(progress_hi) else np.nan,
                "best_goal_progress_mean": float(np.mean(best_goal_progress)),
                "best_goal_progress_ci95_low": max(0.0, best_progress_lo) if np.isfinite(best_progress_lo) else np.nan,
                "best_goal_progress_ci95_high": min(1.0, best_progress_hi) if np.isfinite(best_progress_hi) else np.nan,
                "goal_quality_mean": float(np.nanmean(goal_quality)) if np.isfinite(goal_quality).any() else np.nan,
                "goal_quality_ci95_low": max(0.0, quality_lo) if np.isfinite(quality_lo) else np.nan,
                "goal_quality_ci95_high": min(1.0, quality_hi) if np.isfinite(quality_hi) else np.nan,
                "best_goal_quality_mean": float(np.nanmean(best_goal_quality)) if np.isfinite(best_goal_quality).any() else np.nan,
                "best_goal_quality_ci95_low": max(0.0, best_quality_lo) if np.isfinite(best_quality_lo) else np.nan,
                "best_goal_quality_ci95_high": min(1.0, best_quality_hi) if np.isfinite(best_quality_hi) else np.nan,
                "mcts_reward_mean": float(np.mean(mcts_reward)),
                "mcts_reward_ci95_low": reward_lo,
                "mcts_reward_ci95_high": reward_hi,
                "bg_spent_mean": float(np.nanmean(bg)),
                "bg_spent_ci95_low": bg_lo,
                "bg_spent_ci95_high": bg_hi,
                "bl_spent_mean": float(np.nanmean(bl)),
                "bl_spent_ci95_low": bl_lo,
                "bl_spent_ci95_high": bl_hi,
                "resource_cost_g_equiv_mean": float(np.nanmean(cost)),
                "resource_cost_g_equiv_ci95_low": cost_lo,
                "resource_cost_g_equiv_ci95_high": cost_hi,
                "efficiency_quality_per_1k_cost": eff_q,
                "efficiency_quality_ci95_low": eff_q_lo,
                "efficiency_quality_ci95_high": eff_q_hi,
                "efficiency_success_per_1k_cost": eff_s,
                "efficiency_success_ci95_low": eff_s_lo,
                "efficiency_success_ci95_high": eff_s_hi,
                "score_mean": float(np.nanmean(score)),
            })

    return pd.DataFrame(rows)

def print_verdict(summary: pd.DataFrame) -> None:
    print("\n" + "=" * 72)
    print("결론: 실제 전환 표본에서 1매칭 vs 2매칭 비교 (출처별)")
    print("=" * 72)

    if summary.empty:
        print("비교 가능한 실제 switch_1/switch_2 표본이 없습니다.")
        return

    for (source, tier, goal), group in summary.groupby(
        ["source", "resource_tier", "goal_id"], sort=True
    ):
        a = group[group["matched_at_switch"] == 1]
        b = group[group["matched_at_switch"] == 2]
        if (
            a.empty or b.empty
            or int(a["biscuit_count"].iloc[0]) == 0
            or int(b["biscuit_count"].iloc[0]) == 0
        ):
            a_text = (
                f"{int(a['observed_biscuit_count'].iloc[0])} observed "
                f"(censored={int(a['incomplete_count'].iloc[0])})"
                if not a.empty else "0/0"
            )
            b_text = (
                f"{int(b['observed_biscuit_count'].iloc[0])} observed "
                f"(censored={int(b['incomplete_count'].iloc[0])})"
                if not b.empty else "0/0"
            )
            print(
                f"source={source} tier={tier} goal={goal}: "
                f"전환 표본 부족 (switch_1={a_text}, switch_2={b_text})"
            )
            continue

        sr_a = float(a["success_rate"].iloc[0])
        sr_b = float(b["success_rate"].iloc[0])
        diff = sr_b - sr_a
        progress_a = float(a["goal_progress_mean"].iloc[0])
        progress_b = float(b["goal_progress_mean"].iloc[0])
        progress_diff = progress_b - progress_a
        quality_a = float(a["goal_quality_mean"].iloc[0]) if "goal_quality_mean" in a else float("nan")
        quality_b = float(b["goal_quality_mean"].iloc[0]) if "goal_quality_mean" in b else float("nan")
        quality_diff = quality_b - quality_a
        cost_a = float(a["resource_cost_g_equiv_mean"].iloc[0]) if "resource_cost_g_equiv_mean" in a else float("nan")
        cost_b = float(b["resource_cost_g_equiv_mean"].iloc[0]) if "resource_cost_g_equiv_mean" in b else float("nan")
        eff_a = float(a["efficiency_quality_per_1k_cost"].iloc[0]) if "efficiency_quality_per_1k_cost" in a else float("nan")
        eff_b = float(b["efficiency_quality_per_1k_cost"].iloc[0]) if "efficiency_quality_per_1k_cost" in b else float("nan")
        eff_diff = eff_b - eff_a

        # Raw outcome (자원 미보정) is reported for transparency, but the
        # verdict is decided by efficiency (품질/자원비용) first: a group that
        # reaches slightly higher quality by burning disproportionately more
        # resource is not actually the better policy. Fall back to raw
        # outcome only when efficiency is unavailable (e.g. both costs are 0).
        if np.isfinite(eff_diff) and abs(eff_diff) > max(abs(eff_a), abs(eff_b)) * 0.01:
            winner = "2매칭 전환 (효율)" if eff_diff > 0 else "1매칭 전환 (효율)"
        elif diff > 0.01:
            winner = "2매칭 전환 (성공률, 효율 차이 작음)"
        elif diff < -0.01:
            winner = "1매칭 전환 (성공률, 효율 차이 작음)"
        elif progress_diff > 0.01:
            winner = "2매칭 전환 (목표 진행도, 효율 차이 작음)"
        elif progress_diff < -0.01:
            winner = "1매칭 전환 (목표 진행도, 효율 차이 작음)"
        else:
            winner = "차이 작음"
        a_count = int(a["success_count"].iloc[0])
        b_count = int(b["success_count"].iloc[0])
        a_n = int(a["biscuit_count"].iloc[0])
        b_n = int(b["biscuit_count"].iloc[0])
        print(
            f"source={source} tier={tier} goal={goal}: "
            f"1매칭 전환 표본 관측 달성률={sr_a * 100:.4f}% ({a_count:,}/{a_n:,}), "
            f"진행도={progress_a * 100:.2f}% "
            f"(완료 경로 {a_n - int(a['incomplete_count'].iloc[0]):,}/{a_n:,}); "
            f"2매칭 전환 표본 관측 달성률={sr_b * 100:.4f}% ({b_count:,}/{b_n:,}), "
            f"진행도={progress_b * 100:.2f}% "
            f"(완료 경로 {b_n - int(b['incomplete_count'].iloc[0]):,}/{b_n:,}); "
            f"진행도 차이={progress_diff * 100:+.2f}%p; "
            f"연속 목표 품질={quality_a * 100:.2f}% vs {quality_b * 100:.2f}% "
            f"(차이={quality_diff * 100:+.2f}%p); "
            f"자원비용(일반도우 환산)={cost_a:,.0f} vs {cost_b:,.0f}; "
            f"효율(품질/1000비용)={eff_a:.3f} vs {eff_b:.3f} "
            f"(차이={eff_diff:+.3f}) → {winner}"
        )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-dir", default="merged",
                        help="general merged_v3 CSV directory")
    parser.add_argument("--fixed1-dir", default=None,
                        help="fixed_1 merged_v3 CSV directory; fixed_2 is never loaded")
    parser.add_argument("--output", default="q1_switch_summary.csv")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    biscuits = load_biscuit_records(args.csv_dir, args.fixed1_dir)
    summary = analyze(biscuits, args.bootstrap, args.seed)

    if summary.empty:
        print("실제 switch_1/switch_2 전환 표본이 없어 Q1 요약 파일 생성을 건너뜁니다.")
        return

    write_analysis_csv(
        summary, args.output, "q1",
        sort_by=["goal_id", "resource_tier", "comparison_group"],
    )
    print(f"\n저장: {args.output}")
    print(summary.to_string(index=False))
    print_verdict(summary)
    print("\n주의: general/fixed_1 출처에서 실제 switch_1/switch_2가 발생한 표본만 포함한 조건부 관측 비교이며, 무작위 배정 인과 실험이 아닙니다.")


if __name__ == "__main__":
    main()
