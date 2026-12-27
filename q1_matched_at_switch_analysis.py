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
    "matched_at_switch", "goal_achieved", "terminal_reason",
    "best_action", "legal_mask",
    "visits_general", "visits_light_0", "visits_light_1",
    "visits_light_2", "visits_light_3", "visits_stop",
    "bg_spent", "bl_spent", "biscuit_score", "progress",
]


def aggregate_file(
    path: str,
    schema_kind: str = "general",
    allow_legacy_fixed: bool = False,
    allow_legacy_reward: bool = False,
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
        allow_legacy_reward=allow_legacy_reward,
    )
    missing = set(REQUIRED) - set(header)
    if missing:
        raise ValueError(f"{path}: 필수 컬럼 누락 {sorted(missing)}")
    fixed_columns = (
        ["fixed_slot_mask"]
        + (["fixed_slot_policy_version"] if "fixed_slot_policy_version" in header else [])
        + [
            name
            for slot in range(4)
            for name in (f"slot{slot}_opt_idx", f"slot{slot}_value")
        ]
    ) if schema_kind == "fixed" else []
    reward_columns = (
        ["goal_quality_progress"] if "goal_quality_progress" in header else []
    )
    read_columns = REQUIRED + reward_columns + fixed_columns
    df = pd.read_csv(path, usecols=read_columns)
    for col in read_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "goal_quality_progress" in df.columns:
        quality = df["goal_quality_progress"].to_numpy(dtype=float)
        invalid_quality = (
            ~np.isfinite(quality) | (quality < -1e-6) | (quality > 1.0 + 1e-6)
        )
        if invalid_quality.any():
            raise ValueError(
                f"{path}: goal_quality_progress must be finite and in [0, 1]; "
                f"invalid rows={int(invalid_quality.sum())}"
            )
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
    best_progress = df.groupby(key, sort=False)["progress"].max().rename("best_goal_progress_any")
    out = (
        last.set_index(key)
        .join(best_progress)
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
    # Keep progress as the exact matched-slot fraction for compatibility.
    # New rows also contain continuous option-tier proximity, used by reward-v2.
    out["goal_progress"] = out["progress"].clip(0.0, 1.0)
    out["best_goal_progress"] = out["best_goal_progress_any"].clip(0.0, 1.0)
    has_quality_progress = "goal_quality_progress" in out.columns
    if has_quality_progress:
        out["goal_quality_progress"] = out["goal_quality_progress"].clip(0.0, 1.0)
        out["reward_version"] = 2
        score_bonus = (out["biscuit_score"] / 200.0).clip(0.0, 1.0) * 0.1
        out["mcts_reward"] = (
            8.0 * out["goal_quality_progress"]
            + out["goal_achieved"].astype(float)
            + score_bonus
        )
    else:
        out["goal_quality_progress"] = np.nan
        out["reward_version"] = 1
        out["mcts_reward"] = (
            np.power(out["goal_progress"] * 2.0, 3.0)
            + (out["biscuit_score"] / 200.0) * 0.1
        )
    out = out[key + [
        "matched_at_switch", "goal_achieved", "terminal_reason",
        "trajectory_complete", "underexplored_stop", "fixed_slot_integrity",
        "decision_step", "goal_progress", "goal_quality_progress", "reward_version",
        "best_goal_progress", "mcts_reward",
        "bg_spent", "bl_spent", "biscuit_score",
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
        if schema_kind == "fixed":
            header = pd.read_csv(path, nrows=0).columns.tolist()
            if "fixed_slot_policy_version" not in header:
                print(
                    f"  {source}: 구버전 fixed CSV 제외 "
                    f"({os.path.basename(path)}); 수정된 엔진으로 재생성 필요",
                    flush=True,
                )
                continue
        # A new-schema file with a bad policy version is corruption, not legacy;
        # aggregate_file must raise rather than silently skipping it.
        frame = aggregate_file(
            path, schema_kind=schema_kind,
            allow_legacy_fixed=(schema_kind == "fixed" and source == "fixed_2"),
            allow_legacy_reward=True,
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
        "goal_quality_progress": np.nan,
        "reward_version": 1,
    }
    for column, default in defaults.items():
        if column not in biscuits.columns:
            biscuits[column] = default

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
        reward_versions = all_group["reward_version"].dropna().unique()
        if len(reward_versions) != 1:
            raise ValueError(
                f"mixed MCTS reward versions within source={source}, tier={tier}, goal={goal}: "
                f"{reward_versions.tolist()}"
            )
        reward_version = int(reward_versions[0])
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
            part = observed_part.loc[observed_part["trajectory_complete"]].copy()
            incomplete_count = int(len(observed_part) - len(part))
            underexplored_stop_count = int(observed_part["underexplored_stop"].sum())
            print(
                f"  Q1 completion source={source} tier={tier} goal={goal} "
                f"switch={matched}: completed={len(part):,}/observed={len(observed_part):,}, "
                f"censored={incomplete_count:,}, "
                f"underexplored_STOP={underexplored_stop_count:,}",
                flush=True,
            )
            if part.empty:
                nan = float("nan")
                rows.append({
                    "resource_tier": int(tier),
                    "goal_id": int(goal),
                    "source": str(source),
                    "reward_version": reward_version,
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
                    "success_rate": nan,
                    "success_ci95_low": nan,
                    "success_ci95_high": nan,
                    "goal_progress_mean": nan,
                    "goal_progress_ci95_low": nan,
                    "goal_progress_ci95_high": nan,
                    "goal_quality_progress_mean": nan,
                    "goal_quality_progress_ci95_low": nan,
                    "goal_quality_progress_ci95_high": nan,
                    "best_goal_progress_mean": nan,
                    "best_goal_progress_ci95_low": nan,
                    "best_goal_progress_ci95_high": nan,
                    "mcts_reward_mean": nan,
                    "mcts_reward_ci95_low": nan,
                    "mcts_reward_ci95_high": nan,
                    "bg_spent_mean": nan,
                    "bg_spent_ci95_low": nan,
                    "bg_spent_ci95_high": nan,
                    "bl_spent_mean": nan,
                    "bl_spent_ci95_low": nan,
                    "bl_spent_ci95_high": nan,
                    "score_mean": nan,
                })
                continue

            achieved = part["goal_achieved"].to_numpy(dtype=float)
            bg = part["bg_spent"].to_numpy(dtype=float)
            bl = part["bl_spent"].to_numpy(dtype=float)
            score = part["biscuit_score"].to_numpy(dtype=float)
            goal_progress = part["goal_progress"].to_numpy(dtype=float)
            goal_quality_progress = part["goal_quality_progress"].to_numpy(dtype=float)
            best_goal_progress = part["best_goal_progress"].to_numpy(dtype=float)
            mcts_reward = part["mcts_reward"].to_numpy(dtype=float)

            success_rate = float(np.mean(achieved))
            sr_lo, sr_hi = proportion_ci(achieved)
            progress_lo, progress_hi = bootstrap_ci(goal_progress, n_boot, rng)
            quality_progress_lo, quality_progress_hi = bootstrap_ci(
                goal_quality_progress, n_boot, rng
            )
            best_progress_lo, best_progress_hi = bootstrap_ci(best_goal_progress, n_boot, rng)
            reward_lo, reward_hi = bootstrap_ci(mcts_reward, n_boot, rng)
            bg_lo, bg_hi = bootstrap_ci(bg, n_boot, rng)
            bl_lo, bl_hi = bootstrap_ci(bl, n_boot, rng)

            rows.append({
                "resource_tier": int(tier),
                "goal_id": int(goal),
                "source": str(source),
                "reward_version": reward_version,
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
                "completion_rate": len(part) / len(observed_part),
                "biscuit_pct": round(len(part) / len(all_group) * 100, 1),
                "success_count": int(np.sum(achieved)),
                "partial_progress_count": int(np.count_nonzero(
                    (goal_progress > 0.0) & (goal_progress < 1.0)
                )),
                "success_rate": success_rate,
                "success_ci95_low": sr_lo,
                "success_ci95_high": sr_hi,
                "goal_progress_mean": float(np.mean(goal_progress)),
                "goal_progress_ci95_low": max(0.0, progress_lo) if np.isfinite(progress_lo) else np.nan,
                "goal_progress_ci95_high": min(1.0, progress_hi) if np.isfinite(progress_hi) else np.nan,
                "goal_quality_progress_mean": (
                    float(np.nanmean(goal_quality_progress))
                    if np.isfinite(goal_quality_progress).any() else np.nan
                ),
                "goal_quality_progress_ci95_low": (
                    max(0.0, quality_progress_lo)
                    if np.isfinite(quality_progress_lo) else np.nan
                ),
                "goal_quality_progress_ci95_high": (
                    min(1.0, quality_progress_hi)
                    if np.isfinite(quality_progress_hi) else np.nan
                ),
                "best_goal_progress_mean": float(np.mean(best_goal_progress)),
                "best_goal_progress_ci95_low": max(0.0, best_progress_lo) if np.isfinite(best_progress_lo) else np.nan,
                "best_goal_progress_ci95_high": min(1.0, best_progress_hi) if np.isfinite(best_progress_hi) else np.nan,
                "mcts_reward_mean": float(np.mean(mcts_reward)),
                "mcts_reward_ci95_low": reward_lo,
                "mcts_reward_ci95_high": reward_hi,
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
                f"{int(a['biscuit_count'].iloc[0])}/"
                f"{int(a['observed_biscuit_count'].iloc[0])}"
                if not a.empty else "0/0"
            )
            b_text = (
                f"{int(b['biscuit_count'].iloc[0])}/"
                f"{int(b['observed_biscuit_count'].iloc[0])}"
                if not b.empty else "0/0"
            )
            print(
                f"source={source} tier={tier} goal={goal}: "
                f"완료 표본 부족 (switch_1={a_text}, switch_2={b_text})"
            )
            continue

        sr_a = float(a["success_rate"].iloc[0])
        sr_b = float(b["success_rate"].iloc[0])
        diff = sr_b - sr_a
        progress_a = float(a["goal_progress_mean"].iloc[0])
        progress_b = float(b["goal_progress_mean"].iloc[0])
        progress_diff = progress_b - progress_a
        if diff > 0.01:
            winner = "2매칭 전환 (성공률)"
        elif diff < -0.01:
            winner = "1매칭 전환 (성공률)"
        elif progress_diff > 0.01:
            winner = "2매칭 전환 (목표 진행도)"
        elif progress_diff < -0.01:
            winner = "1매칭 전환 (목표 진행도)"
        else:
            winner = "차이 작음"
        a_count = int(a["success_count"].iloc[0])
        b_count = int(b["success_count"].iloc[0])
        a_n = int(a["biscuit_count"].iloc[0])
        b_n = int(b["biscuit_count"].iloc[0])
        print(
            f"source={source} tier={tier} goal={goal}: "
            f"1매칭 완료 경로 달성률={sr_a * 100:.4f}% ({a_count:,}/{a_n:,}), "
            f"진행도={progress_a * 100:.2f}% "
            f"(완료 {int(a['biscuit_count'].iloc[0]):,}/{int(a['observed_biscuit_count'].iloc[0]):,}); "
            f"2매칭 완료 경로 달성률={sr_b * 100:.4f}% ({b_count:,}/{b_n:,}), "
            f"진행도={progress_b * 100:.2f}% "
            f"(완료 {int(b['biscuit_count'].iloc[0]):,}/{int(b['observed_biscuit_count'].iloc[0]):,}); "
            f"진행도 차이={progress_diff * 100:+.2f}%p → {winner}"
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
        print("실제 switch_1/switch_2 표본이 없어 Q1 요약 파일 생성을 건너뜁니다.")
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
