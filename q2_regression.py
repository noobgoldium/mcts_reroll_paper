#!/usr/bin/env python3
"""
Q2: 슬롯별 빛도우 리롤 중단(매칭 잠금) 점수와 Feynman 기준 비교.

분석 단위:
- C++ 기록의 slotN_match_event == 1인 행을 슬롯별 이벤트로 펼친다.
- slotN_match_action이 1~4이고 action == slot index + 1인 이벤트만
  빛도우 리롤로 해당 슬롯이 매칭된 이벤트로 인정한다.
- 일반도우(action 0)로 발생한 매칭은 별도 집계하고 Q2 곡선에서는 제외한다.
- x = slotN_match_x: 첫 빛도우 리롤 이후 누적 빛도우 소비량.
- n_remaining = bl_remaining_at_switch - x.
- 점수 정규화는 slot_contribution의 최대값(weight * 10)을 기준으로 한다.
  따라서 서로 다른 옵션 가중치의 슬롯을 0~1 척도로 비교할 수 있다.

해석 제한:
- 이벤트는 MCTS 전체 탐색의 모든 trajectory가 아니라 extract_records()가
  재생성한 대표 best-action 경로에서 관측된 슬롯 매칭 이벤트다.
- 곡선은 해당 대표 경로에서 목표 조건을 만족해 잠긴 슬롯의 경험적 점수다.
  모든 가능한 리롤의 최적 중단 경계나 인과 효과로 해석하지 않는다.
- Feynman 식은 n_remaining에 대응시킨 구조적 비교 기준이다.
  식당 선택 문제와 비스킷 리롤 문제가 동일하다는 뜻이 아니다.
"""
import argparse
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

from mcts_csv_schema import validate_header as validate_mcts_header
from goal_quality import goal_quality_from_frame

from analysis_io import write_analysis_csv, write_event_csv

SEED = 42
OPTION_WEIGHTS = np.asarray([1, 1, 1, 5, 1, 5, 5, 1, 1, 1, 5, 5], dtype=float)
IDENTITY = ["resource_tier", "goal_id", "biscuit_id", "rng_seed"]


def feynman_threshold(n):
    """t_n = sqrt(n) / (sqrt(n) + 1), n은 잔여 빛도우 수."""
    n = np.asarray(n, dtype=np.float64)
    root = np.sqrt(np.maximum(n, 0.0))
    return root / (root + 1.0)


def _required_columns():
    required = set(IDENTITY + ["bl_remaining_at_switch", "decision_step"])
    for slot in range(4):
        required.update({
            f"slot{slot}_opt_idx",
            f"slot{slot}_value",
            f"slot{slot}_tier",
            f"slot{slot}_matched",
            f"slot{slot}_match_event",
            f"slot{slot}_match_action",
            f"slot{slot}_match_x",
            f"slot{slot}_match_step",
            f"slot{slot}_match_score",
        })
    return required


def _extract_events(df, source_file, offset):
    """한 CSV 프레임에서 슬롯 매칭 이벤트를 벡터화로 추출한다.

    반환: (event DataFrame 리스트, 일반도우 이벤트 수, 무결성 위반 목록)
    """
    frames, general, invalid = [], 0, []
    sw_all = pd.to_numeric(df["bl_remaining_at_switch"], errors="coerce")
    for slot in range(4):
        ev = pd.to_numeric(df[f"slot{slot}_match_event"], errors="coerce").fillna(0) == 1
        if not ev.any():
            continue
        sub = df.loc[ev]
        num = lambda c: pd.to_numeric(sub[c], errors="coerce")
        action, matched = num(f"slot{slot}_match_action"), num(f"slot{slot}_matched")
        x, opt = num(f"slot{slot}_match_x"), num(f"slot{slot}_opt_idx")
        raw, sw = num(f"slot{slot}_match_score"), sw_all.loc[sub.index]
        rowid = sub.index.to_numpy() + offset

        nonnum = action.isna() | matched.isna() | x.isna() | opt.isna() | raw.isna() | sw.isna()
        is_general = (~nonnum) & (action == 0)
        general += int(is_general.sum())
        checks = [
            (nonnum, "non-numeric event field"),
            (~nonnum & ~is_general & ((action < 1) | (action > 4)), "unexpected action"),
            (~nonnum & ~is_general & (action >= 1) & (action <= 4) & (action != slot + 1),
             "action does not target slot"),
            (~nonnum & ~is_general & (action == slot + 1) & (matched != 1), "event row is not matched"),
            (~nonnum & ~is_general & (action == slot + 1) & ((x < 0) | (sw < 0) | (x > sw)),
             "invalid x / switch_remaining"),
            (~nonnum & ~is_general & (action == slot + 1) & ((opt < 0) | (opt >= len(OPTION_WEIGHTS))),
             "invalid opt_idx"),
            (~nonnum & ~is_general & (action == slot + 1) & ~np.isfinite(raw.to_numpy(dtype=float)),
             "non-finite match score"),
        ]
        bad = pd.Series(False, index=sub.index)
        for mask, why in checks:
            bad |= mask
            invalid += [(int(r), slot, why) for r in rowid[mask.to_numpy()]]
        good = ~bad & ~is_general
        if not good.any():
            continue
        g = sub.loc[good]
        gopt = opt.loc[good].astype(int).to_numpy()
        max_score = OPTION_WEIGHTS[gopt] * 10.0
        norm = raw.loc[good].to_numpy(dtype=float) / max_score
        oor = (norm < -1e-5) | (norm > 1.00001)
        invalid += [(int(r), slot, f"normalized score out of range={v}")
                    for r, v in zip(rowid[good.to_numpy()][oor], norm[oor])]
        keep = ~oor
        g, gopt, norm, max_score = g.loc[g.index[keep]], gopt[keep], norm[keep], max_score[keep]
        xs = x.loc[g.index].astype(int).to_numpy()
        n_rem = sw.loc[g.index].astype(int).to_numpy() - xs
        ev_df = g[IDENTITY].copy()
        ev_df["slot"] = slot
        ev_df["match_action"] = slot + 1
        ev_df["x_light_spent"] = xs
        ev_df["n_light_remaining"] = n_rem
        ev_df["feynman_reference"] = feynman_threshold(n_rem)
        ev_df["match_step"] = num(f"slot{slot}_match_step").loc[g.index].astype(int).to_numpy()
        ev_df["decision_step"] = pd.to_numeric(g["decision_step"]).astype(int).to_numpy()
        ev_df["opt_idx"] = gopt
        ev_df["slot_value"] = pd.to_numeric(g[f"slot{slot}_value"]).to_numpy(dtype=float)
        ev_df["slot_tier"] = pd.to_numeric(g[f"slot{slot}_tier"]).astype(int).to_numpy()
        ev_df["slot_match_score"] = raw.loc[g.index].to_numpy(dtype=float)
        ev_df["slot_score_max"] = max_score
        ev_df["slot_score_ratio"] = np.clip(norm, 0.0, 1.0)
        ev_df["goal_quality_progress"] = pd.to_numeric(
            g["goal_quality_progress"], errors="coerce"
        ).to_numpy(dtype=float)
        ev_df["source_row"] = g.index.to_numpy() + offset
        ev_df["source_file"] = source_file
        ev_df["difference"] = ev_df["slot_score_ratio"] - ev_df["feynman_reference"]
        frames.append(ev_df)
    return frames, general, invalid


def _default_sources(csv_dir):
    """일반(baseline) 데이터만 쓰는 기존 기본 동작 (하위 호환)."""
    return [(csv_dir, "biscuit_tier_*_goal_*_merged.csv", "general")]


def _legacy_fixed1_integrity_mask(frame):
    """Return rows belonging to episodes whose locked slots stayed immutable.

    Older fixed_1 files lack fixed_slot_policy_version, but still persist the
    fixed_slot_mask and all slot states. Validate the actual trajectory rather
    than discarding every legacy file or trusting its filename.
    """
    required = set(IDENTITY + ["decision_step", "fixed_slot_mask"])
    for slot in range(4):
        required.update({f"slot{slot}_opt_idx", f"slot{slot}_value"})
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"legacy fixed_1 integrity audit missing columns: {missing}")

    ordered = frame.sort_values(IDENTITY + ["decision_step"], kind="stable").copy()
    grouped = ordered.groupby(IDENTITY, sort=False, dropna=False)
    mask_first = grouped["fixed_slot_mask"].transform("first")
    valid = (
        pd.to_numeric(ordered["fixed_slot_mask"], errors="coerce").notna()
        & pd.to_numeric(ordered["fixed_slot_mask"], errors="coerce").eq(mask_first)
    )
    for slot in range(4):
        bit_locked = (pd.to_numeric(mask_first, errors="coerce").fillna(0).astype("int64")
                      & (1 << slot)).ne(0)
        initial_opt = grouped[f"slot{slot}_opt_idx"].transform("first")
        initial_value = grouped[f"slot{slot}_value"].transform("first")
        current_opt = pd.to_numeric(ordered[f"slot{slot}_opt_idx"], errors="coerce")
        current_value = pd.to_numeric(ordered[f"slot{slot}_value"], errors="coerce")
        same = current_opt.eq(initial_opt) & np.isclose(
            current_value.to_numpy(dtype=float),
            pd.to_numeric(initial_value, errors="coerce").to_numpy(dtype=float),
            rtol=0.0, atol=1e-5, equal_nan=False,
        )
        valid &= ~bit_locked | same

    episode_valid = valid.groupby(
        [ordered[column] for column in IDENTITY], sort=False, dropna=False
    ).transform("all")
    rejected = int(ordered.loc[~episode_valid, IDENTITY].drop_duplicates().shape[0])
    if rejected:
        print(
            f"  legacy fixed_1 무결성 실패 episode {rejected:,}건 제외",
            flush=True,
        )
    return episode_valid.reindex(frame.index, fill_value=False)


def load_slot_events(sources):
    """sources: [(csv_dir, filename_glob, source_label), ...].

    source_label 은 general/fixed_1/fixed_2 처럼 생성 실험을 구분하는 태그다.
    서로 다른 실험이 같은 (tier, goal, biscuit_id, rng_seed) 조합을 독립적으로
    재사용할 수 있으므로, episode_id에 source_label을 포함해 에피소드가
    실험 간에 잘못 합쳐지는 일을 막는다.
    """
    if isinstance(sources, str):
        sources = _default_sources(sources)

    expected = _required_columns()
    usecols = sorted(expected)
    frames, general_events, invalid_light_events, total_rows = [], 0, [], 0
    per_source_files = {}
    for csv_dir, pattern, source_label in sources:
        files = sorted(glob.glob(os.path.join(csv_dir, pattern)))
        if not files and source_label == "general":
            # chunk 단위 CSV (merged 전) fallback — general 소스에만 적용.
            files = sorted(glob.glob(os.path.join(csv_dir, "biscuit_tier_*.csv")))
        per_source_files[source_label] = 0
        # 파일(tier x goal) 단위로 이벤트만 추출한다: 전체 행을 메모리에 모으지 않는다.
        for path in files:
            header = pd.read_csv(path, nrows=0).columns.tolist()
            schema_kind = "general" if source_label == "general" else "fixed"
            legacy_fixed = (
                schema_kind == "fixed"
                and "fixed_slot_policy_version" not in header
            )
            validate_mcts_header(
                header, schema_kind, path,
                allow_legacy_fixed=legacy_fixed,
            )
            missing = sorted(expected - set(header))
            if missing:
                raise ValueError(
                    f"{path}: Q2 슬롯 이벤트 컬럼 누락: {missing}. "
                    "새 86열 엔진으로 CSV를 다시 생성해야 합니다."
                )
            file_usecols = usecols + (
                ["fixed_slot_policy_version"]
                if "fixed_slot_policy_version" in header else []
            ) + (
                ["fixed_slot_mask"]
                if legacy_fixed and source_label == "fixed_1" else []
            )
            frame = pd.read_csv(path, usecols=file_usecols)
            if "fixed_slot_policy_version" in frame.columns:
                versions = pd.to_numeric(
                    frame["fixed_slot_policy_version"], errors="coerce"
                )
                if versions.isna().any() or not versions.eq(1).all():
                    raise ValueError(
                        f"{path}: unsupported fixed_slot_policy_version values "
                        f"{sorted(versions.dropna().unique().tolist())}"
                    )
            if legacy_fixed and source_label == "fixed_1":
                keep = _legacy_fixed1_integrity_mask(frame)
                before = frame[IDENTITY].drop_duplicates().shape[0]
                frame = frame.loc[keep].copy()
                after = frame[IDENTITY].drop_duplicates().shape[0]
                print(
                    f"  legacy fixed_1 감사 통과 episode: {after:,}/{before:,}",
                    flush=True,
                )
                if frame.empty:
                    print(
                        f"  Q2 제외: {os.path.basename(path)}의 legacy fixed_1 "
                        "episode가 고정 슬롯 무결성 검사를 통과하지 못함",
                        flush=True,
                    )
                    continue
            # Reconstruct total goal quality once per saved state row, then
            # carry it into each Q2 slot-match event from that state.
            frame["goal_quality_progress"] = goal_quality_from_frame(frame)
            per_source_files[source_label] += 1
            fr, gen, bad = _extract_events(frame, os.path.basename(path), 0)
            for f in fr:
                f["source"] = source_label
            frames += fr
            general_events += gen
            invalid_light_events += [
                (f"{source_label}:{os.path.basename(path)}:{r}", s, w) for r, s, w in bad
            ]
            total_rows += len(frame)
            del frame

    if not any(per_source_files.values()):
        wanted = ", ".join(f"{d}/{p} ({lbl})" for d, p, lbl in sources)
        raise FileNotFoundError(f"CSV 없음: {wanted}")

    if invalid_light_events:
        preview = invalid_light_events[:10]
        raise ValueError(
            f"{len(invalid_light_events)}개의 빛도우 매칭 이벤트가 무결성 검사를 "
            f"통과하지 못했습니다. 처음 항목: {preview}"
        )

    events = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if events.empty:
        raise RuntimeError(
            "유효한 빛도우 슬롯 매칭 이벤트가 없습니다. "
            "일반도우 매칭은 제외되며, 새 표본을 생성해야 합니다."
        )

    events["episode_id"] = (
        events["source"].astype(str) + ":"
        + events["resource_tier"].astype(str) + ":"
        + events["goal_id"].astype(str) + ":"
        + events["biscuit_id"].astype(str) + ":"
        + events["rng_seed"].astype(str)
    )
    print(f"소스별 입력 CSV 수: {per_source_files}")
    print(f"원본 행: {total_rows:,}")
    print(f"일반도우 매칭 이벤트(곡선 제외): {general_events:,}")
    print(f"유효 빛도우 슬롯 이벤트: {len(events):,}")
    print(f"독립 biscuit episode: {events['episode_id'].nunique():,}")
    return events


def _bootstrap_ci(values, n_boot, rng):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan, np.nan
    if values.size < 2 or n_boot <= 0:
        return np.nan, np.nan
    draws = rng.integers(0, values.size, size=(n_boot, values.size))
    means = values[draws].mean(axis=1)
    return tuple(float(v) for v in np.quantile(means, [0.025, 0.975]))


def summarize_curve(events, group_columns, min_episodes, n_boot, seed):
    # 동일 episode가 같은 x/slot에 여러 이벤트를 제공해도 먼저 episode 평균으로
    # 축약하여 episode가 많은 쪽에 과도한 가중치가 실리지 않게 한다.
    episode_columns = group_columns + ["episode_id"]
    aggregations = {
        "slot_score_ratio": ("slot_score_ratio", "mean"),
        "n_light_remaining": ("n_light_remaining", "mean"),
        "feynman_reference": ("feynman_reference", "mean"),
        "difference": ("difference", "mean"),
        "event_count": ("slot_score_ratio", "size"),
    }
    if "goal_quality_progress" in events.columns:
        aggregations["goal_quality_progress"] = ("goal_quality_progress", "mean")
    per_episode = events.groupby(episode_columns, as_index=False).agg(**aggregations)

    rng = np.random.default_rng(seed)
    output = []
    for key, part in per_episode.groupby(group_columns, dropna=False, sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(group_columns, key))
        scores = part["slot_score_ratio"].to_numpy(dtype=float)
        refs = part["feynman_reference"].to_numpy(dtype=float)
        diffs = part["difference"].to_numpy(dtype=float)
        score_lo, score_hi = _bootstrap_ci(scores, n_boot, rng)
        diff_lo, diff_hi = _bootstrap_ci(diffs, n_boot, rng)
        if "goal_quality_progress" in part.columns:
            qualities = part["goal_quality_progress"].to_numpy(dtype=float)
            quality_lo, quality_hi = _bootstrap_ci(qualities, n_boot, rng)
            quality_summary = {
                "mean_goal_quality_progress": float(np.mean(qualities)),
                "goal_quality_ci95_low": quality_lo,
                "goal_quality_ci95_high": quality_hi,
            }
        else:
            quality_summary = {}
        row.update({
            "episodes": int(part["episode_id"].nunique()),
            "events": int(part["event_count"].sum()),
            "mean_slot_score_ratio": float(np.mean(scores)),
            "score_ci95_low": score_lo,
            "score_ci95_high": score_hi,
            "mean_feynman_reference": float(np.mean(refs)),
            "mean_difference_score_minus_feynman": float(np.mean(diffs)),
            "difference_ci95_low": diff_lo,
            "difference_ci95_high": diff_hi,
            **quality_summary,
            "meets_min_episodes": bool(part["episode_id"].nunique() >= min_episodes),
        })
        output.append(row)
    return pd.DataFrame(output)


def main():
    parser = argparse.ArgumentParser(
        description="86열 MCTS CSV의 슬롯별 빛도우 매칭 점수와 Feynman 기준 비교"
    )
    parser.add_argument("--csv-dir", default="merged")
    parser.add_argument(
        "--fixed-dir", default=None,
        help="fixed_1/fixed_2 CSV가 있는 디렉터리 (지정 시 일반 데이터와 함께 사용)",
    )
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--min-episodes-per-point", type=int, default=20)
    parser.add_argument("--output-prefix", default="q2")
    args = parser.parse_args()

    if args.bootstrap < 0:
        parser.error("--bootstrap은 0 이상이어야 합니다.")
    if args.min_episodes_per_point < 2:
        parser.error("--min-episodes-per-point는 2 이상이어야 합니다.")

    sources = _default_sources(args.csv_dir)
    if args.fixed_dir:
        sources = sources + [
            (args.fixed_dir, "fixed_1_tier_*_goal_*.csv", "fixed_1"),
            (args.fixed_dir, "fixed_2_tier_*_goal_*.csv", "fixed_2"),
        ]
    events = load_slot_events(sources)
    prefix = args.output_prefix
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)

    write_event_csv(
        events, f"{prefix}_slot_events.csv",
        sort_by=["source", "episode_id", "decision_step", "slot"],
    )

    # 전체 슬롯 통합 곡선과 슬롯별 곡선을 함께 생성한다.
    spent_all = summarize_curve(
        events, ["source", "resource_tier", "goal_id", "x_light_spent"],
        args.min_episodes_per_point, args.bootstrap, SEED
    )
    spent_by_slot = summarize_curve(
        events, ["source", "resource_tier", "goal_id", "slot", "x_light_spent"],
        args.min_episodes_per_point, args.bootstrap, SEED
    )
    remaining_all = summarize_curve(
        events, ["source", "resource_tier", "goal_id", "n_light_remaining"],
        args.min_episodes_per_point, args.bootstrap, SEED
    )
    remaining_by_slot = summarize_curve(
        events, ["source", "resource_tier", "goal_id", "slot", "n_light_remaining"],
        args.min_episodes_per_point, args.bootstrap, SEED
    )

    write_analysis_csv(spent_all, f"{prefix}_curve_by_spent.csv", "q2",
                       sort_by=["source", "goal_id", "resource_tier", "x_light_spent"])
    write_analysis_csv(spent_by_slot, f"{prefix}_curve_by_spent_and_slot.csv", "q2",
                       sort_by=["source", "goal_id", "resource_tier", "slot", "x_light_spent"])
    write_analysis_csv(remaining_all, f"{prefix}_curve_by_remaining.csv", "q2",
                       sort_by=["source", "goal_id", "resource_tier", "n_light_remaining"])
    write_analysis_csv(remaining_by_slot, f"{prefix}_curve_by_remaining_and_slot.csv", "q2",
                       sort_by=["source", "goal_id", "resource_tier", "slot", "n_light_remaining"])

    print("\n빛도우 소비량 x별 전체 슬롯 통합 곡선:")
    print(spent_all.to_string(index=False))
    print("\n잔여 빛도우 n별 전체 슬롯 통합 곡선:")
    print(remaining_all.to_string(index=False))
    print("\n저장 파일:")
    print(f"  {prefix}_slot_events.csv")
    print(f"  {prefix}_curve_by_spent.csv")
    print(f"  {prefix}_curve_by_spent_and_slot.csv")
    print(f"  {prefix}_curve_by_remaining.csv")
    print(f"  {prefix}_curve_by_remaining_and_slot.csv")
    print(
        "\n주의: meets_min_episodes=False인 점은 표본이 부족한 탐색적 결과이며 "
        "확정적인 곡선 해석에 사용하지 마십시오."
    )


if __name__ == "__main__":
    main()
