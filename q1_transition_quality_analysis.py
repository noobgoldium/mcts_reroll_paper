#!/usr/bin/env python3
"""Disk-bounded Q1 transition analysis for general, fixed_1, and fixed_2 trajectories.

Every biscuit with an observed transition (matched_at_switch >= 0) is included,
irrespective of goal achievement or trajectory completion. Up to ten CSV files
are downloaded concurrently, then processed one at a time; each processed file
is deleted immediately. Raw CSVs are read in chunks and reduced to compact
episode records. Episode metrics are immediately accumulated into graph-ready
group statistics; raw episode frames are discarded. All three sources are
pooled; q1_compare input is not used.

relative_goal_q is a post-hoc reward proxy at the last observed state:
    (2 * last_relative_goal_quality)^3 + (score_at_last_observed / 200) * 0.1
It is not an MCTS tree Q-value.
"""
from __future__ import annotations

import argparse
from array import array
from concurrent.futures import ThreadPoolExecutor
import fnmatch
import gc
import os
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from goal_quality import goal_quality_from_frame
from mcts_csv_schema import validate_header

REQUIRED = [
    "biscuit_id", "resource_tier", "goal_id", "decision_step",
    "matched_at_switch", "goal_achieved", "terminal_reason",
    "bg_spent", "bl_spent", "biscuit_score", "progress",
]
SLOT_COLUMNS = [
    name for slot in range(4)
    for name in (f"slot{slot}_opt_idx", f"slot{slot}_value")
]
CHUNK_ROWS = 250_000
MAX_DOWNLOAD_BATCH = 10
BOOT_MAX_N = 20_000
BOOT_BATCH = 100
SUMMARY_COLUMNS = [
    "analysis_schema_version", "source", "resource_tier", "goal_id",
    "matched_at_switch", "biscuit_count", "goal_achieved_count_diagnostic",
    "completed_count_diagnostic", "fixed_slot_integrity_violations_diagnostic",
    "last_relative_goal_quality_mean", "last_relative_goal_quality_ci95_low",
    "last_relative_goal_quality_ci95_high", "best_relative_goal_quality_mean",
    "best_relative_goal_quality_ci95_low", "best_relative_goal_quality_ci95_high",
    "relative_goal_q_mean", "relative_goal_q_ci95_low", "relative_goal_q_ci95_high",
    "bg_spent_mean", "bl_spent_mean",
]


def _fixed_chunk_integrity(frame: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Check mask stability and locked-slot values within a chunk."""
    grouped = frame.groupby("biscuit_id", sort=False)
    first_mask = grouped["fixed_slot_mask"].transform("first")
    ok = frame["fixed_slot_mask"].eq(first_mask)
    first_rows = grouped.head(1).set_index("biscuit_id")
    for slot in range(4):
        locked = (first_mask.astype("int64") & (1 << slot)).ne(0)
        first_opt = grouped[f"slot{slot}_opt_idx"].transform("first")
        first_value = grouped[f"slot{slot}_value"].transform("first")
        same = frame[f"slot{slot}_opt_idx"].eq(first_opt) & np.isclose(
            frame[f"slot{slot}_value"].to_numpy(dtype=float),
            first_value.to_numpy(dtype=float), rtol=0.0, atol=1e-5,
        )
        ok &= ~locked | same
    by_biscuit = ok.groupby(frame["biscuit_id"], sort=False).all()
    return by_biscuit, first_rows


def process_file_streaming(path, source: str) -> pd.DataFrame:
    """Reduce one raw trajectory CSV to compact per-biscuit records.

    A raw file is never loaded in full. Episode state is retained in a compact
    dictionary, so a biscuit spanning two CSV chunks is still handled correctly.
    The input may be a local path or a seekable text file object.
    """
    is_stream = hasattr(path, "read")
    display_name = getattr(path, "name", "<remote stream>") if is_stream else Path(path).name
    kind = "general" if source == "general" else "fixed"
    header = pd.read_csv(path, nrows=0).columns.tolist()
    if is_stream:
        path.seek(0)
    validate_header(
        header, kind, str(path),
        allow_legacy_fixed=(kind == "fixed" and "fixed_slot_policy_version" not in header),
    )
    missing = set(REQUIRED + SLOT_COLUMNS) - set(header)
    if missing:
        raise ValueError(f"{path}: required columns missing: {sorted(missing)}")
    if kind == "fixed" and "fixed_slot_mask" not in header:
        raise ValueError(f"{path}: fixed_slot_mask missing")

    columns = REQUIRED + SLOT_COLUMNS
    if kind == "fixed":
        columns.append("fixed_slot_mask")
    if "fixed_slot_policy_version" in header:
        columns.append("fixed_slot_policy_version")

    states: dict[int, dict] = {}
    reader = pd.read_csv(path, usecols=columns, chunksize=CHUNK_ROWS)
    for chunk_number, frame in enumerate(reader, 1):
        for column in columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if "fixed_slot_policy_version" in frame:
            versions = frame["fixed_slot_policy_version"].dropna().unique()
            if frame["fixed_slot_policy_version"].isna().any() or not np.isin(versions, [1]).all():
                raise ValueError(f"{path}: unsupported fixed_slot_policy_version")

        frame = frame.dropna(subset=REQUIRED + SLOT_COLUMNS).copy()
        if frame.empty:
            continue
        frame.sort_values(["biscuit_id", "decision_step"], kind="stable", inplace=True)
        frame["goal_quality"] = goal_quality_from_frame(frame)

        chunk_integrity = None
        chunk_first = None
        if kind == "fixed":
            chunk_integrity, chunk_first = _fixed_chunk_integrity(frame)
        grouped = frame.groupby("biscuit_id", sort=False)
        first_rows = grouped.head(1).set_index("biscuit_id")
        last_rows = grouped.tail(1).set_index("biscuit_id")
        best_indices = grouped["goal_quality"].idxmax()
        best_rows = frame.loc[best_indices].set_index("biscuit_id")

        for biscuit_id in first_rows.index:
            bid = int(biscuit_id)
            first = first_rows.loc[biscuit_id]
            last = last_rows.loc[biscuit_id]
            best = best_rows.loc[biscuit_id]
            local_ok = True
            if kind == "fixed":
                local_ok = bool(chunk_integrity.loc[biscuit_id])

            current = states.get(bid)
            if current is None:
                current = {
                    "biscuit_id": bid,
                    "resource_tier": int(first["resource_tier"]),
                    "goal_id": int(first["goal_id"]),
                    "matched_at_switch": int(last["matched_at_switch"]),
                    "goal_achieved": float(last["goal_achieved"]),
                    "terminal_reason": int(last["terminal_reason"]),
                    "bg_spent": float(last["bg_spent"]),
                    "bl_spent": float(last["bl_spent"]),
                    "progress": float(last["progress"]),
                    "last_relative_goal_quality": float(last["goal_quality"]),
                    "score_at_last_observed": float(last["biscuit_score"]),
                    "last_step": float(last["decision_step"]),
                    "best_relative_goal_quality": float(best["goal_quality"]),
                    "score_at_best_quality": float(best["biscuit_score"]),
                    "best_quality_step": float(best["decision_step"]),
                    "fixed_slot_integrity": local_ok,
                }
                if kind == "fixed":
                    current["initial_fixed_slot_mask"] = int(first["fixed_slot_mask"])
                    for slot in range(4):
                        current[f"initial_opt{slot}"] = int(first[f"slot{slot}_opt_idx"])
                        current[f"initial_value{slot}"] = float(first[f"slot{slot}_value"])
                states[bid] = current
                continue

            if kind == "fixed":
                initial_mask = current["initial_fixed_slot_mask"]
                chunk_first_row = chunk_first.loc[biscuit_id]
                cross_chunk_ok = int(chunk_first_row["fixed_slot_mask"]) == initial_mask
                for slot in range(4):
                    if initial_mask & (1 << slot):
                        cross_chunk_ok &= (
                            int(chunk_first_row[f"slot{slot}_opt_idx"]) == current[f"initial_opt{slot}"]
                            and abs(float(chunk_first_row[f"slot{slot}_value"]) - current[f"initial_value{slot}"]) <= 1e-5
                        )
                current["fixed_slot_integrity"] = (
                    current["fixed_slot_integrity"] and local_ok and bool(cross_chunk_ok)
                )

            if float(last["decision_step"]) > current["last_step"]:
                current.update({
                    "matched_at_switch": int(last["matched_at_switch"]),
                    "goal_achieved": float(last["goal_achieved"]),
                    "terminal_reason": int(last["terminal_reason"]),
                    "bg_spent": float(last["bg_spent"]),
                    "bl_spent": float(last["bl_spent"]),
                    "progress": float(last["progress"]),
                    "last_relative_goal_quality": float(last["goal_quality"]),
                    "score_at_last_observed": float(last["biscuit_score"]),
                    "last_step": float(last["decision_step"]),
                })
            if float(best["goal_quality"]) > current["best_relative_goal_quality"]:
                current.update({
                    "best_relative_goal_quality": float(best["goal_quality"]),
                    "score_at_best_quality": float(best["biscuit_score"]),
                    "best_quality_step": float(best["decision_step"]),
                })

        print(
            f"    chunk {chunk_number}: rows={len(frame):,}, "
            f"episodes_seen={len(states):,}",
            flush=True,
        )
        del frame, grouped, first_rows, last_rows, best_rows
        gc.collect()

    if not states:
        return pd.DataFrame()
    episodes = pd.DataFrame.from_records(list(states.values()))
    episodes["source"] = source
    episodes["relative_goal_q"] = (
        np.power(2.0 * episodes["last_relative_goal_quality"].clip(0.0, 1.0), 3.0)
        + (episodes["score_at_last_observed"] / 200.0) * 0.1
    )
    episodes["trajectory_complete"] = episodes["terminal_reason"].isin([1, 2])
    episodes["transition_observed"] = episodes["matched_at_switch"].ge(0)
    episodes = episodes.loc[episodes["transition_observed"]].copy()
    print(
        f"  {display_name}: observed transitions={len(episodes):,}; "
        f"no-transition excluded={len(states) - len(episodes):,}",
        flush=True,
    )
    return episodes


def bootstrap_mean(values: np.ndarray, n_boot: int, rng: np.random.Generator):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x) or len(x) == 1 or n_boot <= 0:
        return np.nan, np.nan
    mean = float(x.mean())
    if len(x) > BOOT_MAX_N:
        # The same large-sample normal approximation used by the prior Q1 analysis.
        half = 1.959963984540054 * float(x.std(ddof=1)) / np.sqrt(len(x))
        return mean - half, mean + half
    means = []
    remaining = n_boot
    while remaining:
        batch = min(BOOT_BATCH, remaining)
        indices = rng.integers(0, len(x), size=(batch, len(x)))
        means.append(x[indices].mean(axis=1))
        remaining -= batch
    low, high = np.quantile(np.concatenate(means), [0.025, 0.975])
    return float(low), float(high)


class OnlineMean:
    """Mergeable mean/variance with a bounded bootstrap sample buffer."""

    def __init__(self):
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.samples = array("d")

    def update(self, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=np.float64)
        values = values[np.isfinite(values)]
        if values.size == 0:
            return

        batch_count = int(values.size)
        batch_mean = float(values.mean())
        batch_m2 = float(np.square(values - batch_mean).sum())
        if self.count == 0:
            self.count = batch_count
            self.mean = batch_mean
            self.m2 = batch_m2
        else:
            combined_count = self.count + batch_count
            delta = batch_mean - self.mean
            self.m2 += (
                batch_m2
                + delta * delta * self.count * batch_count / combined_count
            )
            self.mean += delta * batch_count / combined_count
            self.count = combined_count

        if self.samples is not None:
            if self.count <= BOOT_MAX_N:
                self.samples.extend(float(value) for value in values)
            else:
                # Once the group is large, keep exact moments but release
                # individual values; the prior analysis also used a normal CI.
                self.samples = None

    def confidence_interval(self, n_boot: int, rng: np.random.Generator):
        if self.count < 2:
            return np.nan, np.nan
        if self.samples is not None:
            values = np.frombuffer(self.samples, dtype=np.float64)
            return bootstrap_mean(values, n_boot, rng)
        variance = self.m2 / (self.count - 1)
        half_width = 1.959963984540054 * np.sqrt(variance / self.count)
        return float(self.mean - half_width), float(self.mean + half_width)


class TransitionAccumulator:
    """Accumulate per-file episode values directly into graph-ready groups."""

    def __init__(self):
        self.groups: dict[tuple, dict] = {}

    def update(self, episodes: pd.DataFrame) -> None:
        if episodes.empty:
            return
        observed = episodes.loc[episodes["matched_at_switch"].ge(0)]
        # Pool general, fixed_1, and fixed_2 observations; source is not a grouping dimension.
        group_columns = ["resource_tier", "goal_id", "matched_at_switch"]
        for key, part in observed.groupby(group_columns, sort=True):
            key = (int(key[0]), int(key[1]), int(key[2]))
            state = self.groups.setdefault(key, {
                "count": 0,
                "goal_achieved_count": 0,
                "completed_count": 0,
                "fixed_slot_integrity_violations": 0,
                "bg_spent_sum": 0.0,
                "bl_spent_sum": 0.0,
                "last_quality": OnlineMean(),
                "best_quality": OnlineMean(),
                "relative_q": OnlineMean(),
            })
            state["count"] += int(len(part))
            state["goal_achieved_count"] += int(
                pd.to_numeric(part["goal_achieved"], errors="coerce")
                .fillna(0).sum()
            )
            state["completed_count"] += int(part["trajectory_complete"].sum())
            state["fixed_slot_integrity_violations"] += int(
                (~part["fixed_slot_integrity"].astype(bool)).sum()
            )
            state["bg_spent_sum"] += float(part["bg_spent"].sum())
            state["bl_spent_sum"] += float(part["bl_spent"].sum())
            state["last_quality"].update(
                part["last_relative_goal_quality"].to_numpy(dtype=float)
            )
            state["best_quality"].update(
                part["best_relative_goal_quality"].to_numpy(dtype=float)
            )
            state["relative_q"].update(
                part["relative_goal_q"].to_numpy(dtype=float)
            )

    def to_frame(self, n_boot: int, seed: int) -> pd.DataFrame:
        if not self.groups:
            return pd.DataFrame(columns=SUMMARY_COLUMNS)
        rng = np.random.default_rng(seed)
        rows = []
        for (tier, goal, matched), state in sorted(self.groups.items()):
            last = state["last_quality"]
            best = state["best_quality"]
            relative_q = state["relative_q"]
            last_low, last_high = last.confidence_interval(n_boot, rng)
            best_low, best_high = best.confidence_interval(n_boot, rng)
            q_low, q_high = relative_q.confidence_interval(n_boot, rng)
            count = state["count"]
            rows.append({
                "analysis_schema_version": 1,
                "source": "combined",
                "resource_tier": tier,
                "goal_id": goal,
                "matched_at_switch": matched,
                "biscuit_count": count,
                "goal_achieved_count_diagnostic": state["goal_achieved_count"],
                "completed_count_diagnostic": state["completed_count"],
                "fixed_slot_integrity_violations_diagnostic":
                    state["fixed_slot_integrity_violations"],
                "last_relative_goal_quality_mean": last.mean,
                "last_relative_goal_quality_ci95_low": last_low,
                "last_relative_goal_quality_ci95_high": last_high,
                "best_relative_goal_quality_mean": best.mean,
                "best_relative_goal_quality_ci95_low": best_low,
                "best_relative_goal_quality_ci95_high": best_high,
                "relative_goal_q_mean": relative_q.mean,
                "relative_goal_q_ci95_low": q_low,
                "relative_goal_q_ci95_high": q_high,
                "bg_spent_mean": state["bg_spent_sum"] / count,
                "bl_spent_mean": state["bl_spent_sum"] / count,
            })
            print(
                f"combined tier={tier} goal={goal} switch_matched={matched}: "
                f"n={count:,}, quality={last.mean:.4f}, "
                f"relative_Q={relative_q.mean:.4f}, "
                f"completed={state['completed_count']:,}",
                flush=True,
            )
        return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def summarize(episodes: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """Compatibility helper for tests or callers with one in-memory episode frame."""
    accumulator = TransitionAccumulator()
    accumulator.update(episodes)
    return accumulator.to_frame(n_boot, seed)


def _plot_metric(summary: pd.DataFrame, mean_col: str, low_col: str, high_col: str,
                 ylabel: str, title: str, output_path: Path):
    """Render pooled Q1 observations as tier-grouped bars; no source split."""
    fig, axes = plt.subplots(2, 5, figsize=(17, 7), squeeze=False, constrained_layout=True)
    tiers = sorted(int(value) for value in summary["resource_tier"].dropna().unique())
    switch_counts = sorted(int(value) for value in summary["matched_at_switch"].dropna().unique())
    n_tiers = max(1, len(tiers))
    total_width = 0.82
    bar_width = total_width / n_tiers
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for goal in range(10):
        ax = axes.flat[goal]
        goal_rows = summary.loc[summary["goal_id"] == goal]
        for switch_count in switch_counts:
            for tier_index, tier in enumerate(tiers):
                part = goal_rows.loc[
                    (goal_rows["resource_tier"] == tier)
                    & (goal_rows["matched_at_switch"] == switch_count)
                ]
                if part.empty:
                    continue
                row = part.iloc[0]
                y = float(row[mean_col])
                low = float(row[low_col])
                high = float(row[high_col])
                lower_error = max(0.0, y - low) if np.isfinite(low) else 0.0
                upper_error = max(0.0, high - y) if np.isfinite(high) else 0.0
                x = (float(switch_count) - total_width / 2
                     + (tier_index + 0.5) * bar_width)
                ax.bar(
                    x, y, width=bar_width * 0.92,
                    color=palette[tier_index % len(palette)],
                    edgecolor="black", linewidth=0.25,
                    label=f"Tier {tier}" if goal == 0 and switch_count == switch_counts[0] else None,
                    yerr=np.array([[lower_error], [upper_error]]),
                    capsize=1.5, error_kw={"elinewidth": 0.7},
                )
        ax.set_title(f"Goal {goal}")
        ax.set_xlabel("Matched slots at observed transition")
        ax.set_ylabel(ylabel)
        ax.set_xticks(switch_counts)
        ax.set_xlim(min(switch_counts, default=0) - 0.6, max(switch_counts, default=4) + 0.6)
        if mean_col in ("last_relative_goal_quality_mean", "best_relative_goal_quality_mean"):
            ax.set_ylim(0, 1.02)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)

    handles, labels = [], []
    for ax in axes.flat:
        current_handles, current_labels = ax.get_legend_handles_labels()
        for handle, label in zip(current_handles, current_labels):
            if label and label not in labels:
                handles.append(handle)
                labels.append(label)
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8,
                   bbox_to_anchor=(0.5, -0.025))
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot: {output_path}", flush=True)


def plot_summary(summary_path: str | Path):
    path = Path(summary_path)
    summary = pd.read_csv(path)
    output_dir = path.parent
    _plot_metric(
        summary, "last_relative_goal_quality_mean",
        "last_relative_goal_quality_ci95_low", "last_relative_goal_quality_ci95_high",
        "Relative goal quality (0–1)", "Q1 — Last observed relative goal quality",
        output_dir / "q1_relative_goal_quality.png",
    )
    _plot_metric(
        summary, "relative_goal_q_mean", "relative_goal_q_ci95_low",
        "relative_goal_q_ci95_high", "Recalculated relative-goal Q proxy",
        "Q1 — Recalculated Q from relative goal quality",
        output_dir / "q1_recalculated_q.png",
    )


def _local_files(directory: str, pattern: str) -> list[Path]:
    return sorted(Path(directory).glob(pattern))


def run_local(args) -> pd.DataFrame:
    specs = [
        (args.general_dir, "biscuit_tier_*_goal_*_merged.csv", "general"),
        (args.fixed1_dir, "fixed_1_tier_*_goal_*.csv", "fixed_1"),
    ]
    if args.include_fixed2:
        specs.append((args.fixed2_dir, "fixed_2_tier_*_goal_*.csv", "fixed_2"))
    accumulator = TransitionAccumulator()
    for directory, pattern, source in specs:
        paths = _local_files(directory, pattern)
        print(f"{source}: {len(paths)} input CSV(s)", flush=True)
        for index, path in enumerate(paths, 1):
            print(f"  [{index}/{len(paths)}] processing {path}", flush=True)
            part = process_file_streaming(path, source)
            accumulator.update(part)
            del part
            gc.collect()
    return accumulator.to_frame(args.bootstrap, args.seed)


def _huggingface_source_patterns(tier: int, include_fixed2: bool) -> list[tuple[str, str]]:
    """Return the selected trajectory sources for one tier."""
    patterns = [
        (f"merged_v3/general/biscuit_tier_{tier}_goal_*_merged.csv", "general"),
        (f"merged_v3/fixed/fixed_1_tier_{tier}_goal_*.csv", "fixed_1"),
    ]
    if include_fixed2:
        patterns.append((f"merged_v3/fixed/fixed_2_tier_{tier}_goal_*.csv", "fixed_2"))
    return patterns


def run_huggingface(args) -> pd.DataFrame:
    from huggingface_hub import HfApi, HfFileSystem, hf_hub_download

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    all_files = api.list_repo_files(args.repo_id, repo_type="dataset")
    tier = int(args.tier)
    patterns = _huggingface_source_patterns(tier, args.include_fixed2)
    matches = []
    for pattern, source in patterns:
        for filename in sorted(all_files):
            if fnmatch.fnmatch(filename, pattern):
                matches.append((filename, source))
    if not matches:
        print(
            f"No selected merged_v3 source files found for tier {tier}; "
            "writing an empty tier summary.",
            flush=True,
        )
        return pd.DataFrame(columns=SUMMARY_COLUMNS)

    # Resolve remote file sizes before deciding between bounded local download
    # and direct remote streaming.
    infos = api.get_paths_info(
        args.repo_id, paths=[filename for filename, _ in matches], repo_type="dataset"
    )
    info_by_path = {
        getattr(info, "path", ""): int(getattr(info, "size", 0) or 0)
        for info in infos
    }
    missing_sizes = [filename for filename, _ in matches if info_by_path.get(filename, 0) <= 0]
    if missing_sizes:
        raise RuntimeError(
            "Disk preflight cannot determine the sizes of these files; "
            f"refusing to download without a size check: {missing_sizes[:5]}"
        )

    accumulator = TransitionAccumulator()
    reserve_bytes = int(args.disk_reserve_gb * (1024 ** 3))
    stage_root = Path(args.staging_dir)
    stage_root.mkdir(parents=True, exist_ok=True)

    cursor = 0
    batch_number = 0
    while cursor < len(matches):
        free = shutil.disk_usage(stage_root).free
        if free < reserve_bytes:
            raise OSError(
                f"Disk reserve reached before batch starting at file {cursor + 1}: "
                f"{free / (1024**3):.2f} GiB free; "
                f"reserve={args.disk_reserve_gb:.2f} GiB."
            )

        # Choose the largest next batch (up to ten files) that fits the
        # conservative aggregate disk preflight. If even one file does not
        # fit, process that file through remote streaming instead.
        batch = matches[cursor:cursor + MAX_DOWNLOAD_BATCH]
        while batch:
            batch_bytes = sum(info_by_path[name] for name, _ in batch)
            required = reserve_bytes + int(batch_bytes * args.disk_safety_factor)
            if free >= required:
                break
            batch = batch[:-1]

        if not batch:
            filename, source = matches[cursor]
            size = info_by_path[filename]
            print(
                f"[{cursor + 1}/{len(matches)}] {filename} "
                f"(remote={size / (1024**3):.2f} GiB, free={free / (1024**3):.2f} GiB); "
                "single-file preflight failed, using remote stream",
                flush=True,
            )
            fs = HfFileSystem(token=token, block_size=8 * 1024 * 1024)
            remote_path = f"datasets/{args.repo_id}/{filename}"
            with fs.open(remote_path, "r") as remote_file:
                part = process_file_streaming(remote_file, source)
                accumulator.update(part)
                del part
            gc.collect()
            remaining = shutil.disk_usage(stage_root).free
            print(
                f"  remote stream complete; free disk={remaining / (1024**3):.2f} GiB",
                flush=True,
            )
            cursor += 1
            continue

        batch_number += 1
        batch_start = cursor + 1
        batch_end = cursor + len(batch)
        batch_bytes = sum(info_by_path[name] for name, _ in batch)
        print(
            f"Batch {batch_number}: files {batch_start}-{batch_end}/{len(matches)}, "
            f"downloading {len(batch)} file(s) concurrently "
            f"(total={batch_bytes / (1024**3):.2f} GiB, "
            f"free={free / (1024**3):.2f} GiB)",
            flush=True,
        )

        batch_dirs = []
        for offset in range(len(batch)):
            one_file_dir = stage_root / (
                f"batch_{batch_number:03d}_file_{cursor + offset + 1:03d}"
            )
            if one_file_dir.exists():
                shutil.rmtree(one_file_dir)
            one_file_dir.mkdir(parents=True)
            batch_dirs.append(one_file_dir)

        try:
            # Each download has an isolated local_dir to avoid cache/path races.
            # Download completion order does not affect analysis order.
            with ThreadPoolExecutor(max_workers=len(batch)) as executor:
                futures = [
                    executor.submit(
                        hf_hub_download,
                        repo_id=args.repo_id,
                        repo_type="dataset",
                        filename=filename,
                        token=token,
                        local_dir=str(batch_dirs[offset]),
                    )
                    for offset, (filename, _source) in enumerate(batch)
                ]
                local_paths = [Path(future.result()) for future in futures]

            free_after_download = shutil.disk_usage(stage_root).free
            if free_after_download < reserve_bytes:
                raise OSError(
                    f"Free disk fell below the {args.disk_reserve_gb:.2f} GiB "
                    f"reserve after downloading batch {batch_number}; "
                    "cleaning staging and aborting."
                )

            # Analyze sequentially, deleting each raw file as soon as its
            # compact statistics have been incorporated into the accumulator.
            for offset, ((filename, source), local_path) in enumerate(zip(batch, local_paths)):
                print(
                    f"  batch {batch_number} analysis "
                    f"{offset + 1}/{len(batch)}: {filename}",
                    flush=True,
                )
                part = process_file_streaming(local_path, source)
                accumulator.update(part)
                del part
                shutil.rmtree(batch_dirs[offset], ignore_errors=True)
                gc.collect()

                remaining = shutil.disk_usage(stage_root).free
                print(
                    f"    file staging cleaned; free disk={remaining / (1024**3):.2f} GiB",
                    flush=True,
                )
                if remaining < reserve_bytes:
                    raise OSError(
                        f"Free disk fell below the {args.disk_reserve_gb:.2f} GiB "
                        f"reserve while processing batch {batch_number}; aborting."
                    )
        finally:
            # Also remove partial downloads if any parallel transfer or analysis fails.
            for one_file_dir in batch_dirs:
                if one_file_dir.exists():
                    shutil.rmtree(one_file_dir, ignore_errors=True)
            gc.collect()

        cursor += len(batch)

    return accumulator.to_frame(args.bootstrap, args.seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default=None, help="Hugging Face dataset repository")
    parser.add_argument("--tier", type=int, choices=range(5))
    parser.add_argument("--general-dir", default="merged")
    parser.add_argument("--fixed1-dir", default="fixed_1")
    parser.add_argument("--fixed2-dir", default="fixed_2")
    parser.add_argument(
        "--include-fixed2", choices=("true", "false"), default="true",
        help="Whether to include fixed_2 trajectories in the pooled Q1 analysis",
    )
    parser.add_argument("--staging-dir", default="raw_staging")
    parser.add_argument("--disk-reserve-gb", type=float, default=2.0)
    parser.add_argument("--disk-safety-factor", type=float, default=1.20)
    parser.add_argument("--output", default="out/q1_transition_quality.csv")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plot-summary", default=None)
    parser.add_argument("--no-plots", action="store_true",
                        help="Write the summary only; render plots after tier summaries are combined")
    args = parser.parse_args()
    args.include_fixed2 = args.include_fixed2 == "true"

    if args.plot_summary:
        plot_summary(args.plot_summary)
        return
    if args.disk_reserve_gb < 0 or args.disk_safety_factor < 1:
        parser.error("disk reserve must be non-negative and safety factor >= 1")
    if args.repo_id:
        if args.tier is None:
            parser.error("--tier is required with --repo-id")
        summary = run_huggingface(args)
    else:
        summary = run_local(args)
    if summary.empty:
        print(
            "No observed transition samples in this tier; writing an empty tier summary.",
            flush=True,
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output, index=False, float_format="%.10g", lineterminator="\n")
    if not args.no_plots and not summary.empty:
        _plot_metric(
            summary, "last_relative_goal_quality_mean",
            "last_relative_goal_quality_ci95_low", "last_relative_goal_quality_ci95_high",
            "Relative goal quality (0–1)", "Q1 — Last observed relative goal quality",
            output.parent / "q1_relative_goal_quality.png",
        )
        _plot_metric(
            summary, "relative_goal_q_mean", "relative_goal_q_ci95_low",
            "relative_goal_q_ci95_high", "Recalculated relative-goal Q proxy",
            "Q1 — Recalculated Q from relative goal quality",
            output.parent / "q1_recalculated_q.png",
        )
    print(f"Summary saved: {output}", flush=True)
    print("All observed transitions included regardless of achievement/completion.", flush=True)
    selected_sources = "general, fixed_1" + (", fixed_2" if args.include_fixed2 else "")
    print(f"{selected_sources} are pooled; q1_compare is not loaded.", flush=True)
    print("Interpretation: conditional observational comparison, not a randomized causal effect.", flush=True)


if __name__ == "__main__":
    main()
