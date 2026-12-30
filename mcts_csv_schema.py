#!/usr/bin/env python3
"""Canonical raw CSV contracts for MCTS merged_v3 datasets.

Raw schema v3 corresponds to mcts_engine.cpp and mcts_fixed_slots.cpp after the
one-way light-session state was added. The Q1 paired comparison has a separate
contract because it is not a decision-state trajectory CSV.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Iterable

RAW_SCHEMA_VERSION = 3
Q1_COMPARE_SCHEMA_VERSION = 1

STATE_COLUMNS = [
    *[f"tier_{i}" for i in range(5)],
    "progress", "budget_g", "budget_l",
    *[f"opt{i}_tier" for i in range(12)],
]
DECISION_COLUMNS = [
    "best_action", "best_q", "q_general", "q_light_avg",
    "goal_id", "resource_tier", "biscuit_id",
    "matched_at_switch", "bl_remaining_at_switch", "light_session_active",
    "q_stop", "q_continue", "biscuit_score", "matched_count", "goal_achieved",
    "bg_spent", "bl_spent", "decision_step", "terminal_reason", "rng_seed",
]
FIXED_COLUMNS = ["fixed_slot_mask", "fixed_slot_policy_version"]
STATE_STAT_COLUMNS = [
    "state_samples", "state_progress_mean", "state_matched_mean",
    "state_bg_mean", "state_bl_mean", "state_score_mean",
    "state_matched_min", "state_matched_max",
    "q_stop_visits", "q_continue_visits", "q_continue_action",
]
SLOT_COLUMNS = [
    f"slot{s}_{field}"
    for s in range(4)
    for field in (
        "opt_idx", "value", "tier", "matched", "match_event",
        "match_action", "match_x", "match_step", "match_score",
    )
]
ACTION_STAT_COLUMNS = [
    "q_light_0", "q_light_1", "q_light_2", "q_light_3",
    "visits_general", "visits_light_0", "visits_light_1",
    "visits_light_2", "visits_light_3", "visits_stop", "legal_mask",
]
# Continuous goal-achievement diagnostic the engine appends after legal_mask.
# Mirrors goal_quality.compute_goal_quality(); see that module's docstring.
GOAL_QUALITY_COLUMN = "goal_quality_progress"

GENERAL_HEADER = (
    STATE_COLUMNS + DECISION_COLUMNS + STATE_STAT_COLUMNS + SLOT_COLUMNS +
    ACTION_STAT_COLUMNS + [GOAL_QUALITY_COLUMN]
)
FIXED_HEADER = (
    STATE_COLUMNS + DECISION_COLUMNS + FIXED_COLUMNS +
    STATE_STAT_COLUMNS + SLOT_COLUMNS + ACTION_STAT_COLUMNS + [GOAL_QUALITY_COLUMN]
)
# The historical legacy-fixed header predates both fixed_slot_policy_version
# and goal_quality_progress; a legacy header that already has
# fixed_slot_policy_version but predates goal_quality_progress is also valid
# (and is not "legacy" in the allow_legacy_fixed sense -- see below).
LEGACY_FIXED_HEADER = [
    column for column in FIXED_HEADER
    if column not in ("fixed_slot_policy_version", GOAL_QUALITY_COLUMN)
]
_LEGACY_FIXED_HEADER_WITH_POLICY_VERSION = [
    column for column in FIXED_HEADER if column != GOAL_QUALITY_COLUMN
]
# Missing only fixed_slot_policy_version (already has goal_quality_progress):
# a CSV from an engine build with the quality column but not yet the version
# tag opt-in. Still "legacy" in the fixed_slot_policy_version sense.
_LEGACY_FIXED_HEADER_WITH_QUALITY = [
    column for column in FIXED_HEADER if column != "fixed_slot_policy_version"
]

# goal_quality_progress is purely additive and opt-in at the data level: CSVs
# written before the engine computed it simply omit the trailing column.
# Accept those automatically (no allow_legacy_fixed-style flag needed), since
# nothing else about the row's meaning changes without it.
_HEADER_WITHOUT_GOAL_QUALITY = {
    "general": [c for c in GENERAL_HEADER if c != GOAL_QUALITY_COLUMN],
    "fixed": _LEGACY_FIXED_HEADER_WITH_POLICY_VERSION,
}

Q1_COMPARE_HEADER = [
    "goal_id", "resource_tier", "biscuit_id", "initial_seed", "policy_seed",
    "policy", "initial_matched", "switch_threshold", "switch_matched",
    "switch_bl_remaining", "switch_reason", "goal_achieved", "terminal_reason",
    "bg_initial", "bl_initial", "bg_spent", "bl_spent",
    "bg_remaining", "bl_remaining", "reroll_steps", "initial_score", "final_score",
    *[
        name
        for prefix in ("initial", "final")
        for slot in range(4)
        for name in (f"{prefix}_opt{slot}", f"{prefix}_val{slot}")
    ],
]


def expected_header(kind: str) -> list[str]:
    if kind == "general":
        return GENERAL_HEADER.copy()
    if kind == "fixed":
        return FIXED_HEADER.copy()
    if kind == "q1_compare":
        return Q1_COMPARE_HEADER.copy()
    raise ValueError(f"unknown merged_v3 kind: {kind}")


def validate_header(
    header: Iterable[str],
    kind: str,
    source: str = "<header>",
    allow_legacy_fixed: bool = False,
) -> list[str]:
    actual = list(header)
    expected = expected_header(kind)
    if len(actual) != len(set(actual)):
        duplicates = sorted({name for name in actual if actual.count(name) > 1})
        raise ValueError(f"{source}: duplicate CSV header names: {duplicates}")
    if kind == "fixed" and allow_legacy_fixed and actual in (
        LEGACY_FIXED_HEADER, _LEGACY_FIXED_HEADER_WITH_QUALITY,
    ):
        return actual
    if kind in _HEADER_WITHOUT_GOAL_QUALITY and actual == _HEADER_WITHOUT_GOAL_QUALITY[kind]:
        return actual
    if actual != expected:
        missing = [name for name in expected if name not in actual]
        extra = [name for name in actual if name not in expected]
        mismatch_index = next(
            (i for i, (a, e) in enumerate(zip(actual, expected)) if a != e),
            min(len(actual), len(expected)),
        )
        expected_at = expected[mismatch_index] if mismatch_index < len(expected) else "<end>"
        actual_at = actual[mismatch_index] if mismatch_index < len(actual) else "<end>"
        raise ValueError(
            f"{source}: merged_v3 {kind} header mismatch "
            f"(actual={len(actual)} columns, expected={len(expected)}; "
            f"first mismatch at {mismatch_index}: actual={actual_at!r}, expected={expected_at!r}; "
            f"missing={missing}, extra={extra})"
        )
    return actual


def validate_csv_file(
    path: str | Path,
    kind: str,
    check_rows: bool = False,
    allow_legacy_fixed: bool = False,
) -> list[str]:
    path = Path(path)
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"{path}: CSV has no header")
        header = validate_header(
            reader.fieldnames, kind, str(path),
            allow_legacy_fixed=allow_legacy_fixed,
        )
        if check_rows:
            legacy_fixed = kind == "fixed" and reader.fieldnames == LEGACY_FIXED_HEADER
            for line_no, row in enumerate(reader, start=2):
                if kind == "q1_compare":
                    validate_q1_compare_row(row, path, line_no)
                else:
                    validate_mcts_row(
                        row, kind, path, line_no,
                        allow_legacy_fixed=allow_legacy_fixed and legacy_fixed,
                    )
    return header


def _int(row: dict, field: str, path: Path, line_no: int) -> int:
    try:
        return int(row[field])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}:{line_no}: invalid integer {field}={row.get(field)!r}") from exc


def validate_mcts_row(
    row: dict,
    kind: str,
    path: Path,
    line_no: int,
    allow_legacy_fixed: bool = False,
) -> None:
    if kind not in ("general", "fixed"):
        raise ValueError(f"{path}:{line_no}: invalid MCTS kind {kind}")
    tier = _int(row, "resource_tier", path, line_no)
    goal = _int(row, "goal_id", path, line_no)
    action = _int(row, "best_action", path, line_no)
    terminal = _int(row, "terminal_reason", path, line_no)
    if terminal not in (0, 1, 2, 3):
        raise ValueError(f"{path}:{line_no}: terminal_reason must be 0, 1, 2, or 3")
    light_session = _int(row, "light_session_active", path, line_no)
    matched_count = _int(row, "matched_count", path, line_no)
    legal = _int(row, "legal_mask", path, line_no)
    if not 0 <= tier <= 4 or not 0 <= goal <= 9:
        raise ValueError(f"{path}:{line_no}: tier/goal outside domain: {tier}/{goal}")
    if light_session not in (0, 1):
        raise ValueError(f"{path}:{line_no}: light_session_active must be 0/1")
    if not 0 <= legal <= 63:
        raise ValueError(f"{path}:{line_no}: legal_mask outside 0..63: {legal}")
    if light_session and (legal & 1):
        raise ValueError(f"{path}:{line_no}: General is legal during light session")
    if matched_count >= 2 and not light_session:
        raise ValueError(f"{path}:{line_no}: 2+ matched slots without light-session latch")
    if terminal == 0:
        if not 0 <= action <= 5:
            raise ValueError(f"{path}:{line_no}: active row best_action outside 0..5")
        if not (legal >> action) & 1:
            raise ValueError(f"{path}:{line_no}: best_action is not legal")
    if kind == "fixed":
        mask = _int(row, "fixed_slot_mask", path, line_no)
        if not 0 <= mask < 16:
            raise ValueError(f"{path}:{line_no}: fixed_slot_mask outside 0..15")
        if "fixed_slot_policy_version" in row:
            version = _int(row, "fixed_slot_policy_version", path, line_no)
            if version != 1:
                raise ValueError(
                    f"{path}:{line_no}: unsupported fixed_slot_policy_version={version}; expected 1"
                )
        elif not allow_legacy_fixed:
            raise ValueError(
                f"{path}:{line_no}: missing fixed_slot_policy_version; "
                "legacy fixed data requires explicit opt-in"
            )


def validate_q1_compare_row(row: dict, path: Path, line_no: int) -> None:
    policy = row.get("policy")
    threshold = _int(row, "switch_threshold", path, line_no)
    if (policy, threshold) not in (("Q1-A", 1), ("Q1-B", 2)):
        raise ValueError(f"{path}:{line_no}: policy/threshold mismatch: {policy}/{threshold}")
    if _int(row, "goal_id", path, line_no) not in range(10):
        raise ValueError(f"{path}:{line_no}: goal_id outside 0..9")
    if _int(row, "resource_tier", path, line_no) not in range(5):
        raise ValueError(f"{path}:{line_no}: resource_tier outside 0..4")


def _sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    """Hash a large merged CSV with bounded memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(kind: str, files: list[Path], tier: int, run_id: str) -> dict:
    header = expected_header(kind)
    entries = []
    for path in sorted(files):
        digest = _sha256_file(path)
        entries.append({"file": path.name, "bytes": path.stat().st_size, "sha256": digest})
    return {
        "dataset_layout": "merged_v3",
        "schema_version": Q1_COMPARE_SCHEMA_VERSION if kind == "q1_compare" else RAW_SCHEMA_VERSION,
        "kind": kind,
        "tier": int(tier),
        "source_run_id": str(run_id),
        "columns": header,
        "files": entries,
    }


def write_manifest(path: str | Path, kind: str, files: list[Path], tier: int, run_id: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(build_manifest(kind, files, tier, run_id), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
