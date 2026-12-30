#!/usr/bin/env python3
"""Regression tests for strict merged_v3 chunk merging."""
from __future__ import annotations

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mcts_csv_schema import GENERAL_HEADER, FIXED_HEADER, GOAL_QUALITY_COLUMN
from merge_common import ACTION_STAT_COLUMNS, check_action_stat_header

CHUNK_SIZE = 2


def make_row(biscuit_id: int, tier: int, goal: int, fixed_matches: int | None):
    fixed = fixed_matches is not None
    row = {name: "0" for name in (FIXED_HEADER if fixed else GENERAL_HEADER)}
    row.update({
        "resource_tier": str(tier),
        "goal_id": str(goal),
        "biscuit_id": str(biscuit_id),
        "best_action": "5",
        "best_q": "0",
        "q_general": "0",
        "q_light_avg": "0",
        "matched_at_switch": "-1",
        "bl_remaining_at_switch": "-1",
        "light_session_active": "1" if fixed_matches == 2 else "0",
        "q_stop": "0",
        "q_continue": "0",
        "biscuit_score": "0",
        "matched_count": str(fixed_matches if fixed else 1),
        "goal_achieved": "0",
        "bg_spent": "0",
        "bl_spent": "0",
        "decision_step": "0",
        "terminal_reason": "0",
        "rng_seed": str(1000 + biscuit_id),
        "state_samples": "1",
        "state_progress_mean": "0.1",
        "state_matched_mean": "0.25",
        "state_bg_mean": "1",
        "state_bl_mean": "10",
        "state_score_mean": "0",
        "state_matched_min": "0",
        "state_matched_max": "1",
        "q_stop_visits": "1",
        "q_continue_visits": "0",
        "q_continue_action": "-1",
        "visits_stop": "1",
        "legal_mask": str(1 << 5),
    })
    for slot in range(4):
        row[f"slot{slot}_opt_idx"] = str(slot)
        row[f"slot{slot}_value"] = "3.0"
        row[f"slot{slot}_tier"] = "1"
        row[f"slot{slot}_matched"] = "1" if fixed_matches and slot < fixed_matches else "0"
        row[f"slot{slot}_match_event"] = "0"
        row[f"slot{slot}_match_action"] = "-1"
        row[f"slot{slot}_match_x"] = "-1"
        row[f"slot{slot}_match_step"] = "-1"
        row[f"slot{slot}_match_score"] = "-1"
        row[f"q_light_{slot}"] = ""
        row[f"visits_light_{slot}"] = "0"
    row["visits_general"] = "0"
    if fixed:
        row["fixed_slot_mask"] = str((1 << fixed_matches) - 1)
        row["fixed_slot_policy_version"] = "1"
    return row


def write_csv(path: Path, header: list[str], rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


def make_general(root: Path, tier=0, goal=0):
    for chunk in (0, 1):
        ids = range(chunk * CHUNK_SIZE, (chunk + 1) * CHUNK_SIZE)
        rows = []
        for bid in ids:
            rows.append(make_row(bid, tier, goal, None))
            duplicate = make_row(bid, tier, goal, None)
            duplicate["decision_step"] = "1"
            rows.append(duplicate)
        write_csv(
            root / f"biscuit_tier_{tier}_goal_{goal}_chunk_{chunk}.csv",
            GENERAL_HEADER, rows,
        )


def make_fixed(root: Path, tier=0, goal=0):
    for policy, matches in (("fixed_1_slot", 1), ("fixed_2_slots", 2)):
        for chunk in (0, 1):
            ids = range(chunk * CHUNK_SIZE, (chunk + 1) * CHUNK_SIZE)
            rows = []
            for bid in ids:
                rows.append(make_row(bid, tier, goal, matches))
                duplicate = make_row(bid, tier, goal, matches)
                duplicate["decision_step"] = "1"
                rows.append(duplicate)
            write_csv(
                root / f"exp_{policy}_tier_{tier}_goal_{goal}_chunk_{chunk}.csv",
                FIXED_HEADER, rows,
            )


def run(script: str, src: Path, dst: Path, script_args: tuple[str, ...] = ()):
    return subprocess.run(
        [sys.executable, str(ROOT / script), "--input-dir", str(src),
         "--output-dir", str(dst), "--tier", "0", "--goals", "0",
         "--chunks", "0,1", "--chunk-size", str(CHUNK_SIZE), *script_args],
        capture_output=True, text=True,
    )


class CheckActionStatHeaderTests(unittest.TestCase):
    """check_action_stat_header must tolerate an optional trailing
    goal_quality_progress column (the engine-native continuous diagnostic)
    after the 11 documented action-stat columns, but still enforce that
    those 11 columns are last and in order otherwise."""

    def test_accepts_header_without_goal_quality_column(self):
        header = ["resource_tier", "goal_id", *ACTION_STAT_COLUMNS]
        self.assertTrue(check_action_stat_header(header, Path("dummy.csv")))

    def test_accepts_header_with_trailing_goal_quality_column(self):
        header = ["resource_tier", "goal_id", *ACTION_STAT_COLUMNS, GOAL_QUALITY_COLUMN]
        self.assertTrue(check_action_stat_header(header, Path("dummy.csv")))

    def test_accepts_goal_quality_column_elsewhere_in_header(self):
        # Only a *trailing* goal_quality_progress is stripped before the
        # order check; here it sits earlier and never touches the last 11
        # columns, so the action-stat tail is still intact and in order.
        header = ["resource_tier", GOAL_QUALITY_COLUMN, "goal_id", *ACTION_STAT_COLUMNS]
        self.assertTrue(check_action_stat_header(header, Path("dummy.csv")))

    def test_rejects_out_of_order_action_stat_columns(self):
        scrambled = [ACTION_STAT_COLUMNS[-1], *ACTION_STAT_COLUMNS[:-1]]
        header = ["resource_tier", "goal_id", *scrambled, GOAL_QUALITY_COLUMN]
        with self.assertRaises(SystemExit):
            check_action_stat_header(header, Path("dummy.csv"))

    def test_rejects_partial_action_stat_columns(self):
        header = ["resource_tier", "goal_id", *ACTION_STAT_COLUMNS[:-1]]
        with self.assertRaises(SystemExit):
            check_action_stat_header(header, Path("dummy.csv"))

    def test_returns_false_when_no_action_stat_columns_present(self):
        header = ["resource_tier", "goal_id", "biscuit_id"]
        self.assertFalse(check_action_stat_header(header, Path("dummy.csv")))


class MergedV3MergeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.src, self.dst = self.root / "chunks", self.root / "merged_v3"

    def tearDown(self):
        self.tmp.cleanup()

    def assert_fails_cleanly(self, result: subprocess.CompletedProcess, message: str):
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn(message, result.stderr + result.stdout)
        self.assertEqual(list(self.dst.glob("*.tmp")), [])

    def test_general_v3_merge_preserves_all_observations(self):
        make_general(self.src)
        result = run("merge_mcts_chunks.py", self.src, self.dst)
        self.assertEqual(result.returncode, 0, result.stderr)
        out = self.dst / "biscuit_tier_0_goal_0_merged.csv"
        with out.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 8)
        self.assertEqual({int(row["biscuit_id"]) for row in rows}, {0, 1, 2, 3})
        self.assertIn("light_session_active", rows[0])
        self.assertIn("slot0_match_x", rows[0])

    def test_fixed_v3_merge_preserves_experiment_cohorts(self):
        make_fixed(self.src)
        result = run("merge_fixed_slot_chunks.py", self.src, self.dst)
        self.assertEqual(result.returncode, 0, result.stderr)
        f1 = self.dst / "fixed_1_tier_0_goal_0.csv"
        f2 = self.dst / "fixed_2_tier_0_goal_0.csv"
        self.assertTrue(f1.is_file())
        self.assertTrue(f2.is_file())
        with f1.open(newline="", encoding="utf-8") as handle:
            rows1 = list(csv.DictReader(handle))
        with f2.open(newline="", encoding="utf-8") as handle:
            rows2 = list(csv.DictReader(handle))
        self.assertEqual(len(rows1), 8)
        self.assertEqual(len(rows2), 8)
        self.assertTrue(all(int(row["fixed_slot_mask"]).bit_count() == 1 for row in rows1))
        self.assertTrue(all(int(row["fixed_slot_mask"]).bit_count() == 2 for row in rows2))
        self.assertTrue(all(int(row["fixed_slot_policy_version"]) == 1 for row in rows1 + rows2))

    def test_general_rejects_missing_session_field(self):
        make_general(self.src)
        path = self.src / "biscuit_tier_0_goal_0_chunk_0.csv"
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            header = [name for name in reader.fieldnames if name != "light_session_active"]
        rows = [{key: value for key, value in row.items() if key in header} for row in rows]
        write_csv(path, header, rows)
        result = run("merge_mcts_chunks.py", self.src, self.dst)
        self.assert_fails_cleanly(result, "header mismatch")

    def test_general_rejects_general_action_during_light_session(self):
        make_general(self.src)
        path = self.src / "biscuit_tier_0_goal_0_chunk_0.csv"
        def mutate(rows):
            rows[0]["light_session_active"] = "1"
            rows[0]["legal_mask"] = str((1 << 0) | (1 << 5))
            return rows
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            header, rows = reader.fieldnames, list(reader)
        write_csv(path, header, mutate(rows))
        result = run("merge_mcts_chunks.py", self.src, self.dst)
        self.assert_fails_cleanly(result, "General is legal during light session")

    def test_fixed_rejects_wrong_initial_mask(self):
        make_fixed(self.src)
        path = self.src / "exp_fixed_1_slot_tier_0_goal_0_chunk_0.csv"
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            header, rows = reader.fieldnames, list(reader)
        rows[0]["fixed_slot_mask"] = "3"
        write_csv(path, header, rows)
        result = run("merge_fixed_slot_chunks.py", self.src, self.dst)
        self.assert_fails_cleanly(result, "matched count/mask")

    def test_failed_merge_keeps_previous_output(self):
        make_general(self.src)
        first = run("merge_mcts_chunks.py", self.src, self.dst)
        self.assertEqual(first.returncode, 0, first.stderr)
        output = self.dst / "biscuit_tier_0_goal_0_merged.csv"
        before = output.read_bytes()
        path = self.src / "biscuit_tier_0_goal_0_chunk_1.csv"
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            header, rows = reader.fieldnames, list(reader)
        rows = [row for row in rows if row["biscuit_id"] != "3"]
        write_csv(path, header, rows)
        result = run("merge_mcts_chunks.py", self.src, self.dst)
        self.assert_fails_cleanly(result, "incomplete")
        self.assertEqual(output.read_bytes(), before)


if __name__ == "__main__":
    unittest.main(verbosity=1)
