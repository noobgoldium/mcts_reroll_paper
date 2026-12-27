#!/usr/bin/env python3
"""Synthetic end-to-end tests for merged_v3 CSV -> parquet_v3 preprocessing."""
from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import preprocess as P
from mcts_csv_schema import expected_header, validate_csv_file
from validate_parquet_v3 import validate_file


def _raw_row(kind: str, tier: int = 0, goal: int = 0, biscuit_id: int = 0):
    header = expected_header(kind)
    row = {name: "0" for name in header}
    row.update({
        "progress": "0.25", "budget_g": "90000", "budget_l": "3000",
        "best_action": "5", "best_q": "0.5", "q_general": "-1",
        "q_light_avg": "0", "goal_id": str(goal), "resource_tier": str(tier),
        "biscuit_id": str(biscuit_id), "matched_at_switch": "-1",
        "bl_remaining_at_switch": "-1", "light_session_active": "0",
        "q_stop": "0.5", "q_continue": "0", "biscuit_score": "0.2",
        "matched_count": "1" if kind == "general" else "2",
        "goal_achieved": "0", "bg_spent": "0", "bl_spent": "0",
        "decision_step": "0", "terminal_reason": "0", "rng_seed": "12345",
        "state_samples": "20", "state_progress_mean": "0.25",
        "state_matched_mean": "1", "state_bg_mean": "100",
        "state_bl_mean": "20", "state_score_mean": "0.2",
        "state_matched_min": "1", "state_matched_max": "1",
        "q_stop_visits": "1", "q_continue_visits": "0",
        "q_continue_action": "-1",
        "visits_general": "0", "visits_light_0": "0",
        "visits_light_1": "0", "visits_light_2": "0",
        "visits_light_3": "0", "visits_stop": "1", "legal_mask": "32",
    })
    if kind == "fixed":
        row["fixed_slot_mask"] = "3"
        row["light_session_active"] = "1"
    for opt in range(12):
        row[f"opt{opt}_tier"] = "1"
    for t in range(5):
        row[f"tier_{t}"] = "1" if t == tier else "0"
    for slot in range(4):
        row.update({
            f"slot{slot}_opt_idx": str(slot),
            f"slot{slot}_value": "3.0",
            f"slot{slot}_tier": "1",
            f"slot{slot}_matched": "1" if (kind == "fixed" and slot < 2) else "0",
            f"slot{slot}_match_event": "0",
            f"slot{slot}_match_action": "-1",
            f"slot{slot}_match_x": "-1",
            f"slot{slot}_match_step": "-1",
            f"slot{slot}_match_score": "-1",
            f"q_light_{slot}": "",
        })
    return row


def _write_raw(path: Path, kind: str, rows: int = 6):
    header = expected_header(kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        for biscuit_id in range(rows):
            writer.writerow(_raw_row(kind, 0, 0, biscuit_id))


class MergedV3PreprocessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.csv_dir = self.root / "merged_v3"
        self.parquet_dir = self.root / "parquet_v3"

    def tearDown(self):
        self.tmp.cleanup()

    def test_general_v3_to_tiered_parquet_preserves_new_fields(self):
        _write_raw(
            self.csv_dir / "biscuit_tier_0_goal_0_merged.csv",
            "general", rows=5,
        )
        header = validate_csv_file(
            self.csv_dir / "biscuit_tier_0_goal_0_merged.csv", "general", check_rows=True
        )
        self.assertEqual(len(header), len(expected_header("general")))
        n, stats = P.convert_group(
            str(self.csv_dir), P.GROUPS["baseline"],
            self.parquet_dir / "baseline_t0.parquet", 3, "general",
        )
        self.assertEqual(n, 5)
        self.assertEqual(stats["new_rows"], 5)
        self.assertEqual(stats["new_violations"], 0)
        result = validate_file(self.parquet_dir / "baseline_t0.parquet")
        self.assertEqual(result["rows"], 5)
        table = pq.read_table(self.parquet_dir / "baseline_t0.parquet")
        self.assertIn("light_session_active", table.column_names)
        self.assertIn("goal_quality_progress", table.column_names)
        self.assertTrue(
            (table["goal_quality_progress"].to_numpy() == 0.0).all()
        )
        self.assertIn("bl_remaining_at_switch", table.column_names)
        for slot in range(4):
            self.assertIn(f"slot{slot}_match_x", table.column_names)

    def test_fixed_v3_to_parquet_preserves_fixed_mask_and_session(self):
        _write_raw(self.csv_dir / "fixed_2_tier_0_goal_0.csv", "fixed", rows=3)
        n, _ = P.convert_group(
            str(self.csv_dir), P.GROUPS["fixed_2"],
            self.parquet_dir / "fixed_2_t0.parquet", 100, "fixed",
        )
        self.assertEqual(n, 3)
        validate_file(self.parquet_dir / "fixed_2_t0.parquet")
        table = pq.read_table(self.parquet_dir / "fixed_2_t0.parquet").to_pandas()
        self.assertTrue((table["fixed_slot_mask"] == 3).all())
        self.assertTrue((table["light_session_active"] == 1).all())

    def test_wrong_raw_header_fails_before_conversion(self):
        path = self.csv_dir / "biscuit_tier_0_goal_0_merged.csv"
        _write_raw(path, "general", rows=1)
        df = P.pd.read_csv(path)
        df = df.drop(columns=["light_session_active"])
        df.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "header mismatch"):
            P.convert_group(
                str(self.csv_dir), P.GROUPS["baseline"],
                self.parquet_dir / "baseline_t0.parquet", 100, "general",
            )

    def test_out_of_range_integer_fails_instead_of_silent_truncation(self):
        row = _raw_row("general")
        row["budget_g"] = "4294967296"
        with self.assertRaises(SystemExit):
            P.transform(P.pd.DataFrame([row]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
