import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import q1_transition_quality_analysis as analysis
from mcts_csv_schema import GENERAL_HEADER, FIXED_HEADER


def make_row(header, biscuit_id, step, matched, achieved, terminal,
             slot0_value=6.0, fixed=False):
    row = {column: 0 for column in header}
    row.update({
        "goal_id": 0,
        "resource_tier": 0,
        "biscuit_id": biscuit_id,
        "decision_step": step,
        "matched_at_switch": matched,
        "goal_achieved": achieved,
        "terminal_reason": terminal,
        "bg_spent": step * 50,
        "bl_spent": step * 30,
        "biscuit_score": 100 + step,
        "progress": min(1.0, step / 4.0),
    })
    for slot in range(4):
        row[f"slot{slot}_opt_idx"] = 5
        row[f"slot{slot}_value"] = slot0_value if slot == 0 else 6.0
    if fixed:
        row["fixed_slot_mask"] = 1
        row["fixed_slot_policy_version"] = 1
    return row


class TransitionQualityAnalysisTests(unittest.TestCase):
    def test_zero_match_forced_switch_and_censored_paths_are_included(self):
        rows = [
            make_row(GENERAL_HEADER, 101, 0, 0, 0, 0),
            make_row(GENERAL_HEADER, 101, 1, 0, 0, 0),
            make_row(GENERAL_HEADER, 101, 2, 0, 0, 3),
            make_row(GENERAL_HEADER, 102, 0, 2, 1, 0),
            make_row(GENERAL_HEADER, 102, 1, 2, 1, 2),
            make_row(GENERAL_HEADER, 103, 0, -1, 0, 3),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "biscuit_tier_0_goal_0_merged.csv"
            pd.DataFrame(rows, columns=GENERAL_HEADER).to_csv(path, index=False)
            with patch.object(analysis, "CHUNK_ROWS", 2):
                episodes = analysis.process_file_streaming(path, "general")

        self.assertEqual(set(episodes["biscuit_id"]), {101, 102})
        self.assertEqual(set(episodes["matched_at_switch"]), {0, 2})
        censored = episodes.loc[episodes["biscuit_id"] == 101].iloc[0]
        self.assertEqual(censored["goal_achieved"], 0)
        self.assertFalse(censored["trajectory_complete"])

        summary = analysis.summarize(episodes, n_boot=100, seed=7)
        zero_switch = summary.loc[summary["matched_at_switch"] == 0].iloc[0]
        self.assertEqual(zero_switch["biscuit_count"], 1)
        self.assertEqual(zero_switch["goal_achieved_count_diagnostic"], 0)
        self.assertEqual(zero_switch["completed_count_diagnostic"], 0)

    def test_fixed_slot_integrity_is_diagnostic_not_an_exclusion_filter(self):
        rows = [
            make_row(FIXED_HEADER, 201, 0, 1, 0, 0, slot0_value=6.0, fixed=True),
            make_row(FIXED_HEADER, 201, 1, 1, 0, 3, slot0_value=5.5, fixed=True),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixed_1_tier_0_goal_0.csv"
            pd.DataFrame(rows, columns=FIXED_HEADER).to_csv(path, index=False)
            with patch.object(analysis, "CHUNK_ROWS", 20):
                episodes = analysis.process_file_streaming(path, "fixed_1")

        self.assertEqual(len(episodes), 1)
        self.assertEqual(int(episodes.iloc[0]["matched_at_switch"]), 1)
        self.assertFalse(bool(episodes.iloc[0]["fixed_slot_integrity"]))
        summary = analysis.summarize(episodes, n_boot=100, seed=8)
        self.assertEqual(
            int(summary.iloc[0]["fixed_slot_integrity_violations_diagnostic"]), 1
        )


if __name__ == "__main__":
    unittest.main()
