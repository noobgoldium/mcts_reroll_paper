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
        self.assertEqual(set(episodes["resource_tier"]), {0})
        self.assertEqual(set(episodes["goal_id"]), {0})
        self.assertEqual(set(episodes["matched_at_switch"]), {0, 2})
        censored = episodes.loc[episodes["biscuit_id"] == 101].iloc[0]
        self.assertEqual(censored["goal_achieved"], 0)
        self.assertFalse(censored["trajectory_complete"])

        summary = analysis.summarize(episodes, n_boot=100, seed=7)
        zero_switch = summary.loc[summary["matched_at_switch"] == 0].iloc[0]
        self.assertEqual(zero_switch["biscuit_count"], 1)
        self.assertEqual(zero_switch["goal_achieved_count_diagnostic"], 0)
        self.assertEqual(zero_switch["completed_count_diagnostic"], 0)


    def test_sequential_file_accumulation_uses_weighted_all_sample_means(self):
        base = {
            "source": "general",
            "resource_tier": 0,
            "goal_id": 3,
            "matched_at_switch": 2,
            "goal_achieved": 0,
            "trajectory_complete": False,
            "fixed_slot_integrity": True,
            "bg_spent": 0.0,
            "bl_spent": 0.0,
        }
        first_file = pd.DataFrame([
            {**base, "last_relative_goal_quality": 0.2,
             "best_relative_goal_quality": 0.3, "relative_goal_q": 0.7,
             "bg_spent": 100.0, "bl_spent": 30.0},
        ])
        second_file = pd.DataFrame([
            {**base, "last_relative_goal_quality": 0.8,
             "best_relative_goal_quality": 0.9, "relative_goal_q": 5.0,
             "bg_spent": 200.0, "bl_spent": 60.0},
            {**base, "last_relative_goal_quality": 0.6,
             "best_relative_goal_quality": 0.7, "relative_goal_q": 3.0,
             "bg_spent": 300.0, "bl_spent": 90.0},
        ])

        accumulator = analysis.TransitionAccumulator()
        accumulator.update(first_file)
        accumulator.update(second_file)
        summary = accumulator.to_frame(n_boot=500, seed=42)
        row = summary.iloc[0]

        self.assertEqual(int(row["biscuit_count"]), 3)
        self.assertAlmostEqual(row["last_relative_goal_quality_mean"], (0.2 + 0.8 + 0.6) / 3)
        self.assertAlmostEqual(row["best_relative_goal_quality_mean"], (0.3 + 0.9 + 0.7) / 3)
        self.assertAlmostEqual(row["relative_goal_q_mean"], (0.7 + 5.0 + 3.0) / 3)
        self.assertAlmostEqual(row["bg_spent_mean"], 200.0)
        self.assertAlmostEqual(row["bl_spent_mean"], 60.0)


    def test_general_fixed1_and_fixed2_are_pooled_into_one_group(self):
        base = {
            "resource_tier": 2, "goal_id": 4, "matched_at_switch": 2,
            "goal_achieved": 0, "trajectory_complete": False,
            "fixed_slot_integrity": True, "bg_spent": 100.0, "bl_spent": 30.0,
        }
        def make_frame(source, qualities):
            return pd.DataFrame([{
                **base, "source": source,
                "last_relative_goal_quality": q,
                "best_relative_goal_quality": min(1.0, q + 0.1),
                "relative_goal_q": q * 2.0,
            } for q in qualities])

        accumulator = analysis.TransitionAccumulator()
        accumulator.update(make_frame("general", [0.2]))
        accumulator.update(make_frame("fixed_1", [0.5, 0.6]))
        accumulator.update(make_frame("fixed_2", [0.8]))
        summary = accumulator.to_frame(n_boot=200, seed=9)

        self.assertEqual(len(summary), 1)
        row = summary.iloc[0]
        self.assertEqual(row["source"], "combined")
        self.assertEqual(int(row["biscuit_count"]), 4)
        self.assertAlmostEqual(
            row["last_relative_goal_quality_mean"], (0.2 + 0.5 + 0.6 + 0.8) / 4
        )

    def test_fixed2_can_be_enabled_or_excluded_from_huggingface_inputs(self):
        without_fixed2 = analysis._huggingface_source_patterns(3, include_fixed2=False)
        with_fixed2 = analysis._huggingface_source_patterns(3, include_fixed2=True)

        self.assertEqual([source for _, source in without_fixed2], ["general", "fixed_1"])
        self.assertEqual(
            [source for _, source in with_fixed2],
            ["general", "fixed_1", "fixed_2"],
        )
        self.assertTrue(all("tier_3_" in pattern for pattern, _ in with_fixed2))

    def test_online_mean_releases_bootstrap_values_above_memory_threshold(self):
        online = analysis.OnlineMean()
        online.update(pd.Series(range(10_000)).to_numpy(dtype=float))
        online.update(pd.Series(range(10_000, 20_001)).to_numpy(dtype=float))

        self.assertEqual(online.count, 20_001)
        self.assertAlmostEqual(online.mean, 10_000.0)
        self.assertIsNone(online.samples)
        low, high = online.confidence_interval(
            n_boot=5000, rng=__import__("numpy").random.default_rng(1)
        )
        self.assertLessEqual(low, online.mean)
        self.assertGreaterEqual(high, online.mean)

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
