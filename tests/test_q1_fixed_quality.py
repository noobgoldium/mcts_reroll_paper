import pandas as pd
import pytest

from q1_fixed_policy_analysis import analyze_fixed


def test_fixed_slot_q1_reports_final_and_best_goal_quality():
    records = [
        {
            "resource_tier": 0,
            "goal_id": 0,
            "comparison_group": "fixed_1",
            "goal_achieved": 0,
            "bg_spent": 120,
            "bl_spent": 40,
            "biscuit_score": 100.0,
            "matched_at_switch": 1,
            "goal_progress": 0.25,
            "best_goal_progress": 0.50,
            "goal_quality": 0.42,
            "best_goal_quality": 0.68,
            "mcts_reward": 1.1,
            "fixed_slot_integrity": True,
            "trajectory_complete": True,
        },
        {
            "resource_tier": 0,
            "goal_id": 0,
            "comparison_group": "fixed_2",
            "goal_achieved": 1,
            "bg_spent": 0,
            "bl_spent": 60,
            "biscuit_score": 110.0,
            "matched_at_switch": 2,
            "goal_progress": 1.0,
            "best_goal_progress": 1.0,
            "goal_quality": 1.0,
            "best_goal_quality": 1.0,
            "mcts_reward": 8.1,
            "fixed_slot_integrity": True,
            "trajectory_complete": True,
        },
    ]
    summary = analyze_fixed(pd.DataFrame(records), n_boot=0, seed=42)
    indexed = summary.set_index("comparison_group")

    assert indexed.loc["fixed_1", "goal_quality_mean"] == pytest.approx(0.42)
    assert indexed.loc["fixed_1", "best_goal_quality_mean"] == pytest.approx(0.68)
    assert indexed.loc["fixed_2", "goal_quality_mean"] == pytest.approx(1.0)
    assert indexed.loc["fixed_2", "partial_quality_count"] == 0
