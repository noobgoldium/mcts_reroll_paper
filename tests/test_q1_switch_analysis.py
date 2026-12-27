import numpy as np
import pandas as pd

from q1_matched_at_switch_analysis import analyze, proportion_ci


def _record(source, biscuit_id, switch, success):
    return {
        "source": source,
        "resource_tier": 0,
        "goal_id": 0,
        "biscuit_id": biscuit_id,
        "matched_at_switch": switch,
        "goal_achieved": success,
        "goal_progress": 1.0 if success else 0.5,
        "best_goal_progress": 1.0 if success else 0.5,
        "mcts_reward": 8.0 if success else 1.0,
        "reward_version": 1,
        "goal_quality_progress": np.nan,
        "trajectory_complete": True,
        "underexplored_stop": False,
        "fixed_slot_integrity": True,
        "bg_spent": 100.0 + biscuit_id,
        "bl_spent": 20.0 + biscuit_id,
        "biscuit_score": 1.0 + biscuit_id,
    }


def test_q1_uses_only_general_fixed1_and_actual_switch_1_or_2():
    rows = [
        _record("general", 1, 1, 1),
        _record("general", 2, 2, 0),
        _record("general", 3, -1, 1),   # no switch: excluded
        _record("general", 4, 3, 1),    # outside 1-vs-2 comparison: excluded
        _record("fixed_1", 5, 1, 0),
        _record("fixed_1", 6, 2, 1),
        _record("fixed_1", 7, -1, 1),   # no switch: excluded
        _record("fixed_2", 8, 1, 1),    # fixed_2: excluded
        _record("fixed_2", 9, 2, 1),    # fixed_2: excluded
    ]
    summary = analyze(pd.DataFrame(rows), n_boot=0, seed=42)

    assert set(summary["source"]) == {"general", "fixed_1"}
    assert set(summary["comparison_group"]) == {
        "general_switch_1", "general_switch_2",
        "fixed_1_switch_1", "fixed_1_switch_2",
    }
    counts = summary.set_index("comparison_group")["biscuit_count"].to_dict()
    assert counts == {
        "general_switch_1": 1,
        "general_switch_2": 1,
        "fixed_1_switch_1": 1,
        "fixed_1_switch_2": 1,
    }



def test_q1_excludes_fixed1_cohort_with_broken_fixed_mask():
    row = _record("fixed_1", 99, 1, 0)
    row.update({
        "goal_progress": 0.5,
        "best_goal_progress": 0.5,
        "mcts_reward": 1.0,
        "trajectory_complete": True,
        "underexplored_stop": False,
        "fixed_slot_integrity": False,
    })
    summary = analyze(pd.DataFrame([row]), n_boot=0, seed=42)
    assert summary.empty

def test_wilson_success_interval_is_bounded_for_large_rare_event_samples():
    values = np.zeros(25001, dtype=float)
    values[0] = 1.0
    low, high = proportion_ci(values)
    assert 0.0 <= low <= values.mean() <= high <= 1.0


def test_wilson_success_interval_handles_all_failures_and_all_successes():
    low_zero, high_zero = proportion_ci(np.zeros(25001, dtype=float))
    low_one, high_one = proportion_ci(np.ones(25001, dtype=float))
    assert 0.0 <= low_zero <= high_zero <= 1.0
    assert 0.0 <= low_one <= high_one <= 1.0
    assert low_zero == 0.0
    assert high_one == 1.0
