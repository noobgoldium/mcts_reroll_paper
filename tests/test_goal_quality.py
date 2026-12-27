import numpy as np
import pandas as pd
import pytest

from goal_quality import compute_goal_quality, goal_quality_from_frame


def test_under_tier_matching_option_gets_fractional_credit():
    # Goal 0: four cooldown (option 5) lines, each requiring tier 5 (0.99).
    quality = compute_goal_quality(
        [0],
        np.asarray([[5, 5, 5, 5]]),
        np.asarray([[4.0, 4.0, 4.0, 4.0]]),  # normalized value = 0.5
    )
    assert quality.tolist() == pytest.approx([0.5 / 0.99])


def test_wrong_option_receives_zero_and_completed_line_receives_full_credit():
    quality = compute_goal_quality(
        [0],
        np.asarray([[5, 5, 5, 0]]),
        np.asarray([[5.96, 5.96, 5.96, 7.5]]),  # three at 0.99; one wrong option
    )
    assert quality.tolist() == pytest.approx([0.75])


def test_goal_with_two_option_types_uses_distinct_required_slots():
    # Goal 8 requires two option-4 lines and two option-3 lines, all at tier 5.
    full = compute_goal_quality(
        [8],
        np.asarray([[4, 4, 3, 3]]),
        np.asarray([[6.96, 6.96, 9.93, 9.93]]),
    )
    partial = compute_goal_quality(
        [8],
        np.asarray([[4, 4, 3, 2]]),
        np.asarray([[6.96, 6.96, 9.93, 15.0]]),
    )
    assert full.tolist() == pytest.approx([1.0])
    assert partial.tolist() == pytest.approx([0.75])


def test_tier_four_threshold_is_exactly_ninety_percent():
    # Goal 1 requires four option-5 lines at tier 4.
    quality = compute_goal_quality(
        [1],
        np.asarray([[5, 5, 5, 5]]),
        np.asarray([[5.6, 5.6, 5.6, 5.6]]),  # normalized value = 0.9
    )
    assert quality.tolist() == pytest.approx([1.0])


def test_q1_final_columns_can_use_the_same_reconstruction_function():
    frame = pd.DataFrame({
        "goal_id": [0],
        "final_opt0": [5], "final_opt1": [5],
        "final_opt2": [5], "final_opt3": [5],
        "final_val0": [4.0], "final_val1": [4.0],
        "final_val2": [4.0], "final_val3": [4.0],
    })
    quality = goal_quality_from_frame(
        frame,
        opt_columns=[f"final_opt{i}" for i in range(4)],
        value_columns=[f"final_val{i}" for i in range(4)],
    )
    assert quality.tolist() == pytest.approx([0.5 / 0.99])


def test_invalid_goal_or_slot_shape_is_rejected():
    with pytest.raises(ValueError, match="goal_id"):
        compute_goal_quality([10], np.zeros((1, 4)), np.zeros((1, 4)))
    with pytest.raises(ValueError, match="expects"):
        compute_goal_quality([0], np.zeros((1, 3)), np.zeros((1, 3)))
