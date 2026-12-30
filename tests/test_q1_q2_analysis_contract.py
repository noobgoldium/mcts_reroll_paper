import numpy as np
import pandas as pd
import pytest

from analysis_io import (
    read_q1_summary,
    read_q2_summary,
    write_analysis_csv,
)
from mcts_csv_schema import (
    FIXED_HEADER, LEGACY_FIXED_HEADER, GOAL_QUALITY_COLUMN,
    expected_header, validate_header,
)
from plot_results import plot_q1, plot_q1_progress, plot_q1_quality, plot_q2
from q1_matched_at_switch_analysis import (
    aggregate_file, analyze, proportion_ci, _load_source_records,
)
from q2_regression import summarize_curve


def _q1_rows():
    rows = []
    for group, rate in (("switch_1", 0.72), ("switch_2", 0.81)):
        rows.append({
            "goal_id": 0,
            "resource_tier": 0,
            "comparison_group": group,
            "biscuit_count": 100,
            "observed_biscuit_count": 110,
            "incomplete_count": 10,
            "underexplored_stop_count": 2,
            "completion_rate": 100 / 110,
            "success_rate": rate,
            "success_ci95_low": rate - 0.05,
            "success_ci95_high": rate + 0.05,
            "success_count": int(rate * 100),
            "partial_progress_count": 60,
            "partial_quality_count": 72,
            "goal_quality_mean": 0.48 if group == "switch_1" else 0.68,
            "goal_quality_ci95_low": 0.44 if group == "switch_1" else 0.64,
            "goal_quality_ci95_high": 0.52 if group == "switch_1" else 0.72,
            "best_goal_quality_mean": 0.56 if group == "switch_1" else 0.78,
            "best_goal_quality_ci95_low": 0.52 if group == "switch_1" else 0.74,
            "best_goal_quality_ci95_high": 0.60 if group == "switch_1" else 0.82,
            "goal_progress_mean": 0.60 if group == "switch_1" else 0.75,
            "goal_progress_ci95_low": 0.56 if group == "switch_1" else 0.71,
            "goal_progress_ci95_high": 0.64 if group == "switch_1" else 0.79,
            "best_goal_progress_mean": 0.70 if group == "switch_1" else 0.82,
            "best_goal_progress_ci95_low": 0.66 if group == "switch_1" else 0.78,
            "best_goal_progress_ci95_high": 0.74 if group == "switch_1" else 0.86,
            "mcts_reward_mean": 1.2 if group == "switch_1" else 2.0,
            "mcts_reward_ci95_low": 1.1 if group == "switch_1" else 1.9,
            "mcts_reward_ci95_high": 1.3 if group == "switch_1" else 2.1,
            "bg_spent_mean": 100.0,
            "bg_spent_ci95_low": 90.0,
            "bg_spent_ci95_high": 110.0,
            "bl_spent_mean": 50.0,
            "bl_spent_ci95_low": 45.0,
            "bl_spent_ci95_high": 55.0,
            "score_mean": 0.9,
        })
    return pd.DataFrame(rows)



def test_wilson_interval_has_exact_boundary_for_zero_and_all_successes():
    low_zero, high_zero = proportion_ci(np.zeros(250, dtype=float))
    low_one, high_one = proportion_ci(np.ones(250, dtype=float))
    assert low_zero == 0.0
    assert high_zero > 0.0
    assert low_one < 1.0
    assert high_one == 1.0

def test_q1_v2_roundtrip_and_plot(tmp_path):
    path = tmp_path / "q1.csv"
    write_analysis_csv(_q1_rows(), path, "q1")
    loaded = read_q1_summary(path)
    assert set(loaded["comparison_group"]) == {"switch_1", "switch_2"}
    assert loaded["goal_progress_mean"].tolist() == [0.60, 0.75]
    assert loaded["completion_rate"].tolist() == pytest.approx([100 / 110, 100 / 110])
    assert loaded["underexplored_stop_count"].tolist() == [2, 2]
    out = tmp_path / "q1.png"
    plot_q1(loaded, str(out))
    assert out.exists() and out.stat().st_size > 0
    progress_out = tmp_path / "q1_progress.png"
    plot_q1_progress(loaded, str(progress_out))
    assert progress_out.exists() and progress_out.stat().st_size > 0
    quality_out = tmp_path / "q1_goal_quality.png"
    plot_q1_quality(loaded, str(quality_out))
    assert quality_out.exists() and quality_out.stat().st_size > 0


def test_q1_legacy_switch_summary_is_adapted(tmp_path):
    frame = _q1_rows().drop(columns=["comparison_group"])
    frame["matched_at_switch"] = [1, 2]
    path = tmp_path / "q1_legacy.csv"
    frame.to_csv(path, index=False)
    loaded = read_q1_summary(path)
    assert loaded["comparison_group"].tolist() == ["switch_1", "switch_2"]


def test_q1_duplicate_summary_key_is_rejected(tmp_path):
    frame = pd.concat([_q1_rows(), _q1_rows().iloc[[0]]], ignore_index=True)
    path = tmp_path / "q1_duplicate.csv"
    write_analysis_csv(frame, path, "q1")
    with pytest.raises(ValueError, match="duplicate Q1 summary keys"):
        read_q1_summary(path)



def test_q1_aggregate_reconstructs_fractional_progress_from_existing_csv(tmp_path):
    import csv

    path = tmp_path / "biscuit_tier_0_goal_0.csv"
    # Omit goal_quality_progress to exercise the legacy reconstruction path
    # (goal_quality_from_frame), which is what this test actually verifies.
    header = [c for c in expected_header("general") if c != GOAL_QUALITY_COLUMN]
    rows = []
    for step, progress, score in ((0, 0.25, 80.0), (1, 0.75, 120.0)):
        row = {column: "0" for column in header}
        row.update({
            "progress": str(progress),
            "goal_id": "0",
            "resource_tier": "0",
            "biscuit_id": "77",
            "matched_at_switch": "1",
            "goal_achieved": "0",
            "bg_spent": str(step),
            "bl_spent": "1",
            "decision_step": str(step),
            "terminal_reason": "2" if step == 1 else "0",
            "biscuit_score": str(score),
            **{f"slot{slot}_opt_idx": "5" for slot in range(4)},
            **{f"slot{slot}_value": "4.0" for slot in range(4)},
        })
        rows.append(row)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)

    biscuits = aggregate_file(str(path), schema_kind="general")
    assert len(biscuits) == 1
    assert biscuits.loc[0, "goal_progress"] == pytest.approx(0.75)
    assert biscuits.loc[0, "best_goal_progress"] == pytest.approx(0.75)
    assert biscuits.loc[0, "goal_quality"] == pytest.approx(0.5 / 0.99)
    assert biscuits.loc[0, "best_goal_quality"] == pytest.approx(0.5 / 0.99)
    # compute_reward = (2 * progress)^3 + (biscuit_score / 200) * 0.1
    assert biscuits.loc[0, "mcts_reward"] == pytest.approx(3.435)

    biscuits["source"] = "general"
    summary = analyze(biscuits, n_boot=0, seed=42)
    assert int(summary.loc[0, "success_count"]) == 0
    assert int(summary.loc[0, "partial_progress_count"]) == 1
    assert summary.loc[0, "goal_progress_mean"] == pytest.approx(0.75)
    assert summary.loc[0, "mcts_reward_mean"] == pytest.approx(3.435)


def test_q1_aggregate_prefers_engine_native_goal_quality_column(tmp_path):
    """When the CSV already carries goal_quality_progress (written by the
    engine's goal_quality_progress()), aggregate_file must use it directly
    instead of recomputing from the slot columns -- even when the slot-based
    reconstruction would give a different number, so this proves preference
    rather than coincidental agreement."""
    import csv

    path = tmp_path / "biscuit_tier_0_goal_0.csv"
    header = expected_header("general")
    assert GOAL_QUALITY_COLUMN in header
    row = {column: "0" for column in header}
    # Slot columns alone would reconstruct to 0.5 / 0.99 (see the legacy test
    # above), but the engine-native column says 0.3 -- deliberately different
    # so a pass here can only mean the CSV value was used, not the slots.
    row.update({
        "progress": "0.25",
        "goal_id": "0",
        "resource_tier": "0",
        "biscuit_id": "99",
        "matched_at_switch": "1",
        "goal_achieved": "0",
        "terminal_reason": "1",
        "bg_spent": "0",
        "bl_spent": "1",
        "decision_step": "0",
        "biscuit_score": "80",
        GOAL_QUALITY_COLUMN: "0.3",
        **{f"slot{slot}_opt_idx": "5" for slot in range(4)},
        **{f"slot{slot}_value": "4.0" for slot in range(4)},
    })
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerow(row)

    biscuits = aggregate_file(str(path), schema_kind="general")
    assert len(biscuits) == 1
    assert biscuits.loc[0, "goal_quality"] == pytest.approx(0.3)
    assert biscuits.loc[0, "best_goal_quality"] == pytest.approx(0.3)


def test_q1_analysis_includes_censored_search_paths_as_diagnostic(tmp_path):
    import csv

    path = tmp_path / "biscuit_tier_0_goal_0.csv"
    header = expected_header("general")
    rows = []
    # Biscuit 10 is terminal at 1/4 progress; biscuit 11 is censored.
    for biscuit_id, step, progress, terminal_reason in (
        (10, 0, 0.25, 0),
        (10, 1, 0.25, 2),
        (11, 0, 0.25, 0),
        (11, 1, 0.25, 0),
    ):
        row = {column: "0" for column in header}
        row.update({
            "progress": str(progress),
            "goal_id": "0",
            "resource_tier": "0",
            "biscuit_id": str(biscuit_id),
            "matched_at_switch": "1",
            "goal_achieved": "0",
            "terminal_reason": str(terminal_reason),
            "bg_spent": str(step),
            "bl_spent": str(step),
            "decision_step": str(step),
            "biscuit_score": "100",
        })
        rows.append(row)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)

    biscuits = aggregate_file(str(path), schema_kind="general")
    assert len(biscuits) == 2
    assert biscuits["trajectory_complete"].tolist() == [True, False]
    biscuits["source"] = "general"
    summary = analyze(biscuits, n_boot=0, seed=42)
    assert len(summary) == 1
    result = summary.iloc[0]
    # Design: every observed switch trajectory is kept (sample inclusion is not
    # decided by completion), so biscuit_count == observed_biscuit_count here.
    # Completion is reported only as a separate diagnostic (incomplete_count /
    # completion_rate), which lets partial/censored progress still be compared
    # by achievement percentage even when the goal was never fully reached.
    assert int(result["biscuit_count"]) == 2
    assert int(result["observed_biscuit_count"]) == 2
    assert int(result["incomplete_count"]) == 1
    assert result["completion_rate"] == pytest.approx(0.5)


def test_q1_terminal_stop_is_censored_when_legal_continuation_was_unvisited(tmp_path):
    import csv

    path = tmp_path / "biscuit_tier_0_goal_0.csv"
    header = expected_header("general")
    rows = []
    for biscuit_id, light_visits in ((30, 0), (31, 2)):
        decision = {column: "0" for column in header}
        decision.update({
            "progress": "0.25",
            "goal_id": "0",
            "resource_tier": "0",
            "biscuit_id": str(biscuit_id),
            "matched_at_switch": "1",
            "goal_achieved": "0",
            "terminal_reason": "0",
            "best_action": "5",
            "legal_mask": str((1 << 5) | (1 << 1)),
            "visits_stop": "10",
            "visits_light_0": str(light_visits),
            "decision_step": "0",
            "biscuit_score": "100",
        })
        terminal = dict(decision)
        terminal.update({
            "terminal_reason": "1",
            "best_action": "-1",
            "legal_mask": "0",
            "decision_step": "1",
        })
        rows.extend([decision, terminal])

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)

    biscuits = aggregate_file(str(path), schema_kind="general").set_index("biscuit_id")
    assert bool(biscuits.loc[30, "underexplored_stop"]) is True
    assert bool(biscuits.loc[30, "trajectory_complete"]) is False
    assert bool(biscuits.loc[31, "underexplored_stop"]) is False
    assert bool(biscuits.loc[31, "trajectory_complete"]) is True


def test_fixed_slot_integrity_detects_historical_general_reroll_violation(tmp_path):
    import csv

    path = tmp_path / "fixed_1_tier_0_goal_0.csv"
    header = expected_header("fixed")
    rows = []
    for biscuit_id, slot0_second_value in ((40, 6.0), (41, 7.0)):
        first = {column: "0" for column in header}
        first.update({
            "progress": "0.25",
            "goal_id": "0",
            "resource_tier": "0",
            "biscuit_id": str(biscuit_id),
            "matched_at_switch": "1",
            "goal_achieved": "0",
            "terminal_reason": "0",
            "fixed_slot_mask": "1",
            "fixed_slot_policy_version": "1",
            "decision_step": "0",
            "slot0_opt_idx": "5",
            "slot0_value": "6.0",
            "biscuit_score": "100",
        })
        second = dict(first)
        second.update({
            "decision_step": "1",
            "terminal_reason": "2",
            "slot0_value": str(slot0_second_value),
        })
        rows.extend([first, second])

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)

    biscuits = aggregate_file(str(path), schema_kind="fixed").set_index("biscuit_id")
    assert bool(biscuits.loc[40, "fixed_slot_integrity"]) is True
    assert bool(biscuits.loc[41, "fixed_slot_integrity"]) is False


def test_q1_loader_audits_legacy_fixed_csv_without_enforcement_version(tmp_path):
    import csv

    header = [
        column for column in expected_header("fixed")
        if column != "fixed_slot_policy_version"
    ]
    path = tmp_path / "fixed_1_tier_0_goal_0.csv"
    row = {column: "0" for column in header}
    row.update({
        "goal_id": "0",
        "resource_tier": "0",
        "biscuit_id": "1",
        "matched_at_switch": "1",
        "terminal_reason": "2",
        "decision_step": "0",
        "progress": "0.25",
    })
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerow(row)

    # Legacy fixed CSVs (no fixed_slot_policy_version column) are no longer
    # rejected outright: they are accepted with allow_legacy_fixed=True and
    # independently audited per-episode via fixed_slot_mask continuity
    # (see aggregate_file's fixed_slot_integrity check). A single-row episode
    # like this one has nothing to contradict, so it is kept.
    frames = _load_source_records(
        str(tmp_path), "fixed_1_tier_*_goal_*.csv", "fixed", "fixed_1"
    )
    assert len(frames) == 1
    assert len(frames[0]) == 1
    assert bool(frames[0].iloc[0]["fixed_slot_integrity"]) is True


def test_fixed_header_legacy_compatibility_is_explicit_opt_in():
    assert validate_header(
        LEGACY_FIXED_HEADER, "fixed", "legacy-fixed.csv",
        allow_legacy_fixed=True,
    ) == LEGACY_FIXED_HEADER
    with pytest.raises(ValueError, match="header mismatch"):
        validate_header(LEGACY_FIXED_HEADER, "fixed", "legacy-fixed.csv")
    assert validate_header(FIXED_HEADER, "fixed") == FIXED_HEADER


def test_q1_fixed2_legacy_aggregate_requires_explicit_opt_in(tmp_path):
    import csv

    legacy_header = list(LEGACY_FIXED_HEADER)
    path = tmp_path / "fixed_2_tier_0_goal_0.csv"
    row = {column: "0" for column in legacy_header}
    row.update({
        "goal_id": "0",
        "resource_tier": "0",
        "biscuit_id": "5",
        "matched_at_switch": "2",
        "terminal_reason": "2",
        "decision_step": "0",
        "progress": "0.5",
        "fixed_slot_mask": "3",
        "slot0_opt_idx": "5",
        "slot0_value": "6.0",
        "slot1_opt_idx": "5",
        "slot1_value": "6.0",
        "biscuit_score": "100",
    })
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=legacy_header)
        writer.writeheader()
        writer.writerow(row)
    with pytest.raises(ValueError, match="header mismatch"):
        aggregate_file(str(path), schema_kind="fixed")
    frame = aggregate_file(
        str(path), schema_kind="fixed", allow_legacy_fixed=True
    )
    assert bool(frame.loc[0, "fixed_slot_integrity"]) is True


def test_q1_fixed_aggregate_rejects_invalid_new_policy_version(tmp_path):
    import csv

    path = tmp_path / "fixed_1_tier_0_goal_0.csv"
    header = expected_header("fixed")
    row = {column: "0" for column in header}
    row.update({
        "goal_id": "0",
        "resource_tier": "0",
        "biscuit_id": "8",
        "matched_at_switch": "1",
        "terminal_reason": "2",
        "decision_step": "0",
        "progress": "0.25",
        "fixed_slot_mask": "1",
        "fixed_slot_policy_version": "0",
        "slot0_opt_idx": "5",
        "slot0_value": "6.0",
        "biscuit_score": "100",
    })
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerow(row)
    with pytest.raises(ValueError, match="unsupported fixed_slot_policy_version"):
        aggregate_file(str(path), schema_kind="fixed")


def test_q1_reader_rebuilds_wilson_ci_from_counts_when_stored_bounds_are_bad(tmp_path):
    frame = _q1_rows()
    frame["success_ci95_low"] = 0.99
    frame["success_ci95_high"] = 0.01
    path = tmp_path / "q1_bad_stored_ci.csv"
    write_analysis_csv(frame, path, "q1")
    loaded = read_q1_summary(path)
    for _, row in loaded.iterrows():
        expected_rate = row["success_count"] / row["biscuit_count"]
        assert row["success_rate"] == pytest.approx(expected_rate)
        assert row["success_ci95_low"] <= expected_rate <= row["success_ci95_high"]

def _q2_episode_points():
    rows = []
    for source, go_base, stop_base in (
        ("general", 3.0, 2.0),
        ("fixed_1", 2.0, 2.5),
        ("fixed_2", 1.0, 2.2),
    ):
        for i in range(4):
            rows.append({
                "source": source,
                "resource_tier": 0,
                "goal_id": 0,
                "episode_id": f"{source}-{i}",
                "remaining_resource_ratio": 0.525,
                "mean_q_go": go_base + i * 0.1,
                "mean_q_stop": stop_base + i * 0.05,
                "decisions": 2,
            })
    return pd.DataFrame(rows)


def test_q2_pools_general_fixed1_fixed2_into_one_curve(tmp_path):
    from q2_regression import summarize_curve

    summary = summarize_curve(
        _q2_episode_points(), min_episodes=2, n_boot=500, seed=42
    )
    assert len(summary) == 1
    row = summary.iloc[0]
    assert "source" not in summary.columns
    assert row["episodes"] == 12
    assert row["decisions"] == 24
    assert row["general_episodes"] == 4
    assert row["fixed_1_episodes"] == 4
    assert row["fixed_2_episodes"] == 4
    assert row["mean_q_go"] == pytest.approx(2.15)
    assert row["mean_q_stop"] == pytest.approx(2.308333333333333)
    assert row["mean_q_margin"] == pytest.approx(-0.158333333333333)
    assert row["mean_q_go_normalized"] == pytest.approx(2.15 / 8.1)
    assert row["mean_q_stop_normalized"] == pytest.approx(2.308333333333333 / 8.1)
    expected_feynman = np.sqrt(0.525) / (np.sqrt(0.525) + 1.0)
    assert row["mean_feynman_threshold"] == pytest.approx(expected_feynman)
    assert bool(row["meets_min_episodes"]) is True

    path = tmp_path / "q2_go_stop.csv"
    write_analysis_csv(summary, path, "q2")
    loaded = read_q2_summary(path)
    assert loaded.loc[0, "remaining_resource_ratio"] == pytest.approx(0.525)
    out = tmp_path / "q2_go_stop.png"
    plot_q2(loaded, str(out))
    assert out.exists() and out.stat().st_size > 0


def test_q2_episode_bootstrap_is_batched_and_reproducible():
    from q2_regression import _paired_bootstrap_ci

    q_go = np.asarray([1.0, 2.0, 3.0, 4.0, 5.0])
    q_stop = np.asarray([2.0, 2.0, 2.0, 2.0, 2.0])
    a = _paired_bootstrap_ci(
        q_go, q_stop, 300, np.random.default_rng(7), max_elements=5
    )
    b = _paired_bootstrap_ci(
        q_go, q_stop, 300, np.random.default_rng(7), max_elements=500_000
    )
    assert a == pytest.approx(b)
    assert a[0] <= np.mean(q_go) <= a[1]
    assert a[4] <= np.mean(q_go - q_stop) <= a[5]


def test_q2_reader_rejects_duplicate_curve_points_and_bad_source_counts(tmp_path):
    from q2_regression import summarize_curve

    summary = summarize_curve(
        _q2_episode_points(), min_episodes=2, n_boot=100, seed=42
    )
    duplicated = pd.concat([summary, summary], ignore_index=True)
    duplicate_path = tmp_path / "q2_duplicate.csv"
    write_analysis_csv(duplicated, duplicate_path, "q2")
    with pytest.raises(ValueError, match="duplicate Q2 summary keys"):
        read_q2_summary(duplicate_path)

    bad_counts = summary.copy()
    bad_counts.loc[0, "fixed_2_episodes"] -= 1
    bad_path = tmp_path / "q2_bad_counts.csv"
    write_analysis_csv(bad_counts, bad_path, "q2")
    with pytest.raises(ValueError, match="episode counts must sum"):
        read_q2_summary(bad_path)


def test_q2_reader_rejects_resource_ratio_outside_unit_interval(tmp_path):
    from q2_regression import summarize_curve

    summary = summarize_curve(
        _q2_episode_points(), min_episodes=2, n_boot=100, seed=42
    )
    summary["remaining_resource_ratio"] = 1.25
    path = tmp_path / "q2_bad_ratio.csv"
    write_analysis_csv(summary, path, "q2")
    with pytest.raises(ValueError, match="within \\[0, 1\\]"):
        read_q2_summary(path)


def test_q2_reader_requires_feynman_formula_on_resource_ratio(tmp_path):
    from q2_regression import summarize_curve

    summary = summarize_curve(
        _q2_episode_points(), min_episodes=2, n_boot=100, seed=42
    )
    summary.loc[0, "mean_feynman_threshold"] = 0.5
    path = tmp_path / "q2_bad_feynman.csv"
    write_analysis_csv(summary, path, "q2")
    with pytest.raises(ValueError, match="Feynman threshold must be"):
        read_q2_summary(path)
