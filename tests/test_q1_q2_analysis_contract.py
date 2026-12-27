import numpy as np
import pandas as pd
import pytest

from analysis_io import (
    feynman_threshold,
    read_q1_summary,
    read_q2_summary,
    write_analysis_csv,
)
from mcts_csv_schema import (
    FIXED_HEADER, LEGACY_FIXED_HEADER, expected_header, validate_header,
)
from plot_results import plot_q1, plot_q1_progress, plot_q2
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
            "goal_progress_mean": 0.60 if group == "switch_1" else 0.75,
            "goal_progress_ci95_low": 0.56 if group == "switch_1" else 0.71,
            "goal_progress_ci95_high": 0.64 if group == "switch_1" else 0.79,
            "goal_quality_progress_mean": 0.55 if group == "switch_1" else 0.70,
            "goal_quality_progress_ci95_low": 0.51 if group == "switch_1" else 0.66,
            "goal_quality_progress_ci95_high": 0.59 if group == "switch_1" else 0.74,
            "reward_version": 2,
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



def test_q1_reader_rebuilds_success_wilson_ci_from_counts(tmp_path):
    frame = _q1_rows()
    # Simulate a stale/bad CI from an earlier analysis run. Counts and totals
    # are authoritative, so the reader must regenerate the Wilson bounds.
    frame["success_ci95_low"] = 0.99
    frame["success_ci95_high"] = 0.01
    path = tmp_path / "q1_stale_ci.csv"
    write_analysis_csv(frame, path, "q1")
    loaded = read_q1_summary(path)
    for _, row in loaded.iterrows():
        expected = row["success_count"] / row["biscuit_count"]
        assert row["success_rate"] == pytest.approx(expected)
        assert row["success_ci95_low"] <= expected <= row["success_ci95_high"]
        assert row["success_ci95_low"] < row["success_ci95_high"]


def test_q1_reader_tolerates_only_serialization_scale_ci_inversion(tmp_path):
    frame = _q1_rows().drop(columns=["success_count"])
    rate = float(frame.loc[0, "success_rate"])
    frame.loc[0, "success_ci95_low"] = rate + 1e-9
    frame.loc[0, "success_ci95_high"] = rate + 0.1
    path = tmp_path / "q1_rounding_ci.csv"
    write_analysis_csv(frame, path, "q1")
    loaded = read_q1_summary(path)
    assert loaded.loc[0, "success_ci95_low"] <= loaded.loc[0, "success_rate"]


def test_q1_reader_rejects_material_ci_inversion_without_counts(tmp_path):
    frame = _q1_rows().drop(columns=["success_count"])
    frame.loc[0, "success_ci95_low"] = 0.99
    frame.loc[0, "success_ci95_high"] = 0.01
    path = tmp_path / "q1_invalid_ci.csv"
    write_analysis_csv(frame, path, "q1")
    with pytest.raises(ValueError, match="invalid rows"):
        read_q1_summary(path)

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
    header = expected_header("general")
    rows = []
    for step, progress, score in ((0, 0.25, 80.0), (1, 0.75, 120.0)):
        row = {column: "0" for column in header}
        row.update({
            "progress": str(progress),
            "goal_quality_progress": str(progress),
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
    # reward-v2 = 8 * goal_quality_progress + completion_bonus + score_bonus
    assert biscuits.loc[0, "mcts_reward"] == pytest.approx(6.06)

    biscuits["source"] = "general"
    summary = analyze(biscuits, n_boot=0, seed=42)
    assert int(summary.loc[0, "success_count"]) == 0
    assert int(summary.loc[0, "partial_progress_count"]) == 1
    assert summary.loc[0, "goal_progress_mean"] == pytest.approx(0.75)
    assert summary.loc[0, "goal_quality_progress_mean"] == pytest.approx(0.75)
    assert int(summary.loc[0, "reward_version"]) == 2
    assert summary.loc[0, "mcts_reward_mean"] == pytest.approx(6.06)



def test_q1_reward_v2_awards_fractional_credit_below_required_tier(tmp_path):
    import csv

    path = tmp_path / "biscuit_tier_0_goal_0.csv"
    header = expected_header("general")
    row = {column: "0" for column in header}
    row.update({
        "progress": "0.0",
        "goal_quality_progress": "0.5",
        "goal_id": "0",
        "resource_tier": "0",
        "biscuit_id": "101",
        "matched_at_switch": "1",
        "goal_achieved": "0",
        "terminal_reason": "2",
        "decision_step": "0",
        "biscuit_score": "120",
    })
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerow(row)

    result = aggregate_file(str(path), schema_kind="general")
    assert result.loc[0, "goal_progress"] == pytest.approx(0.0)
    assert result.loc[0, "goal_quality_progress"] == pytest.approx(0.5)
    assert int(result.loc[0, "reward_version"]) == 2
    assert result.loc[0, "mcts_reward"] == pytest.approx(4.06)


def test_q1_rejects_mixed_reward_versions_within_source_tier_goal():
    rows = [
        {
            "source": "general", "resource_tier": 0, "goal_id": 0,
            "biscuit_id": bid, "matched_at_switch": 1, "goal_achieved": 0,
            "goal_progress": 0.0, "goal_quality_progress": quality,
            "mcts_reward": reward, "reward_version": version,
            "trajectory_complete": True, "underexplored_stop": False,
            "fixed_slot_integrity": True, "bg_spent": 1.0, "bl_spent": 1.0,
            "biscuit_score": 0.0, "best_goal_progress": 0.0,
        }
        for bid, version, quality, reward in (
            (1, 1, np.nan, 0.1),
            (2, 2, 0.2, 1.6),
        )
    ]
    with pytest.raises(ValueError, match="mixed MCTS reward versions"):
        analyze(pd.DataFrame(rows), n_boot=0, seed=42)

def test_q1_analysis_excludes_censored_search_paths(tmp_path):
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
    assert int(result["biscuit_count"]) == 1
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
            "goal_quality_progress": "0.5",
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


def test_q1_loader_skips_legacy_fixed_csv_without_enforcement_version(tmp_path):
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

    frames = _load_source_records(
        str(tmp_path), "fixed_1_tier_*_goal_*.csv", "fixed", "fixed_1"
    )
    assert frames == []


def test_fixed_header_legacy_compatibility_is_explicit_opt_in():
    assert validate_header(
        LEGACY_FIXED_HEADER, "fixed", "legacy-fixed.csv",
        allow_legacy_fixed=True, allow_legacy_reward=True,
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
        str(path), schema_kind="fixed",
        allow_legacy_fixed=True, allow_legacy_reward=True,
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

def _q2_events():
    rows = []
    for source, score in (("general", 0.95), ("fixed_1", 0.80), ("fixed_2", 0.70)):
        for i in range(4):
            n = 9
            reference = float(feynman_threshold(n))
            rows.append({
                "source": source,
                "resource_tier": 0,
                "goal_id": 0,
                "n_light_remaining": n,
                "episode_id": f"{source}-{i}",
                "slot_score_ratio": score + i * 0.001,
                "feynman_reference": reference,
                "difference": score + i * 0.001 - reference,
            })
    return pd.DataFrame(rows)


def test_q2_source_is_part_of_aggregation_key(tmp_path):
    events = _q2_events()
    summary = summarize_curve(
        events,
        ["source", "resource_tier", "goal_id", "n_light_remaining"],
        min_episodes=2,
        n_boot=100,
        seed=42,
    )
    assert set(summary["source"]) == {"general", "fixed_1", "fixed_2"}
    assert len(summary) == 3
    assert summary["mean_slot_score_ratio"].nunique() == 3

    path = tmp_path / "q2.csv"
    write_analysis_csv(summary, path, "q2")
    loaded = read_q2_summary(path)
    assert set(loaded["source"]) == {"general", "fixed_1", "fixed_2"}
    out = tmp_path / "q2.png"
    plot_q2(loaded, str(out))
    assert out.exists() and out.stat().st_size > 0


def test_q2_legacy_file_is_explicitly_tagged(tmp_path):
    frame = _q2_events()
    summary = summarize_curve(
        frame[frame["source"] == "general"].drop(columns=["source"]),
        ["resource_tier", "goal_id", "n_light_remaining"],
        min_episodes=2,
        n_boot=100,
        seed=42,
    )
    path = tmp_path / "q2_legacy.csv"
    summary.to_csv(path, index=False)
    loaded = read_q2_summary(path)
    assert set(loaded["source"]) == {"combined_legacy"}


def test_q2_inconsistent_feynman_reference_is_rejected(tmp_path):
    events = _q2_events()
    summary = summarize_curve(
        events[events["source"] == "general"],
        ["source", "resource_tier", "goal_id", "n_light_remaining"],
        min_episodes=2,
        n_boot=100,
        seed=42,
    )
    summary["mean_feynman_reference"] = 0.123
    path = tmp_path / "q2_bad_reference.csv"
    write_analysis_csv(summary, path, "q2")
    with pytest.raises(ValueError, match="does not match"):
        read_q2_summary(path)


def test_q2_spent_axis_summary_roundtrip_and_plot(tmp_path):
    events = _q2_events()
    # Four observed consumed-count points per source, with the remaining-count
    # reference retained as an event-level mean in the summary.
    events["x_light_spent"] = np.tile(np.arange(1, 5), 3)
    summary = summarize_curve(
        events,
        ["source", "resource_tier", "goal_id", "x_light_spent"],
        min_episodes=2,
        n_boot=100,
        seed=42,
    )
    assert "x_light_spent" in summary.columns
    assert "n_light_remaining" not in summary.columns

    path = tmp_path / "q2_spent.csv"
    write_analysis_csv(summary, path, "q2")
    loaded = read_q2_summary(path)
    assert set(loaded["source"]) == {"general", "fixed_1", "fixed_2"}
    assert loaded["x_light_spent"].tolist() == sorted(loaded["x_light_spent"].tolist())

    out = tmp_path / "q2_spent.png"
    plot_q2(loaded, str(out))
    assert out.exists() and out.stat().st_size > 0


def test_q2_summary_rejects_both_curve_axes(tmp_path):
    events = _q2_events()
    summary = summarize_curve(
        events,
        ["source", "resource_tier", "goal_id", "n_light_remaining"],
        min_episodes=2,
        n_boot=100,
        seed=42,
    )
    summary["x_light_spent"] = 1
    path = tmp_path / "q2_ambiguous.csv"
    with pytest.raises(ValueError, match="exactly one curve axis"):
        write_analysis_csv(summary, path, "q2")
