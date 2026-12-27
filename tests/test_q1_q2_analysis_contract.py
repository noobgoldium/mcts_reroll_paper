import numpy as np
import pandas as pd
import pytest

from analysis_io import (
    feynman_threshold,
    read_q1_summary,
    read_q2_summary,
    write_analysis_csv,
)
from plot_results import plot_q1, plot_q2
from q2_regression import summarize_curve


def _q1_rows():
    rows = []
    for group, rate in (("switch_1", 0.72), ("switch_2", 0.81)):
        rows.append({
            "goal_id": 0,
            "resource_tier": 0,
            "comparison_group": group,
            "biscuit_count": 100,
            "success_rate": rate,
            "success_ci95_low": rate - 0.05,
            "success_ci95_high": rate + 0.05,
            "bg_spent_mean": 100.0,
            "bg_spent_ci95_low": 90.0,
            "bg_spent_ci95_high": 110.0,
            "bl_spent_mean": 50.0,
            "bl_spent_ci95_low": 45.0,
            "bl_spent_ci95_high": 55.0,
            "score_mean": 0.9,
        })
    return pd.DataFrame(rows)


def test_q1_v2_roundtrip_and_plot(tmp_path):
    path = tmp_path / "q1.csv"
    write_analysis_csv(_q1_rows(), path, "q1")
    loaded = read_q1_summary(path)
    assert set(loaded["comparison_group"]) == {"switch_1", "switch_2"}
    out = tmp_path / "q1.png"
    plot_q1(loaded, str(out))
    assert out.exists() and out.stat().st_size > 0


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
