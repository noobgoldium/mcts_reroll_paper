import csv
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mcts_csv_schema import Q1_COMPARE_HEADER
from q1_policy_analysis import _read_pairs, analyze_pairs, main
from analysis_io import read_q1_summary
from plot_results import plot_q1


def _row(biscuit_id, policy, success):
    threshold = 1 if policy == "Q1-A" else 2
    row = {name: "0" for name in Q1_COMPARE_HEADER}
    row.update({
        "goal_id": "0",
        "resource_tier": "0",
        "biscuit_id": str(biscuit_id),
        "initial_seed": str(10000 + biscuit_id),
        "policy_seed": str(20000 + biscuit_id + threshold),
        "policy": policy,
        "initial_matched": "0",
        "switch_threshold": str(threshold),
        "switch_matched": str(threshold),
        "switch_bl_remaining": "100",
        "switch_reason": "0",
        "goal_achieved": str(success),
        "terminal_reason": "1" if success else "2",
        "bg_initial": "90000",
        "bl_initial": "3000",
        "bg_spent": "100",
        "bl_spent": "200",
        "bg_remaining": "89900",
        "bl_remaining": "2800",
        "reroll_steps": "2",
        "initial_score": "3.0",
        "final_score": "4.0" if success else "3.2",
    })
    matched_count = 4 if success else 2
    for slot in range(4):
        row[f"initial_opt{slot}"] = str(slot)
        row[f"initial_val{slot}"] = f"{3.0 + slot:.1f}"
        row[f"final_opt{slot}"] = "5" if slot < matched_count else "0"
        row[f"final_val{slot}"] = "6.0" if slot < matched_count else "3.1"
    return row


def _write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=Q1_COMPARE_HEADER)
        writer.writeheader()
        writer.writerows(rows)


def test_paired_q1_summary_and_plot(tmp_path):
    rows = []
    for biscuit_id, a, b in ((0, 1, 1), (1, 0, 1), (2, 0, 0)):
        rows.extend([_row(biscuit_id, "Q1-A", a), _row(biscuit_id, "Q1-B", b)])
    source = tmp_path / "q1_policy_tier_0_goal_0_merged.csv"
    _write_csv(source, rows)
    pairs = _read_pairs([str(source)])
    summary, paired = analyze_pairs(pairs, n_boot=200, seed=42)

    assert len(pairs) == 3
    assert set(summary["comparison_group"]) == {"q1_a", "q1_b"}
    assert summary.set_index("comparison_group").loc["q1_a", "success_rate"] == pytest.approx(1 / 3)
    assert summary.set_index("comparison_group").loc["q1_b", "success_rate"] == pytest.approx(2 / 3)
    indexed = summary.set_index("comparison_group")
    assert indexed.loc["q1_a", "goal_progress_mean"] == pytest.approx(2 / 3)
    assert indexed.loc["q1_b", "goal_progress_mean"] == pytest.approx(5 / 6)
    assert indexed.loc["q1_a", "goal_quality_mean"] == pytest.approx(2 / 3)
    assert indexed.loc["q1_b", "goal_quality_mean"] == pytest.approx(5 / 6)
    assert paired.iloc[0]["n_pairs"] == 3
    assert paired.iloc[0]["paired_success_difference_b_minus_a"] == pytest.approx(1 / 3)
    assert paired.iloc[0]["paired_goal_progress_difference_b_minus_a"] == pytest.approx(1 / 6)
    assert paired.iloc[0]["paired_goal_quality_difference_b_minus_a"] == pytest.approx(1 / 6)

    summary_path = tmp_path / "summary.csv"
    paired_path = tmp_path / "paired.csv"
    summary.to_csv(summary_path, index=False)
    # Exercise the public CLI writer as well.
    import subprocess
    result = subprocess.run(
        [sys.executable, str(ROOT / "q1_policy_analysis.py"), str(source),
         "--bootstrap", "200", "--output-prefix", str(tmp_path / "cli_q1")],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    loaded = read_q1_summary(tmp_path / "cli_q1_summary.csv")
    assert set(loaded["comparison_group"]) == {"q1_a", "q1_b"}
    figure = tmp_path / "q1.png"
    plot_q1(loaded, str(figure))
    assert figure.exists() and figure.stat().st_size > 0
    progress_figure = tmp_path / "q1_progress.png"
    from plot_results import plot_q1_progress
    plot_q1_progress(loaded, str(progress_figure))
    assert progress_figure.exists() and progress_figure.stat().st_size > 0
    from plot_results import plot_q1_quality
    quality_figure = tmp_path / "q1_quality.png"
    plot_q1_quality(loaded, str(quality_figure))
    assert quality_figure.exists() and quality_figure.stat().st_size > 0


def test_paired_q1_rejects_missing_policy_row(tmp_path):
    source = tmp_path / "missing.csv"
    _write_csv(source, [_row(0, "Q1-A", 1)])
    with pytest.raises(ValueError, match="lacks an exact Q1-A/Q1-B pair|incomplete Q1 pair"):
        _read_pairs([str(source)])


def test_paired_q1_rejects_different_initial_biscuit(tmp_path):
    a = _row(0, "Q1-A", 1)
    b = _row(0, "Q1-B", 1)
    b["initial_val0"] = "7.5"
    source = tmp_path / "mismatch.csv"
    _write_csv(source, [a, b])
    with pytest.raises(ValueError, match="paired initial state mismatch"):
        _read_pairs([str(source)])


def test_mcnemar_large_discordant_count_is_finite():
    from q1_policy_analysis import _exact_mcnemar_p
    value = _exact_mcnemar_p(10000, 11000)
    assert 0.0 <= value <= 1.0



def test_paired_q1_excludes_pair_when_either_policy_did_not_switch():
    rows = []
    rows.extend([_row(0, "Q1-A", 1), _row(0, "Q1-B", 0)])
    no_switch_a = _row(1, "Q1-A", 1)
    no_switch_a["switch_matched"] = "-1"
    no_switch_a["switch_reason"] = "-1"
    rows.extend([no_switch_a, _row(1, "Q1-B", 1)])
    source = Path("ignored.csv")
    frame_rows = rows

    # Build a compact paired frame using the same fields the CSV reader emits.
    import pandas as pd
    from q1_policy_analysis import analyze_pairs
    records = []
    for biscuit_id in (0, 1):
        a = next(row for row in frame_rows if row["biscuit_id"] == str(biscuit_id) and row["policy"] == "Q1-A")
        b = next(row for row in frame_rows if row["biscuit_id"] == str(biscuit_id) and row["policy"] == "Q1-B")
        records.append({
            "resource_tier": 0,
            "goal_id": 0,
            "success_a": float(a["goal_achieved"]),
            "success_b": float(b["goal_achieved"]),
            "bg_spent_a": float(a["bg_spent"]),
            "bg_spent_b": float(b["bg_spent"]),
            "bl_spent_a": float(a["bl_spent"]),
            "bl_spent_b": float(b["bl_spent"]),
            "final_score_a": float(a["final_score"]),
            "final_score_b": float(b["final_score"]),
            "goal_progress_a": 1.0 if a["goal_achieved"] == "1" else 0.5,
            "goal_progress_b": 1.0 if b["goal_achieved"] == "1" else 0.5,
            "mcts_reward_a": 8.0 if a["goal_achieved"] == "1" else 1.0,
            "mcts_reward_b": 8.0 if b["goal_achieved"] == "1" else 1.0,
            "switch_matched_a": int(a["switch_matched"]),
            "switch_matched_b": int(b["switch_matched"]),
        })
    summary, paired = analyze_pairs(pd.DataFrame(records), n_boot=100, seed=42)
    assert summary["biscuit_count"].tolist() == [1, 1]
    assert summary["excluded_no_switch_pairs"].tolist() == [1, 1]
    assert paired.iloc[0]["n_pairs"] == 1
    assert paired.iloc[0]["excluded_no_switch_pairs"] == 1
