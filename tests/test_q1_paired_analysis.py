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
    for slot in range(4):
        row[f"initial_opt{slot}"] = str(slot)
        row[f"initial_val{slot}"] = f"{3.0 + slot:.1f}"
        row[f"final_opt{slot}"] = str(slot)
        row[f"final_val{slot}"] = f"{3.1 + slot:.1f}"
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
    assert paired.iloc[0]["n_pairs"] == 3
    assert paired.iloc[0]["paired_success_difference_b_minus_a"] == pytest.approx(1 / 3)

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
