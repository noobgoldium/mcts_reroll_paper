#!/usr/bin/env python3
"""Tests for merge_common / merge_mcts_chunks / merge_fixed_slot_chunks.

Run:  python tests/test_merge_common.py
Optional byte-for-byte regression against the pre-refactor scripts:
  OLD_MERGE_DIR=<dir with old merge_mcts_chunks.py / merge_fixed_slot_chunks.py> \
      python tests/test_merge_common.py
"""
from __future__ import annotations

import csv
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OLD_DIR = os.environ.get("OLD_MERGE_DIR")
STATS = ["q_light_0", "q_light_1", "q_light_2", "q_light_3", "visits_general",
         "visits_light_0", "visits_light_1", "visits_light_2", "visits_light_3",
         "visits_stop", "legal_mask"]
BASE = ["resource_tier", "goal_id", "biscuit_id", "rng_seed", "decision_step",
        "terminal_reason", "best_action", "matched_count"]
CHUNK_SIZE = 2


def stat_cols(best: int, legal: int = 0b100111) -> dict:
    """Stats for a decision row whose best action is ``best`` (visited)."""
    visits = [0] * 6
    visits[best] = 7
    d = {c: "" for c in STATS[:4]}
    if 1 <= best <= 4:
        d[f"q_light_{best - 1}"] = "0.25"
    d.update(zip(STATS[4:10], visits))
    d["legal_mask"] = legal | (1 << best)
    return d


def rows_for(ids, tier=0, goal=0, stats=False, fixed=None, init_match=1):
    out = []
    for bid in ids:
        for step, (term, best) in enumerate([(0, 2), (0, 5), (1, -1)]):
            r = {"resource_tier": tier, "goal_id": goal, "biscuit_id": bid,
                 "rng_seed": 11 + bid, "decision_step": step,
                 "terminal_reason": term, "best_action": best,
                 "matched_count": init_match}
            if fixed is not None:
                r["fixed_slot_mask"] = fixed
            if stats:
                r.update(stat_cols(best) if term == 0 else
                         {**{c: "" for c in STATS[:4]}, **{c: 0 for c in STATS[4:]}})
            out.append(r)
        out.append(dict(out[-3]))  # duplicate observation must be preserved
    return out


def header_for(stats=False, fixed=False):
    h = list(BASE)
    if fixed:
        h.insert(4, "fixed_slot_mask")
    return h + (STATS if stats else [])


def write_csv(path: Path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)


def make_general(root: Path, stats=False, goals=(0,), tier=0):
    for g in goals:
        for chunk in (0, 1):
            ids = range(chunk * CHUNK_SIZE, (chunk + 1) * CHUNK_SIZE)
            write_csv(root / f"biscuit_tier_{tier}_goal_{g}_chunk_{chunk}.csv",
                      header_for(stats), rows_for(ids, tier, g, stats))


def make_fixed(root: Path, stats=False, goals=(0,), tier=0):
    for policy, n in (("fixed_1_slot", 1), ("fixed_2_slots", 2)):
        mask = 0b0001 if n == 1 else 0b0011
        for g in goals:
            for chunk in (0, 1):
                ids = range(chunk * CHUNK_SIZE, (chunk + 1) * CHUNK_SIZE)
                write_csv(root / f"exp_{policy}_tier_{tier}_goal_{g}_chunk_{chunk}.csv",
                          header_for(stats, True),
                          rows_for(ids, tier, g, stats, fixed=mask, init_match=n))


def run(script: str, src: Path, dst: Path, goals="0", script_dir=ROOT, tier=0):
    return subprocess.run(
        [sys.executable, str(script_dir / script), "--input-dir", str(src),
         "--output-dir", str(dst), "--tier", str(tier), "--goals", goals,
         "--chunks", "0,1", "--chunk-size", str(CHUNK_SIZE)],
        capture_output=True, text=True)


def mutate(path: Path, fn):
    with path.open(newline="") as f:
        r = csv.DictReader(f)
        header, rows = r.fieldnames, list(r)
    header, rows = fn(header, rows)
    write_csv(path, header, rows)


class MergeTests(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.tmp = Path(self._t.name)
        self.src, self.dst = self.tmp / "src", self.tmp / "dst"

    def tearDown(self):
        self._t.cleanup()

    def assertFails(self, res, text=None):
        self.assertNotEqual(res.returncode, 0, res.stdout)
        if text:
            self.assertIn(text, res.stderr)
        leftovers = list(self.dst.glob("*.tmp")) if self.dst.exists() else []
        self.assertEqual(leftovers, [], "tmp file left behind")

    # ---- success paths --------------------------------------------------
    def test_general_legacy_and_new_ok(self):
        for stats in (False, True):
            with self.subTest(stats=stats):
                make_general(self.src, stats=stats, goals=(0, 1))
                res = run("merge_mcts_chunks.py", self.src, self.dst, "0,1")
                self.assertEqual(res.returncode, 0, res.stderr)
                out = self.dst / "biscuit_tier_0_goal_0_merged.csv"
                with out.open(newline="") as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 4 * 4)  # duplicates preserved
                self.assertEqual(self.dst.glob("*.tmp").__next__ if False else
                                 list(self.dst.glob("*.tmp")), [])

    def test_fixed_legacy_and_new_ok(self):
        for stats in (False, True):
            with self.subTest(stats=stats):
                make_fixed(self.src, stats=stats)
                res = run("merge_fixed_slot_chunks.py", self.src, self.dst)
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertTrue((self.dst / "fixed_1_tier_0_goal_0.csv").is_file())
                self.assertTrue((self.dst / "fixed_2_tier_0_goal_0.csv").is_file())

    @unittest.skipUnless(OLD_DIR, "set OLD_MERGE_DIR for byte-identical regression")
    def test_byte_identical_with_old_scripts(self):
        old = Path(OLD_DIR)
        for name, maker, script, outs in (
            ("general", make_general, "merge_mcts_chunks.py",
             ["biscuit_tier_0_goal_0_merged.csv", "biscuit_tier_0_goal_1_merged.csv"]),
            ("fixed", make_fixed, "merge_fixed_slot_chunks.py",
             ["fixed_1_tier_0_goal_0.csv", "fixed_2_tier_0_goal_0.csv"]),
        ):
            for stats in (False, True):
                src = self.tmp / f"{name}{stats}_src"
                maker(src, stats=stats, **({"goals": (0, 1)} if name == "general" else {}))
                goals = "0,1" if name == "general" else "0"
                a = run(script, src, self.tmp / f"{name}{stats}_new", goals)
                b = run(script, src, self.tmp / f"{name}{stats}_old", goals, script_dir=old)
                self.assertEqual(a.returncode, 0, a.stderr)
                self.assertEqual(b.returncode, 0, b.stderr)
                self.assertEqual(a.stdout.replace(str(self.tmp / f"{name}{stats}_new"), "D"),
                                 b.stdout.replace(str(self.tmp / f"{name}{stats}_old"), "D"))
                for o in outs:
                    p_new = self.tmp / f"{name}{stats}_new" / o
                    p_old = self.tmp / f"{name}{stats}_old" / o
                    if p_old.exists():
                        self.assertEqual(p_new.read_bytes(), p_old.read_bytes(), o)

    # ---- shared failures -------------------------------------------------
    def test_missing_chunk(self):
        make_general(self.src)
        (self.src / "biscuit_tier_0_goal_0_chunk_1.csv").unlink()
        self.assertFails(run("merge_mcts_chunks.py", self.src, self.dst), "Missing or empty")

    def test_wrong_tier_and_goal(self):
        for key in ("resource_tier", "goal_id"):
            with self.subTest(key=key):
                make_general(self.src)
                mutate(self.src / "biscuit_tier_0_goal_0_chunk_0.csv",
                       lambda h, r: (h, [{**x, key: 3} for x in r]))
                self.assertFails(run("merge_mcts_chunks.py", self.src, self.dst), "Wrong tier/goal")

    def test_id_out_of_range(self):
        make_general(self.src)
        mutate(self.src / "biscuit_tier_0_goal_0_chunk_0.csv",
               lambda h, r: (h, r[:-1] + [{**r[-1], "biscuit_id": 99}]))
        self.assertFails(run("merge_mcts_chunks.py", self.src, self.dst), "outside chunk")

    def test_missing_id(self):
        make_general(self.src)
        mutate(self.src / "biscuit_tier_0_goal_0_chunk_0.csv",
               lambda h, r: (h, [x for x in r if x["biscuit_id"] != "1"]))
        self.assertFails(run("merge_mcts_chunks.py", self.src, self.dst), "incomplete")

    def test_schema_mismatch_and_legacy_new_mix(self):
        make_general(self.src)
        write_csv(self.src / "biscuit_tier_0_goal_0_chunk_1.csv", header_for(True),
                  rows_for(range(2, 4), stats=True))
        self.assertFails(run("merge_mcts_chunks.py", self.src, self.dst), "schema mismatch")

    # ---- action-stat column checks ----------------------------------------
    def _stats_case(self, fn, text):
        make_general(self.src, stats=True)
        mutate(self.src / "biscuit_tier_0_goal_0_chunk_0.csv", fn)
        self.assertFails(run("merge_mcts_chunks.py", self.src, self.dst), text)

    def test_partial_stat_columns(self):
        def drop(h, r):
            h = [c for c in h if c != "legal_mask"]
            return h, [{k: v for k, v in x.items() if k != "legal_mask"} for x in r]
        make_general(self.src, stats=True)
        for chunk in (0, 1):
            mutate(self.src / f"biscuit_tier_0_goal_0_chunk_{chunk}.csv", drop)
        self.assertFails(run("merge_mcts_chunks.py", self.src, self.dst), "Partial action-stat")

    def test_stat_columns_wrong_order(self):
        def swap(h, r):
            h = list(h)
            h[-1], h[-2] = h[-2], h[-1]
            return h, r
        make_general(self.src, stats=True)
        for chunk in (0, 1):
            mutate(self.src / f"biscuit_tier_0_goal_0_chunk_{chunk}.csv", swap)
        self.assertFails(run("merge_mcts_chunks.py", self.src, self.dst), "documented order")

    def test_negative_visits(self):
        self._stats_case(lambda h, r: (h, [{**r[0], "visits_stop": -1}] + r[1:]), "Negative visit")

    def test_non_integer_visits(self):
        self._stats_case(lambda h, r: (h, [{**r[0], "visits_general": "x"}] + r[1:]), "Invalid visits")

    def test_q_nonempty_with_zero_visits(self):
        self._stats_case(lambda h, r: (h, [{**r[0], "q_light_3": "0.5"}] + r[1:]), "visits_light_3=0")

    def test_q_empty_with_visits(self):
        # row 0 has best_action=2 -> visits_light_1>0 and q_light_1 set; blank it
        self._stats_case(lambda h, r: (h, [{**r[0], "q_light_1": ""}] + r[1:]), "not numeric")

    def test_legal_mask_range(self):
        self._stats_case(lambda h, r: (h, [{**r[0], "legal_mask": 64}] + r[1:]), "outside 0..63")

    def test_best_action_not_legal(self):
        self._stats_case(lambda h, r: (h, [{**r[0], "legal_mask": 0}] + r[1:]), "not set in legal_mask")

    def test_best_action_zero_visits(self):
        self._stats_case(
            lambda h, r: (h, [{**r[0], "visits_light_1": 0, "q_light_1": ""}] + r[1:]),
            "zero visits")

    # ---- fixed-slot specific -----------------------------------------------
    def test_fixed_bad_mask(self):
        for bad in (0, 7, 16):
            with self.subTest(mask=bad):
                make_fixed(self.src)
                mutate(self.src / "exp_fixed_1_slot_tier_0_goal_0_chunk_0.csv",
                       lambda h, r: (h, [{**x, "fixed_slot_mask": bad} for x in r]))
                self.assertFails(run("merge_fixed_slot_chunks.py", self.src, self.dst), "success mask")

    def test_fixed_wrong_initial_match(self):
        make_fixed(self.src)
        mutate(self.src / "exp_fixed_2_slots_tier_0_goal_0_chunk_0.csv",
               lambda h, r: (h, [{**x, "matched_count": 1} if x["decision_step"] == "0" else x
                                 for x in r]))
        self.assertFails(run("merge_fixed_slot_chunks.py", self.src, self.dst), "does not match")

    def test_fixed_missing_required_column(self):
        make_fixed(self.src)
        for pol in ("fixed_1_slot", "fixed_2_slots"):
            for chunk in (0, 1):
                mutate(self.src / f"exp_{pol}_tier_0_goal_0_chunk_{chunk}.csv",
                       lambda h, r: ([c for c in h if c != "matched_count"],
                                     [{k: v for k, v in x.items() if k != "matched_count"} for x in r]))
        self.assertFails(run("merge_fixed_slot_chunks.py", self.src, self.dst), "Missing columns")

    def test_fixed_missing_initial_rows(self):
        make_fixed(self.src)
        mutate(self.src / "exp_fixed_1_slot_tier_0_goal_0_chunk_0.csv",
               lambda h, r: (h, [x for x in r if not (x["biscuit_id"] == "0" and x["decision_step"] == "0")]))
        self.assertFails(run("merge_fixed_slot_chunks.py", self.src, self.dst), "missing initial")

    def test_failed_merge_keeps_previous_output(self):
        make_general(self.src)
        self.assertEqual(run("merge_mcts_chunks.py", self.src, self.dst).returncode, 0)
        out = self.dst / "biscuit_tier_0_goal_0_merged.csv"
        before = out.read_bytes()
        mutate(self.src / "biscuit_tier_0_goal_0_chunk_1.csv",
               lambda h, r: (h, [x for x in r if x["biscuit_id"] != "3"]))
        self.assertFails(run("merge_mcts_chunks.py", self.src, self.dst))
        self.assertEqual(out.read_bytes(), before)


if __name__ == "__main__":
    unittest.main(verbosity=1)
