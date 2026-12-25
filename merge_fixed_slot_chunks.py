#!/usr/bin/env python3
"""Validate and merge the two initial-match groups without dropping observations."""
from __future__ import annotations

import argparse
from pathlib import Path

from merge_common import ChunkValidator, merge_chunk_files, parse_int_list

POLICIES = ("fixed_1_slot", "fixed_2_slots")
FIXED_REQUIRED = {
    "resource_tier", "goal_id", "biscuit_id", "fixed_slot_mask",
    "decision_step", "matched_count", "best_action",
}


class FixedSlotValidator(ChunkValidator):
    """fixed_slot_mask popcount and initial matched count must follow the policy."""

    def __init__(self, policy: str) -> None:
        self.required_matches = 2 if policy == "fixed_2_slots" else 1
        self.policy = policy
        self.initial: dict[int, tuple[int, int]] = {}

    def on_chunk_start(self, path: Path, header: list[str]) -> None:
        if not FIXED_REQUIRED.issubset(header):
            raise SystemExit(f"Missing columns in {path}: {FIXED_REQUIRED - set(header)}")
        self.initial = {}

    def on_row(self, row: dict, path: Path) -> None:
        mask = int(row["fixed_slot_mask"])
        if mask < 0 or mask >= 16 or mask.bit_count() not in (1, 2):
            raise SystemExit(f"Invalid initial success mask {mask} in {path}")
        if int(row["decision_step"]) == 0:
            self.initial[int(row["biscuit_id"])] = (int(row["matched_count"]), mask.bit_count())

    def on_chunk_end(self, path: Path, biscuit_ids: set[int]) -> None:
        if set(self.initial) != biscuit_ids:
            raise SystemExit(f"{path}: missing initial decision rows")
        if any(a != self.required_matches or b != self.required_matches
               for a, b in self.initial.values()):
            raise SystemExit(f"{path}: initial matched count/mask does not match {self.policy}")


def merge_one(src: Path, dst: Path, tier: int, goal: int, chunks: list[int],
              chunk_size: int, policy: str, expected_header: list[str] | None):
    policy_label = "fixed_1" if policy == "fixed_1_slot" else "fixed_2"
    output = dst / f"{policy_label}_tier_{tier}_goal_{goal}.csv"
    chunk_paths = [
        (chunk, src / f"exp_{policy}_tier_{tier}_goal_{goal}_chunk_{chunk}.csv")
        for chunk in chunks
    ]
    return merge_chunk_files(
        chunk_paths=chunk_paths,
        output=output,
        tier=tier,
        goal=goal,
        chunk_size=chunk_size,
        expected_header=expected_header,
        schema_kind="fixed",
        validator=FixedSlotValidator(policy),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--tier", type=int, required=True)
    p.add_argument("--goals", type=parse_int_list, required=True)
    p.add_argument("--chunks", type=parse_int_list, required=True)
    p.add_argument("--chunk-size", type=int, required=True)
    a = p.parse_args()
    if not 0 <= a.tier <= 4 or a.chunk_size <= 0:
        p.error("tier must be 0..4 and chunk-size positive")
    a.output_dir.mkdir(parents=True, exist_ok=True)
    header = None
    grand = 0
    for policy in POLICIES:
        for goal in a.goals:
            n, header = merge_one(a.input_dir, a.output_dir, a.tier, goal, a.chunks,
                                  a.chunk_size, policy, header)
            grand += n
            print(f"Validated {policy}, goal={goal}: {n} observations")
    print(f"Merged {len(POLICIES)*len(a.goals)*len(a.chunks)} chunks; retained {grand} observations.")


if __name__ == "__main__":
    main()
