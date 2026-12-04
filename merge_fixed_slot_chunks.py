#!/usr/bin/env python3
"""Validate and merge the two initial-match groups without dropping observations."""
from __future__ import annotations
import argparse, csv, os
from pathlib import Path

POLICIES = ("fixed_1_slot", "fixed_2_slots")

def parse_list(value: str) -> list[int]:
    values=[int(x.strip()) for x in value.split(",") if x.strip()]
    if not values or len(values)!=len(set(values)):
        raise argparse.ArgumentTypeError("expected a non-empty unique comma-separated list")
    return values

def merge_one(src: Path, dst: Path, tier: int, goal: int, chunks: list[int],
              chunk_size: int, policy: str, expected_header: list[str] | None):
    policy_label = "fixed_1" if policy == "fixed_1_slot" else "fixed_2"
    output=dst/f"{policy_label}_tier_{tier}_goal_{goal}.csv"
    temp=output.with_suffix(output.suffix+".tmp")
    total=0
    try:
        with temp.open("w",newline="",encoding="utf-8") as out:
            writer=None
            for chunk in chunks:
                path=src/f"exp_{policy}_tier_{tier}_goal_{goal}_chunk_{chunk}.csv"
                if not path.is_file() or path.stat().st_size==0:
                    raise SystemExit(f"Missing or empty chunk: {path}")
                start,end=chunk*chunk_size,(chunk+1)*chunk_size
                seen=set(); initial={}
                with path.open(newline="",encoding="utf-8-sig") as handle:
                    reader=csv.DictReader(handle)
                    header=reader.fieldnames
                    if not header: raise SystemExit(f"Missing CSV header: {path}")
                    if expected_header is None: expected_header=header
                    elif header!=expected_header: raise SystemExit(f"Schema mismatch: {path}")
                    required={"resource_tier","goal_id","biscuit_id","fixed_slot_mask","decision_step","matched_count","best_action"}
                    if not required.issubset(header): raise SystemExit(f"Missing columns in {path}: {required-set(header)}")
                    if writer is None:
                        writer=csv.DictWriter(out,fieldnames=expected_header); writer.writeheader()
                    for row in reader:
                        tier_id,goal_id,bid=int(row["resource_tier"]),int(row["goal_id"]),int(row["biscuit_id"])
                        if (tier_id,goal_id)!=(tier,goal): raise SystemExit(f"Wrong tier/goal in {path}")
                        if not start<=bid<end: raise SystemExit(f"biscuit_id {bid} outside chunk range in {path}")
                        mask=int(row["fixed_slot_mask"])
                        if mask<0 or mask>=16 or mask.bit_count() not in (1,2):
                            raise SystemExit(f"Invalid initial success mask {mask} in {path}")
                        if int(row["decision_step"])==0:
                            initial[bid]=(int(row["matched_count"]),mask.bit_count())
                        seen.add(bid)
                        writer.writerow(row)  # Duplicate observations are intentional.
                expected=set(range(start,end))
                if seen!=expected: raise SystemExit(f"{path}: ID coverage mismatch; missing={len(expected-seen)}, extra={len(seen-expected)}")
                if set(initial)!=expected: raise SystemExit(f"{path}: missing initial decision rows")
                required_matches=2 if policy=="fixed_2_slots" else 1
                if any(a!=required_matches or b!=required_matches for a,b in initial.values()):
                    raise SystemExit(f"{path}: initial matched count/mask does not match {policy}")
                total+=sum(1 for _ in path.open(encoding="utf-8-sig"))-1
        os.replace(temp,output)
    except BaseException:
        temp.unlink(missing_ok=True); raise
    return total,expected_header

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--tier",type=int,required=True)
    p.add_argument("--goals",type=parse_list,required=True)
    p.add_argument("--chunks",type=parse_list,required=True)
    p.add_argument("--chunk-size",type=int,required=True)
    a=p.parse_args()
    if not 0<=a.tier<=4 or a.chunk_size<=0: p.error("tier must be 0..4 and chunk-size positive")
    a.output_dir.mkdir(parents=True,exist_ok=True)
    header=None; grand=0
    for policy in POLICIES:
        for goal in a.goals:
            n,header=merge_one(a.input_dir,a.output_dir,a.tier,goal,a.chunks,a.chunk_size,policy,header)
            grand+=n
            print(f"Validated {policy}, goal={goal}: {n} observations")
    print(f"Merged {len(POLICIES)*len(a.goals)*len(a.chunks)} chunks; retained {grand} observations.")

if __name__=="__main__": main()
