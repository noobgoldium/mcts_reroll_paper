#!/usr/bin/env python3
"""Read-only audit of slot-label semantics, Q values, and slot selection bias.

Sampling is performed per Parquet shard with a bounded, uniform reservoir.
The source CSV schema is taken from mcts_fixed_slots.cpp / mcts_engine.cpp.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PARQUET_SCHEMA_VERSION = b"3"
ACTIONS = ["GENERAL_REROLL", "LIGHT_SLOT_0", "LIGHT_SLOT_1",
           "LIGHT_SLOT_2", "LIGHT_SLOT_3", "STOP"]
QCOLS = ["q_general", "q_light_0", "q_light_1", "q_light_2",
         "q_light_3", "q_stop"]
VISITCOLS = ["visits_general", "visits_light_0", "visits_light_1",
             "visits_light_2", "visits_light_3", "visits_stop"]
REQUIRED = ["best_action", "legal_mask", "state_samples", "terminal_reason",
            "matched_count", "goal_id", "resource_tier", "decision_step",
            "fixed_slot_mask"] + QCOLS + VISITCOLS
SLOT_COLS = [f"slot{s}_{k}" for s in range(4)
             for k in ("opt_idx", "value", "tier", "matched")]


def reservoir_sample(path: Path, limit: int, seed: int) -> tuple[pd.DataFrame, int]:
    """Uniform row sample of eligible rows, bounded by limit, without loading shard."""
    pf = pq.ParquetFile(path)
    metadata = pf.schema_arrow.metadata or {}
    if metadata.get(b"mcts_csv_schema_version") != PARQUET_SCHEMA_VERSION or metadata.get(b"parquet_schema_version") != PARQUET_SCHEMA_VERSION:
        raise RuntimeError(f"{path} is not merged_v3/parquet_v3")
    names = set(pf.schema_arrow.names)
    missing = [c for c in REQUIRED if c not in names]
    missing_slots = [c for c in SLOT_COLS if c not in names]
    if missing or missing_slots:
        raise ValueError(
            f"{path.name}: schema mismatch; missing required={missing}, "
            f"missing slot fields={missing_slots}"
        )

    cols = REQUIRED + SLOT_COLS + [
        c for c in ("progress", "budget_g", "budget_l", "matched_at_switch",
                    "goal_achieved", "best_q", "bl_remaining_at_switch")
        if c in names and c not in REQUIRED
    ]
    rng = np.random.default_rng(seed)
    reservoir = None
    seen = 0

    for batch in pf.iter_batches(batch_size=100_000, columns=cols):
        frame = batch.to_pandas()
        eligible = (
            (pd.to_numeric(frame["state_samples"], errors="coerce") > 0)
            & (pd.to_numeric(frame["terminal_reason"], errors="coerce") == 0)
            & pd.to_numeric(frame["best_action"], errors="coerce").between(0, 5)
        )
        frame = frame.loc[eligible].reset_index(drop=True)
        n = len(frame)
        if not n:
            continue

        if reservoir is None:
            take = min(limit, n)
            reservoir = frame.iloc[:take].copy().reset_index(drop=True)
            seen = n
            if n > take:
                # Algorithm R for the remainder of this first batch.
                for source_i in range(take, n):
                    j = int(rng.integers(0, source_i + 1))
                    if j < limit:
                        reservoir.iloc[j] = frame.iloc[source_i].to_numpy()
            continue

        # Vectorized Algorithm R. If a target index occurs repeatedly in this
        # batch, only its last replacement is retained.
        source_indices = np.arange(n, dtype=np.int64)
        targets = rng.integers(0, seen + source_indices + 1)
        keep = targets < limit
        src = source_indices[keep]
        dst = targets[keep]
        if len(dst):
            order = np.argsort(src)
            src, dst = src[order], dst[order]
            # Last source row wins when multiple rows replace the same slot.
            reverse_unique = np.unique(dst[::-1], return_index=True)[1]
            chosen = np.sort(len(dst) - 1 - reverse_unique)
            src, dst = src[chosen], dst[chosen]
            reservoir.iloc[dst] = frame.iloc[src].to_numpy()
        seen += n

    if reservoir is None:
        return pd.DataFrame(columns=cols), 0
    return reservoir.reset_index(drop=True), seen


def shares(y, n=6):
    c = np.bincount(np.asarray(y, dtype=np.int64), minlength=n)
    return {"counts": c.tolist(),
            "shares": (c / max(c.sum(), 1)).round(6).tolist()}


def group_report(df, key):
    out = {}
    if key not in df:
        return out
    for value, group in df.groupby(key, dropna=False):
        out[str(value)] = {"n": len(group), "label": shares(group.best_action)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet-dir", default="parquet_v3")
    ap.add_argument("--sample-per-file", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--out", default="diagnostics/slot_policy_semantics_v2.json")
    args = ap.parse_args()
    if args.sample_per_file <= 0:
        raise SystemExit("--sample-per-file must be positive")

    root = Path(args.parquet_dir)
    files = sorted(
        p for prefix in ("baseline", "fixed_1", "fixed_2")
        for p in root.glob(f"{prefix}_t*.parquet")
    )
    if not files:
        raise SystemExit(f"No parquet shards under {root}")

    frames, per_file = [], {}
    source_rows = {}
    for i, path in enumerate(files):
        sampled, eligible_count = reservoir_sample(
            path, args.sample_per_file, args.seed + i
        )
        per_file[path.name] = len(sampled)
        source_rows[path.name] = eligible_count
        if len(sampled):
            sampled["source_shard"] = path.stem
            sampled["source_group"] = path.stem.rsplit("_t", 1)[0]
            frames.append(sampled)
        print(
            f"[sample] {path.name}: retained={len(sampled):,} "
            f"eligible_seen={eligible_count:,}", flush=True
        )

    if not frames:
        raise SystemExit("No eligible decision rows found in any Parquet shard")
    df = pd.concat(frames, ignore_index=True)
    y = pd.to_numeric(df.best_action, errors="raise").to_numpy(dtype=np.int64)
    lm = pd.to_numeric(df.legal_mask, errors="coerce").fillna(0).to_numpy(dtype=np.int64)
    legal = ((lm[:, None] >> np.arange(6)) & 1).astype(bool)
    label_legal = legal[np.arange(len(df)), y]

    # Reconstruct the exact six Q values written by the C++ CSV serializer.
    # q_general/q_stop use -1 for unvisited; q_light columns are blank when
    # unvisited. Visit counts are authoritative and prevent -1/placeholder
    # values from entering the argmax comparison.
    q = df[QCOLS].to_numpy(dtype=np.float64, copy=True)
    q[~np.isfinite(q)] = np.nan
    visits = df[VISITCOLS].to_numpy(dtype=np.float64, copy=True)
    visited_legal = legal & np.isfinite(visits) & (visits > 0) & np.isfinite(q)
    q_for_argmax = np.where(visited_legal, q, np.nan)
    has_any_q = visited_legal.any(axis=1)
    qmax = np.full(len(df), np.nan, dtype=np.float64)
    qmax[has_any_q] = np.nanmax(q_for_argmax[has_any_q], axis=1)

    ties = np.zeros(len(df), dtype=bool)
    lowest_max_action = np.full(len(df), -1, dtype=np.int64)
    for row in np.flatnonzero(has_any_q):
        winners = np.flatnonzero(
            visited_legal[row]
            & np.isclose(q[row], qmax[row], rtol=0, atol=1e-7)
        )
        if len(winners):
            ties[row] = len(winners) > 1
            lowest_max_action[row] = int(winners[0])

    label_q = q[np.arange(len(df)), y]
    label_visited = visited_legal[np.arange(len(df)), y]
    label_q_is_max = (
        label_visited & has_any_q
        & np.isclose(label_q, qmax, rtol=0, atol=1e-6)
    )
    tie_order_agree = ties & (lowest_max_action == y)

    matched_cols = [f"slot{s}_matched" for s in range(4)]
    matched_rebuilt = df[matched_cols].fillna(0).sum(axis=1).astype(int)
    matched_stored = pd.to_numeric(df.matched_count, errors="coerce")
    matched_mismatch = matched_stored.notna() & (matched_stored != matched_rebuilt)
    df["matched_n_rebuilt"] = matched_rebuilt

    slot_detail = {}
    for slot in range(4):
        action = slot + 1
        part = pd.DataFrame({
            "selected": (y == action).astype(int),
            "opt_idx": df[f"slot{slot}_opt_idx"],
            "tier": df[f"slot{slot}_tier"],
            "value": df[f"slot{slot}_value"],
            "matched": df[f"slot{slot}_matched"],
            "goal_id": df.goal_id,
            "resource_tier": df.resource_tier,
            "source_group": df.source_group,
            "matched_n": df.matched_n_rebuilt,
        })
        entry = {"overall_selection_rate": float((y == action).mean())}
        for col in ("opt_idx", "tier", "matched", "matched_n",
                    "goal_id", "resource_tier", "source_group"):
            if part[col].notna().any():
                entry["by_" + col] = {
                    str(k): {"n": int(len(g)),
                             "selected_rate": float(g.selected.mean())}
                    for k, g in part.groupby(col, dropna=False)
                }
        if part.value.notna().any():
            try:
                part["value_bin"] = pd.qcut(part.value, 5, duplicates="drop")
                entry["by_value_quantile"] = {
                    str(k): {"n": int(len(g)),
                             "selected_rate": float(g.selected.mean())}
                    for k, g in part.groupby("value_bin", observed=True)
                }
            except ValueError:
                pass
        slot_detail[str(slot)] = entry

    result = {
        "sample": {
            "rows": len(df),
            "sample_per_file": per_file,
            "eligible_rows_seen_per_file": source_rows,
            "sampling": "uniform reservoir per shard; bounded memory per shard",
        },
        "schema_audit": {
            "required_columns": REQUIRED + SLOT_COLS,
            "q_columns": QCOLS,
            "visit_columns": VISITCOLS,
        },
        "action_names": ACTIONS,
        "label_integrity": {
            "label_not_legal": int((~label_legal).sum()),
            "known_mask_rows": int((lm != 0).sum()),
            "label_action_was_visited": int(label_visited.sum()),
            "label_q_is_max_among_legal_visited": int(label_q_is_max.sum()),
            "rows_with_comparable_legal_visited_q": int(has_any_q.sum()),
            "best_action_q_not_max_count": int((has_any_q & ~label_q_is_max).sum()),
            "legal_visited_q_tie_rows": int(ties.sum()),
            "tie_rows_where_label_is_lowest_max_action": int(tie_order_agree.sum()),
            "matched_count_vs_slot_flags_mismatch": int(matched_mismatch.sum()),
            "q_comparison_note": (
                "Only legal actions with visits>0 and finite stored Q are compared. "
                "C++ stores q_general/q_stop=-1 when unvisited and blank q_light values."
            ),
        },
        "label_distribution": {
            "all": shares(y),
            "by_source_group": group_report(df, "source_group"),
            "by_matched_n": group_report(df, "matched_n_rebuilt"),
            "by_decision_step": group_report(df, "decision_step"),
            "by_fixed_slot_mask": group_report(df, "fixed_slot_mask"),
        },
        "slot_conditional_selection": slot_detail,
        "source_semantics": {
            "best_action": (
                "C++ scans legal actions in ascending index, compares child mean Q "
                "(child value / child visits), and updates only when q > best_q."
            ),
            "tie_break": (
                "Exact ties retain the lowest action index because the comparison is strict."
            ),
            "interpretation": (
                "Slot-index skew can arise from MCTS state/search/visit asymmetry or "
                "tie-breaking; this report does not by itself identify the causal source."
            ),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str),
                   encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
