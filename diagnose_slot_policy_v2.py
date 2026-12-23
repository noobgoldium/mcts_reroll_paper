#!/usr/bin/env python3
"""Second-stage, read-only audit of slot-label semantics and Q tie-breaking."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ACTIONS = ["GENERAL_REROLL", "LIGHT_SLOT_0", "LIGHT_SLOT_1",
           "LIGHT_SLOT_2", "LIGHT_SLOT_3", "STOP"]
QCOLS = ["q_general", "q_light_0", "q_light_1", "q_light_2", "q_light_3", "q_stop"]
BASE = ["best_action", "legal_mask", "state_samples", "terminal_reason",
        "resource_tier", "goal_id", "progress", "budget_g", "budget_l",
        "matched_at_switch", "decision_step", "fixed_slot_mask",
        "matched_count", "goal_achieved", "best_q"] + QCOLS
SLOTS = [f"slot{s}_{k}" for s in range(4)
         for k in ("opt_idx", "value", "tier", "matched")]

def sample(path: Path, limit: int, seed: int) -> pd.DataFrame:
    pf = pq.ParquetFile(path)
    cols = [c for c in BASE + SLOTS if c in pf.schema_arrow.names]
    rng = np.random.default_rng(seed)
    batches, total = [], 0
    for b in pf.iter_batches(batch_size=100_000, columns=cols):
        d = b.to_pandas()
        valid = ((d.state_samples > 0) & (d.terminal_reason == 0)
                 & d.best_action.between(0, 5))
        d = d.loc[valid]
        if len(d):
            batches.append(d); total += len(d)
    if not batches:
        return pd.DataFrame(columns=cols)
    d = pd.concat(batches, ignore_index=True)
    if len(d) > limit:
        d = d.iloc[rng.choice(len(d), limit, replace=False)]
    return d.reset_index(drop=True)

def shares(y, n=6):
    c = np.bincount(np.asarray(y, dtype=np.int64), minlength=n)
    return {"counts": c.tolist(), "shares": (c / max(c.sum(), 1)).round(6).tolist()}

def group_report(df, key):
    out = {}
    if key not in df:
        return out
    for value, g in df.groupby(key, dropna=False):
        out[str(value)] = {"n": len(g), "label": shares(g.best_action)}
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet-dir", default="parquet_v2")
    ap.add_argument("--sample-per-file", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--out", default="diagnostics/slot_policy_semantics_v2.json")
    args = ap.parse_args()
    root = Path(args.parquet_dir)
    files = sorted(sum([list(root.glob(f"{p}_t*.parquet"))
                        for p in ("baseline", "fixed_1", "fixed_2")], []))
    if not files:
        raise SystemExit(f"No parquet shards under {root}")
    frames, per_file = [], {}
    for i, p in enumerate(files):
        d = sample(p, args.sample_per_file, args.seed + i)
        per_file[p.name] = len(d)
        if len(d): 
            d["source_shard"] = p.stem
            d["source_group"] = p.stem.rsplit("_t", 1)[0]
            frames.append(d)
        print(f"[sample] {p.name}: {len(d):,}", flush=True)
    df = pd.concat(frames, ignore_index=True)
    y = df.best_action.to_numpy(np.int64)
    lm = df.legal_mask.fillna(0).to_numpy(np.int64)
    legal = ((lm[:, None] >> np.arange(6)) & 1).astype(bool)
    label_legal = legal[np.arange(len(df)), y]
    q = df[QCOLS].to_numpy(np.float64)
    q[~np.isfinite(q)] = np.nan
    # Only compare Q values that preprocessing retained as valid/visited.
    qmax = np.nanmax(np.where(legal, q, np.nan), axis=1)
    qmax_rows = np.isfinite(qmax)
    ties = np.zeros(len(df), dtype=bool)
    q_argmin = np.full(len(df), -1, dtype=np.int64)
    for i in np.flatnonzero(qmax_rows):
        winners = np.flatnonzero(legal[i] & np.isfinite(q[i]) &
                                 np.isclose(q[i], qmax[i], rtol=0, atol=1e-7))
        if len(winners):
            ties[i] = len(winners) > 1
            q_argmin[i] = int(winners[0])  # C++ ascending scan + strict '>' keeps first max.
    action_q = q[np.arange(len(df)), y]
    has_action_q = np.isfinite(action_q)
    q_label_max = has_action_q & qmax_rows & np.isclose(action_q, qmax, rtol=0, atol=1e-6)
    tie_order_agree = ties & (q_argmin == y)

    matched_cols = [f"slot{s}_matched" for s in range(4)]
    matched_n = df[matched_cols].fillna(0).sum(axis=1).astype(int) if all(c in df for c in matched_cols) else None
    if matched_n is not None: df["matched_n_rebuilt"] = matched_n
    # Slot-level target rate, conditioned on the slot's own observable features.
    slot_detail = {}
    for s in range(4):
        action = 1 + s
        part = pd.DataFrame({
            "selected": (y == action).astype(int),
            "opt_idx": df.get(f"slot{s}_opt_idx"),
            "tier": df.get(f"slot{s}_tier"),
            "value": df.get(f"slot{s}_value"),
            "matched": df.get(f"slot{s}_matched"),
            "goal_id": df.get("goal_id"),
            "resource_tier": df.get("resource_tier"),
            "source_group": df.get("source_group"),
            "matched_n": df.get("matched_n_rebuilt"),
        })
        entry = {"overall_selection_rate": float((y == action).mean())}
        for col in ("opt_idx", "tier", "matched", "matched_n", "goal_id", "resource_tier", "source_group"):
            if part[col].notna().any():
                entry["by_" + col] = {
                    str(k): {"n": int(len(g)), "selected_rate": float(g.selected.mean())}
                    for k, g in part.groupby(col, dropna=False)}
        if part.value.notna().any():
            try:
                part["value_bin"] = pd.qcut(part.value, 5, duplicates="drop")
                entry["by_value_quantile"] = {
                    str(k): {"n": int(len(g)), "selected_rate": float(g.selected.mean())}
                    for k, g in part.groupby("value_bin", observed=True)}
            except ValueError:
                pass
        slot_detail[str(s)] = entry

    result = {
        "sample": {"rows": len(df), "sample_per_file": per_file},
        "action_names": ACTIONS,
        "label_integrity": {
            "label_not_legal": int((~label_legal).sum()),
            "known_mask_rows": int((lm != 0).sum()),
            "label_q_present": int(has_action_q.sum()),
            "label_q_is_max_among_legal_visited": int(q_label_max.sum()),
            "rows_with_comparable_legal_q": int(qmax_rows.sum()),
            "best_action_q_not_max_count": int((qmax_rows & ~q_label_max).sum()),
            "legal_q_tie_rows": int(ties.sum()),
            "tie_rows_where_label_is_lowest_max_action": int(tie_order_agree.sum()),
            "q_comparison_note": "Q values are only comparable where stored; unvisited/invalid values are NaN."
        },
        "label_distribution": {
            "all": shares(y),
            "by_source_group": group_report(df, "source_group"),
            "by_matched_n": group_report(df, "matched_n_rebuilt") if matched_n is not None else {},
            "by_decision_step": group_report(df, "decision_step"),
            "by_fixed_slot_mask": group_report(df, "fixed_slot_mask"),
        },
        "slot_conditional_selection": slot_detail,
        "source_semantics": {
            "best_action": "C++ selects the legal child with greatest child mean Q (value / visits), among visited children.",
            "tie_break": "Actions are scanned in ascending action index and updated only on strict q > best_q; exact ties retain the lowest action index.",
            "interpretation": "A slot-index skew in labels may reflect Q tie-breaking or search/visit asymmetry, not a position embedding in the neural network."
        }
    }
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    print(f"Saved: {out}")

if __name__ == "__main__":
    main()
