#!/usr/bin/env python3
"""Read-only diagnostics for a trained slot policy. Does not train or modify checkpoints."""
from __future__ import annotations
import argparse, json, random
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from slot_policy import SlotPolicyNet, CONT_COLS, N_OPT, N_TIER, N_ACT

PARQUET_SCHEMA_VERSION = b"3"
SLOT_COLS = [f"slot{s}_{k}" for s in range(4)
             for k in ("opt_idx", "value", "tier", "matched")]
NEEDED = CONT_COLS + ["resource_tier", "goal_id", "best_action", "state_samples",
                      "terminal_reason", "legal_mask"] + SLOT_COLS

def sample_file(path: Path, limit: int, seed: int) -> pd.DataFrame:
    """Take an approximately uniform sample across parquet batches without loading a shard at once."""
    rng = np.random.default_rng(seed)
    pieces = []
    pf = pq.ParquetFile(path)
    metadata = pf.schema_arrow.metadata or {}
    if metadata.get(b"mcts_csv_schema_version") != PARQUET_SCHEMA_VERSION or metadata.get(b"parquet_schema_version") != PARQUET_SCHEMA_VERSION:
        raise RuntimeError(f"{path} is not merged_v3/parquet_v3")
    n_batches = max(1, int(np.ceil(pf.metadata.num_rows / 100_000)))
    per_batch = max(1, int(np.ceil(limit / n_batches)))
    for batch in pf.iter_batches(batch_size=100_000, columns=NEEDED):
        df = batch.to_pandas()
        if len(df) > per_batch:
            ix = rng.choice(len(df), per_batch, replace=False)
            df = df.iloc[ix]
        pieces.append(df)
    out = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=NEEDED)
    if len(out) > limit:
        out = out.iloc[rng.choice(len(out), limit, replace=False)]
    valid = (
        (out.state_samples > 0) & (out.terminal_reason == 0)
        & out.best_action.between(0, 5)
        & out.resource_tier.between(0, 4) & out.goal_id.between(0, 9)
    )
    return out.loc[valid].reset_index(drop=True)

def to_inputs(df: pd.DataFrame, norm: dict):
    cm = np.asarray(norm["cont_mean"], np.float32)
    cs = np.asarray(norm["cont_scale"], np.float32)
    om = np.asarray(norm["opt_mean"], np.float32)
    os = np.asarray(norm["opt_std"], np.float32)
    cont = df[CONT_COLS].to_numpy(np.float32)
    rt = df.resource_tier.to_numpy(np.int64)
    goal = df.goal_id.to_numpy(np.int64)
    xg = np.concatenate(((cont-cm)/cs, np.eye(5, dtype=np.float32)[rt],
                         np.eye(10, dtype=np.float32)[goal]), axis=1)
    opt = np.stack([df[f"slot{s}_opt_idx"].to_numpy(np.int64) for s in range(4)], axis=1)
    tier = np.stack([df[f"slot{s}_tier"].to_numpy(np.int64) for s in range(4)], axis=1)
    matched = np.stack([df[f"slot{s}_matched"].to_numpy(np.float32) for s in range(4)], axis=1)
    sval = np.stack([df[f"slot{s}_value"].to_numpy(np.float32) for s in range(4)], axis=1)
    opt = np.clip(opt, 0, N_OPT-1)
    tier = np.clip(tier, 0, N_TIER-1)
    snum = np.stack((matched, (sval-om[opt])/os[opt]), axis=2).astype(np.float32)
    y = df.best_action.to_numpy(np.int64)
    lm = df.legal_mask.to_numpy(np.int64)
    bits = (1 << np.arange(N_ACT)).astype(np.int64)
    legal_raw = ((lm[:, None] & bits[None, :]) > 0)
    legal = legal_raw.copy()
    legal[np.arange(len(y)), y] = True
    legal[lm == 0] = True
    return (torch.from_numpy(xg), torch.from_numpy(opt), torch.from_numpy(tier),
            torch.from_numpy(snum), torch.from_numpy(legal), y, legal_raw, lm)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet-dir", default="parquet_v3")
    ap.add_argument("--checkpoint", default="checkpoint_stage_mixed.pt")
    ap.add_argument("--out", default="diagnostics/slot_policy_audit.json")
    ap.add_argument("--sample-per-file", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args()
    root = Path(args.parquet_dir)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if ckpt.get("arch") != "slot" or ckpt.get("stage") != "mixed":
        raise SystemExit(f"Expected slot/mixed checkpoint; got {ckpt.get('arch')}/{ckpt.get('stage')}")
    state = ckpt.get("best_model_state") or ckpt["model_state"]
    model = SlotPolicyNet(**ckpt["model_cfg"])
    model.load_state_dict(state)
    model.eval()
    norm = ckpt["norm"]

    files = sorted(root.glob("baseline_t*.parquet")) + sorted(root.glob("fixed_1_t*.parquet")) + sorted(root.glob("fixed_2_t*.parquet"))
    if not files:
        raise SystemExit(f"No tier parquet shards found in {root}")
    frames, file_rows = [], {}
    for i, path in enumerate(files):
        df = sample_file(path, args.sample_per_file, args.seed+i)
        file_rows[path.name] = len(df)
        if len(df): frames.append(df)
        print(f"[sample] {path.name}: {len(df):,}", flush=True)
    if not frames:
        raise SystemExit("No valid sampled rows")
    df = pd.concat(frames, ignore_index=True)
    xg,opt,tier,snum,legal,y,legal_raw,lm = to_inputs(df,norm)
    legal_deployed = legal_raw.copy()
    legal_deployed[lm == 0] = True  # same fallback as the production collator when mask is unknown
    with torch.no_grad():
        logits,q = model(xg,opt,tier,snum)
        # "forced" reproduces the training/evaluation collator; "deployed" uses only CSV legal_mask.
        pred_forced = logits.masked_fill(~legal, -1e4).argmax(1).numpy()
        pred = logits.masked_fill(~torch.from_numpy(legal_deployed), -1e4).argmax(1).numpy()
    names = ["GENERAL_REROLL","LIGHT_SLOT_0","LIGHT_SLOT_1","LIGHT_SLOT_2","LIGHT_SLOT_3","STOP"]
    conf = np.zeros((6,6), dtype=np.int64)
    np.add.at(conf,(y,pred),1)

    # Exact permutation-equivariance check: permute slot inputs and compare corresponding outputs.
    rng = np.random.default_rng(args.seed)
    n_perm = min(len(df), 4096)
    ix = rng.choice(len(df), n_perm, replace=False)
    perm = np.array([2,0,3,1])
    with torch.no_grad():
        lo0,q0 = model(xg[ix],opt[ix],tier[ix],snum[ix])
        lop,qp = model(xg[ix],opt[ix][:,perm],tier[ix][:,perm],snum[ix][:,perm])
    action_order = [0] + [1+int(s) for s in perm] + [5]
    perm_logits_error = float((lop - lo0[:,action_order]).abs().max())
    perm_q_error = float((qp - q0[:,action_order]).abs().max())

    violation = ~legal_raw[np.arange(len(y)), y]
    # legal mask 0 means unknown and is deliberately not audited as a violation.
    violation &= (lm != 0)  # exclude rows where the legal mask is explicitly unknown
    cand_opt = np.zeros(N_OPT, np.int64); true_opt = np.zeros(N_OPT, np.int64); pred_opt = np.zeros(N_OPT, np.int64)
    cand_tier = np.zeros(N_TIER, np.int64); true_tier = np.zeros(N_TIER, np.int64); pred_tier = np.zeros(N_TIER, np.int64)
    opt_arr=opt.numpy(); tier_arr=tier.numpy(); legal_arr=legal_raw
    for s in range(4):
        can=legal_arr[:,1+s] & (lm != 0)
        np.add.at(cand_opt,opt_arr[can,s],1)
        np.add.at(cand_tier,tier_arr[can,s],1)
        mtrue=y==1+s; mpred=pred==1+s
        np.add.at(true_opt,opt_arr[mtrue,s],1); np.add.at(pred_opt,opt_arr[mpred,s],1)
        np.add.at(true_tier,tier_arr[mtrue,s],1); np.add.at(pred_tier,tier_arr[mpred,s],1)

    matched_n = np.stack([df[f"slot{s}_matched"].to_numpy(np.int64) for s in range(4)],1).sum(1)
    by_matched={}
    for m in range(5):
        ixm=matched_n==m
        if ixm.any():
            by_matched[str(m)]={"n":int(ixm.sum()),
                "true_action_share":(np.bincount(y[ixm],minlength=6)/ixm.sum()).round(6).tolist(),
                "pred_action_share":(np.bincount(pred[ixm],minlength=6)/ixm.sum()).round(6).tolist()}
    result={
      "checkpoint":{"stage":ckpt.get("stage"),"epoch":ckpt.get("epoch"),"best_epoch":ckpt.get("best_epoch"),
                    "best_val_macro_f1":ckpt.get("best_val_macro_f1"),"seed":ckpt.get("seed")},
      "sample":{"total_rows":len(df),"per_file":file_rows},
      "actions":names,
      "confusion_matrix_true_rows_pred_columns_deployed_mask":conf.tolist(),
      "true_action_counts":np.bincount(y,minlength=6).tolist(),
      "pred_action_counts_deployed_mask":np.bincount(pred,minlength=6).tolist(),
      "pred_action_counts_training_eval_label_forced":np.bincount(pred_forced,minlength=6).tolist(),
      "rows_whose_prediction_changes_when_label_is_forced_legal":int((pred != pred_forced).sum()),
      "legal_mask_audit":{"known_mask_rows":int((lm!=0).sum()),"label_not_legal":int(violation.sum()),
                          "rate_over_known_masks":float(violation.sum()/max((lm!=0).sum(),1))},
      "permutation_test":{"rows":n_perm,"permutation_old_slot_order":perm.tolist(),
                          "max_logit_abs_error":perm_logits_error,"max_q_abs_error":perm_q_error,
                          "pass":bool(perm_logits_error<1e-5 and perm_q_error<1e-5)},
      "option_bias":{"candidate_counts":cand_opt.tolist(),"true_selected_counts":true_opt.tolist(),
                     "pred_selected_counts":pred_opt.tolist(),
                     "true_selected_per_candidate":np.divide(true_opt,cand_opt,out=np.zeros(N_OPT,float),where=cand_opt>0).round(6).tolist(),
                     "pred_selected_per_candidate":np.divide(pred_opt,cand_opt,out=np.zeros(N_OPT,float),where=cand_opt>0).round(6).tolist()},
      "tier_bias":{"candidate_counts":cand_tier.tolist(),"true_selected_counts":true_tier.tolist(),
                   "pred_selected_counts":pred_tier.tolist(),
                   "true_selected_per_candidate":np.divide(true_tier,cand_tier,out=np.zeros(N_TIER,float),where=cand_tier>0).round(6).tolist(),
                   "pred_selected_per_candidate":np.divide(pred_tier,cand_tier,out=np.zeros(N_TIER,float),where=cand_tier>0).round(6).tolist()},
      "by_matched_slots":by_matched
    }
    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
    print(f"\nSaved: {out}")

if __name__=="__main__": main()
