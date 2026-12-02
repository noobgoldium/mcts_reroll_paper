#!/usr/bin/env python3
"""Train an MLP to imitate the MCTS representative best-action policy.

This is a first policy-distillation baseline, not a proof of optimal play.
Rows from one (resource_tier, goal_id, biscuit_id) episode are kept in one split.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

FEATURE_COLS = [
    "resource_tier", "goal_id", "state_progress_mean",
    "state_matched_mean", "state_bg_mean", "state_bl_mean",
    "state_score_mean",
]
TARGET_COL = "best_action"
GROUP_COLS = ["resource_tier", "goal_id", "biscuit_id"]
LABELS = [0, 1, 2, 3, 4, 5]


class MLP(nn.Module):
    def __init__(self, in_dim: int, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(.2),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(.2),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(.2),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def split_for_episode(df: pd.DataFrame) -> np.ndarray:
    # Stable hash: every decision row in the same episode receives the same split.
    keys = df[GROUP_COLS].astype("string").fillna("NA").agg("|".join, axis=1)
    h = pd.util.hash_pandas_object(keys, index=False).to_numpy(dtype=np.uint64) % 100
    return np.where(h < 80, 0, np.where(h < 90, 1, 2))


def load_data(csv_dir: Path, max_rows_per_file: int, seed: int):
    files = sorted(glob.glob(str(csv_dir / "biscuit_tier_*_goal_*_merged.csv")))
    if len(files) != 50:
        raise RuntimeError(f"Expected exactly 50 merged CSVs (5 tiers x 10 goals), found {len(files)}")
    required = list(dict.fromkeys(FEATURE_COLS + [TARGET_COL, *GROUP_COLS, "state_samples", "terminal_reason"]))
    per_file = []
    rng = np.random.default_rng(seed)

    for filename in files:
        kept = []
        seen = 0
        for chunk in pd.read_csv(filename, usecols=lambda c: c in required, chunksize=100_000):
            missing = sorted(set(required) - set(chunk.columns))
            if missing:
                raise ValueError(f"{filename}: missing columns {missing}")
            chunk = chunk.dropna(subset=required).copy()
            for col in required:
                chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
            chunk = chunk.replace([np.inf, -np.inf], np.nan).dropna(subset=required)
            chunk = chunk[
                (chunk["state_samples"] > 0)
                & (chunk["terminal_reason"] == 0)
                & chunk[TARGET_COL].isin(LABELS)
            ]
            if chunk.empty:
                continue
            # Align tuple order with the explicit DataFrame column order below.
            chunk = chunk[required]
            # Reservoir sample rows; duplicates are deliberately retained.
            for row in chunk.itertuples(index=False, name=None):
                seen += 1
                if len(kept) < max_rows_per_file:
                    kept.append(row)
                else:
                    j = int(rng.integers(0, seen))
                    if j < max_rows_per_file:
                        kept[j] = row
        if not kept:
            raise RuntimeError(f"{filename}: no eligible decision rows")
        frame = pd.DataFrame(kept, columns=required)
        # Validate that file contents agree with its filename.
        import re
        m = re.search(r"biscuit_tier_(\d+)_goal_(\d+)_merged\.csv$", filename)
        expected_tier, expected_goal = int(m.group(1)), int(m.group(2))
        if not (frame["resource_tier"] == expected_tier).all() or not (frame["goal_id"] == expected_goal).all():
            raise ValueError(f"{filename}: resource_tier/goal_id does not match filename")
        per_file.append(frame)
        print(f"{Path(filename).name}: retained {len(frame):,} / eligible rows seen {seen:,}")

    data = pd.concat(per_file, ignore_index=True)
    data[TARGET_COL] = data[TARGET_COL].astype(int)
    data["resource_tier"] = data["resource_tier"].astype(int)
    data["goal_id"] = data["goal_id"].astype(int)
    data["biscuit_id"] = data["biscuit_id"].astype(int)

    split = split_for_episode(data)
    parts = [data.loc[split == i].copy() for i in range(3)]
    for name, part in zip(("train", "validation", "test"), parts):
        if part.empty:
            raise RuntimeError(f"{name} split is empty")
        absent = sorted(set(LABELS) - set(part[TARGET_COL].unique()))
        print(f"{name}: {len(part):,} rows, {part[GROUP_COLS].drop_duplicates().shape[0]:,} episodes, "
              f"classes={sorted(part[TARGET_COL].unique().tolist())}")
        if absent:
            print(f"WARNING: {name} split lacks action classes {absent}")
    return parts


def make_loader(x, y, batch, shuffle):
    ds = TensorDataset(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long))
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=0,
                      drop_last=shuffle and len(ds) > batch)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv-dir", default="merged", type=Path)
    p.add_argument("--output-dir", default="training_output", type=Path)
    p.add_argument("--max-rows-per-file", type=int, default=20000,
                   help="Reservoir sample cap per merged CSV; set 0 to retain all eligible rows")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patience", type=int, default=8)
    args = p.parse_args()
    if args.max_rows_per_file < 0 or args.epochs < 1 or args.batch_size < 2 or args.patience < 1:
        p.error("invalid training parameters")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_df, val_df, test_df = load_data(args.csv_dir, args.max_rows_per_file or 2**63-1, args.seed)
    x_train = train_df[FEATURE_COLS].to_numpy(dtype=np.float32)
    x_val = val_df[FEATURE_COLS].to_numpy(dtype=np.float32)
    x_test = test_df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y_train = train_df[TARGET_COL].to_numpy(dtype=np.int64)
    y_val = val_df[TARGET_COL].to_numpy(dtype=np.int64)
    y_test = test_df[TARGET_COL].to_numpy(dtype=np.int64)

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train).astype(np.float32)
    x_val = scaler.transform(x_val).astype(np.float32)
    x_test = scaler.transform(x_test).astype(np.float32)
    # Keep class indices fixed to the engine action IDs 0..5.
    train_loader = make_loader(x_train, y_train, args.batch_size, True)
    val_loader = make_loader(x_val, y_val, args.batch_size, False)
    test_loader = make_loader(x_test, y_test, args.batch_size, False)

    model = MLP(len(FEATURE_COLS), len(LABELS)).to(device)
    counts = np.bincount(y_train, minlength=len(LABELS)).astype(np.float32)
    weights = np.zeros_like(counts)
    present = counts > 0
    weights[present] = counts[present].sum() / (present.sum() * counts[present])
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_loss, best_state, stale = float("inf"), None, 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                val_losses.append(criterion(model(xb.to(device)), yb.to(device)).item())
        val_loss = float(np.mean(val_losses))
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val_loss})
        print(f"epoch {epoch:02d}/{args.epochs} train_loss={np.mean(losses):.5f} val_loss={val_loss:.5f}")
        if val_loss < best_loss:
            best_loss, best_state, stale = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= args.patience:
                print("Early stopping")
                break

    if best_state is None:
        raise RuntimeError("No model checkpoint was selected")
    model.load_state_dict(best_state)
    model.eval()
    predictions = []
    with torch.no_grad():
        for xb, _ in test_loader:
            predictions.extend(model(xb.to(device)).argmax(1).cpu().numpy().tolist())
    pred = np.asarray(predictions, dtype=np.int64)
    metrics = {
        "test_rows": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
        "macro_f1": float(f1_score(y_test, pred, labels=LABELS, average="macro", zero_division=0)),
        "class_report": classification_report(y_test, pred, labels=LABELS, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=LABELS).tolist(),
        "action_ids": LABELS,
        "feature_columns": FEATURE_COLS,
        "best_validation_loss": best_loss,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": best_state, "feature_columns": FEATURE_COLS,
        "action_ids": LABELS, "hidden": [256, 128, 64],
        "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
        "metrics": metrics, "seed": args.seed,
    }, args.output_dir / "policy_mlp.pt")
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(history).to_csv(args.output_dir / "training_history.csv", index=False)
    pd.DataFrame(metrics["confusion_matrix"], index=LABELS, columns=LABELS).to_csv(
        args.output_dir / "confusion_matrix.csv", index_label="actual_action")
    print(json.dumps({k: v for k, v in metrics.items() if k != "class_report"}, indent=2))
    print(f"Saved model and metrics to {args.output_dir}")


if __name__ == "__main__":
    main()
