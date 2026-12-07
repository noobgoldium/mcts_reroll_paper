#!/usr/bin/env python3
"""Memory-bounded MCTS best_action policy imitation training.

CSV data is scanned twice and stored in disk-backed NumPy memmaps. Only mini-batches
are materialized in RAM. Episode-safe splitting preserves repeated observations.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

SEED = 42
CONTINUOUS = [
    "state_progress_mean", "state_matched_mean", "state_bg_mean",
    "state_bl_mean", "state_score_mean",
]
REQUIRED = CONTINUOUS + [
    "resource_tier", "goal_id", "best_action", "biscuit_id",
    "state_samples", "terminal_reason",
]
ACTIONS = {
    0: "GENERAL_REROLL", 1: "LIGHT_REROLL_SLOT_0",
    2: "LIGHT_REROLL_SLOT_1", 3: "LIGHT_REROLL_SLOT_2",
    4: "LIGHT_REROLL_SLOT_3", 5: "STOP",
}
HIDDEN = [256, 128, 64]


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def valid_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    for col in REQUIRED:
        chunk[col] = pd.to_numeric(chunk[col], errors="coerce")
    chunk = chunk.dropna(subset=REQUIRED)
    mask = (
        (chunk["state_samples"] > 0)
        & (chunk["terminal_reason"] == 0)
        & chunk["best_action"].between(0, 5)
        & chunk["resource_tier"].between(0, 4)
        & chunk["goal_id"].between(0, 9)
    )
    chunk = chunk.loc[mask].copy()
    if chunk.empty:
        return chunk
    finite = np.isfinite(chunk[CONTINUOUS].to_numpy(dtype=np.float64)).all(axis=1)
    return chunk.loc[finite].copy()


def discover_files(directory: Path, include_fixed_slot_data: bool = False) -> list[str]:
    baseline = sorted(glob.glob(str(directory / "biscuit_tier_*_goal_*_merged.csv")))
    if len(baseline) != 50:
        raise RuntimeError(
            f"Expected 50 baseline CSVs (5 tiers x 10 goals), found {len(baseline)}"
        )

    fixed = []
    if include_fixed_slot_data:
        fixed_1 = sorted(glob.glob(str(directory / "fixed_1_tier_*_goal_*.csv")))
        fixed_2 = sorted(glob.glob(str(directory / "fixed_2_tier_*_goal_*.csv")))
        if len(fixed_1) != 50 or len(fixed_2) != 50:
            raise RuntimeError(
                "Expected 50 fixed_1 and 50 fixed_2 CSVs "
                f"(5 tiers x 10 goals each), found {len(fixed_1)} and {len(fixed_2)}"
            )
        fixed = fixed_1 + fixed_2

    files = baseline + fixed
    for filename in files:
        header = pd.read_csv(filename, nrows=0).columns.tolist()
        missing = set(REQUIRED) - set(header)
        if missing:
            raise ValueError(f"{filename}: missing required training columns {sorted(missing)}")

    print(
        f"Validated {len(baseline)} baseline CSVs and {len(fixed)} fixed-slot CSVs; "
        f"training columns={len(REQUIRED)} (extra metadata columns are ignored).",
        flush=True,
    )
    return files


def count_valid_rows(files: list[str], chunksize: int) -> tuple[int, int]:
    raw_rows = valid_rows = 0
    for file_no, filename in enumerate(files, 1):
        for chunk in pd.read_csv(filename, usecols=REQUIRED, chunksize=chunksize):
            raw_rows += len(chunk)
            valid_rows += len(valid_chunk(chunk))
        print(
            f"[scan 1/2] {file_no}/{len(files)} files; "
            f"raw={raw_rows:,}; valid={valid_rows:,}",
            flush=True,
        )
    if valid_rows == 0:
        raise RuntimeError("No valid decision rows found.")
    return raw_rows, valid_rows


def fill_memmaps(
    files: list[str], chunksize: int, count: int, workdir: Path
) -> tuple[np.memmap, np.memmap, np.memmap, np.memmap, int]:
    cont = np.memmap(workdir / "continuous.dat", mode="w+", dtype=np.float32, shape=(count, 5))
    cats = np.memmap(workdir / "categories.dat", mode="w+", dtype=np.uint8, shape=(count, 2))
    actions = np.memmap(workdir / "actions.dat", mode="w+", dtype=np.uint8, shape=(count,))
    groups = np.memmap(
        workdir / "groups.dat", mode="w+", dtype=np.dtype([
            ("tier", "u1"), ("goal", "u1"), ("biscuit", "i8")
        ]), shape=(count,),
    )
    offset = 0
    for file_no, filename in enumerate(files, 1):
        for chunk in pd.read_csv(filename, usecols=REQUIRED, chunksize=chunksize):
            clean = valid_chunk(chunk)
            n = len(clean)
            if not n:
                continue
            end = offset + n
            cont[offset:end] = clean[CONTINUOUS].to_numpy(dtype=np.float32)
            cats[offset:end, 0] = clean["resource_tier"].to_numpy(dtype=np.uint8)
            cats[offset:end, 1] = clean["goal_id"].to_numpy(dtype=np.uint8)
            actions[offset:end] = clean["best_action"].to_numpy(dtype=np.uint8)
            groups[offset:end]["tier"] = clean["resource_tier"].to_numpy(dtype=np.uint8)
            groups[offset:end]["goal"] = clean["goal_id"].to_numpy(dtype=np.uint8)
            groups[offset:end]["biscuit"] = clean["biscuit_id"].to_numpy(dtype=np.int64)
            offset = end
        print(f"[scan 2/2] {file_no}/{len(files)} files; stored={offset:,}/{count:,}", flush=True)
    if offset != count:
        raise RuntimeError(f"Dataset changed between scans: counted {count}, stored {offset}")
    cont.flush()
    cats.flush()
    actions.flush()
    groups.flush()
    return cont, cats, actions, groups, offset


def make_split(groups: np.ndarray, actions: np.ndarray, seed: int):
    # A group is a biscuit episode within one resource tier and one target goal.
    _, group_codes = np.unique(groups, return_inverse=True)
    ids = np.arange(len(group_codes), dtype=np.int64)
    first = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    trainval, test = next(first.split(ids, groups=group_codes))
    second = GroupShuffleSplit(n_splits=1, test_size=0.1764705882, random_state=seed + 1)
    tr_rel, va_rel = next(second.split(trainval, groups=group_codes[trainval]))
    train, val = trainval[tr_rel], trainval[va_rel]
    train_groups = np.unique(group_codes[train])
    val_groups = np.unique(group_codes[val])
    test_groups = np.unique(group_codes[test])
    if np.intersect1d(train_groups, val_groups).size or np.intersect1d(train_groups, test_groups).size or np.intersect1d(val_groups, test_groups).size:
        raise RuntimeError("Episode leakage across splits")
    all_classes = set(np.unique(actions).tolist())
    if all_classes != set(np.unique(actions[train]).tolist()):
        raise RuntimeError("A class is absent from training split; change seed or increase data")
    del group_codes, ids
    return train, val, test


class IndexedBatchDataset(Dataset):
    def __init__(self, indices: np.ndarray):
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return int(self.indices[index])


def make_collator(cont, cats, actions, mean, scale):
    mean = np.asarray(mean, dtype=np.float32)
    scale = np.asarray(scale, dtype=np.float32)

    def collate(batch):
        idx = np.asarray(batch, dtype=np.int64)
        x_cont = (np.asarray(cont[idx], dtype=np.float32) - mean) / scale
        x_tier = np.eye(5, dtype=np.float32)[np.asarray(cats[idx, 0], dtype=np.int64)]
        x_goal = np.eye(10, dtype=np.float32)[np.asarray(cats[idx, 1], dtype=np.int64)]
        x = np.concatenate((x_cont, x_tier, x_goal), axis=1)
        y = np.asarray(actions[idx], dtype=np.int64)
        return torch.from_numpy(x), torch.from_numpy(y)
    return collate


class PolicyMLP(nn.Module):
    def __init__(self, nin: int, nout: int):
        super().__init__()
        layers = []
        prev = nin
        for width in HIDDEN:
            layers += [nn.Linear(prev, width), nn.LayerNorm(width), nn.ReLU(), nn.Dropout(0.2)]
            prev = width
        layers.append(nn.Linear(prev, nout))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def predict(model, data, device):
    model.eval()
    ys, ps = [], []
    for x, y in data:
        ps.append(model(x.to(device)).argmax(1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-dir", type=Path, default=Path("merged"))
    parser.add_argument("--output-dir", type=Path, default=Path("training_output"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--chunksize", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--num-threads", type=int, default=2)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument(
        "--include-fixed-slot-data", action="store_true",
        help="Add fixed_1/fixed_2 CSVs as extra training observations.",
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2 or args.chunksize < 1 or args.num_threads < 1 or args.patience < 1:
        parser.error("epochs/chunksize/num-threads > 0 and batch-size >= 2 required")

    seed_all(args.seed)
    torch.set_num_threads(args.num_threads)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    files = discover_files(args.csv_dir, args.include_fixed_slot_data)
    raw_rows, valid_rows = count_valid_rows(files, args.chunksize)
    print(
        f"Dataset scan complete: raw={raw_rows:,}; valid={valid_rows:,}; "
        f"filtered={raw_rows-valid_rows:,}",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="mcts_policy_") as temp:
        workdir = Path(temp)
        cont, cats, actions, groups, n = fill_memmaps(
            files, args.chunksize, valid_rows, workdir
        )
        train_idx, val_idx, test_idx = make_split(groups, actions, args.seed)
        print(
            f"Split rows: train={len(train_idx):,} val={len(val_idx):,} "
            f"test={len(test_idx):,}",
            flush=True,
        )
        for name, idx in (("train", train_idx), ("validation", val_idx), ("test", test_idx)):
            counts = np.bincount(np.asarray(actions[idx], dtype=np.int64), minlength=6)
            print(f"{name} action counts: {dict(enumerate(counts.tolist()))}", flush=True)

        scaler = StandardScaler()
        for start in range(0, len(train_idx), 100000):
            batch_idx = train_idx[start:start + 100000]
            scaler.partial_fit(np.asarray(cont[batch_idx], dtype=np.float32))
        scale = np.where(scaler.scale_ == 0, 1.0, scaler.scale_)

        collate = make_collator(cont, cats, actions, scaler.mean_, scale)
        train_loader = DataLoader(
            IndexedBatchDataset(train_idx), batch_size=args.batch_size,
            shuffle=True, num_workers=0, collate_fn=collate,
        )
        val_loader = DataLoader(
            IndexedBatchDataset(val_idx), batch_size=args.batch_size,
            shuffle=False, num_workers=0, collate_fn=collate,
        )
        test_loader = DataLoader(
            IndexedBatchDataset(test_idx), batch_size=args.batch_size,
            shuffle=False, num_workers=0, collate_fn=collate,
        )

        classes = sorted(np.unique(actions).astype(int).tolist())
        encode = np.full(6, -1, dtype=np.int64)
        for i, action in enumerate(classes):
            encode[action] = i
        # Map original action labels to contiguous class indices inside each batch.
        def encoded_collate(batch):
            x, y = collate(batch)
            return x, torch.from_numpy(encode[y.numpy()])
        train_loader.collate_fn = encoded_collate
        val_loader.collate_fn = encoded_collate
        test_loader.collate_fn = encoded_collate

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Device: {device}; torch_threads={torch.get_num_threads()}", flush=True)
        model = PolicyMLP(20, len(classes)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        loss_fn = nn.CrossEntropyLoss()
        best_f1 = -1.0
        best_state = None
        best_epoch = 0
        stale_epochs = 0
        history = []

        for epoch in range(1, args.epochs + 1):
            epoch_start = time.time()
            model.train()
            total_loss = 0.0
            seen = 0
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(x), y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(y)
                seen += len(y)
            y_true, y_pred = predict(model, val_loader, device)
            val_f1 = f1_score(
                y_true, y_pred, average="macro",
                labels=np.arange(len(classes)), zero_division=0,
            )
            val_acc = accuracy_score(y_true, y_pred)
            train_loss = total_loss / max(seen, 1)
            scheduler.step()
            history.append({
                "epoch": epoch, "train_loss": train_loss,
                "val_accuracy": float(val_acc), "val_macro_f1": float(val_f1),
                "epoch_seconds": time.time() - epoch_start,
            })
            if val_f1 > best_f1:
                best_f1 = float(val_f1)
                best_epoch = epoch
                stale_epochs = 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale_epochs += 1

            # Persist progress after every epoch, so a cancelled run still leaves diagnostics.
            pd.DataFrame(history).to_csv(args.output_dir / "training_history.csv", index=False)
            torch.save({
                "epoch": epoch, "model_state": model.state_dict(),
                "best_val_macro_f1": best_f1, "history": history,
                "seed": args.seed, "classes": classes,
            }, args.output_dir / "latest_checkpoint.pt")
            print(
                f"Epoch {epoch}/{args.epochs} loss={train_loss:.5f} "
                f"val_acc={val_acc:.4f} val_macro_f1={val_f1:.4f} "
                f"best={best_f1:.4f} seconds={time.time()-epoch_start:.1f}",
                flush=True,
            )
            if stale_epochs >= args.patience:
                print(f"Early stopping: validation macro-F1 did not improve for {args.patience} epochs.", flush=True)
                break

        if best_state is None:
            raise RuntimeError("No validation checkpoint selected")
        model.load_state_dict(best_state)
        y_true, y_pred = predict(model, test_loader, device)
        names = [ACTIONS[action] for action in classes]
        report = classification_report(
            y_true, y_pred, labels=np.arange(len(classes)),
            target_names=names, output_dict=True, zero_division=0,
        )
        matrix = confusion_matrix(y_true, y_pred, labels=np.arange(len(classes)))
        metrics = {
            "test_accuracy": float(accuracy_score(y_true, y_pred)),
            "test_balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "test_macro_f1": float(f1_score(
                y_true, y_pred, average="macro",
                labels=np.arange(len(classes)), zero_division=0,
            )),
            "best_validation_macro_f1": best_f1,
            "best_epoch": best_epoch,
            "classification_report": report,
            "confusion_matrix": matrix.tolist(),
            "split_rows": {
                "train": int(len(train_idx)), "validation": int(len(val_idx)),
                "test": int(len(test_idx)),
            },
            "action_counts": {
                str(action): int(np.count_nonzero(actions == action)) for action in classes
            },
            "actions": {str(action): ACTIONS[action] for action in classes},
            "raw_rows": int(raw_rows), "valid_rows": int(valid_rows),
            "seed": args.seed,
        }
        torch.save({
            "model_state": best_state, "input_dim": 20,
            "hidden": HIDDEN, "dropout": 0.2, "classes": classes,
            "action_names": ACTIONS, "continuous_features": CONTINUOUS,
            "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scale.tolist(),
            "categorical_encoding": {
                "resource_tier": list(range(5)), "goal_id": list(range(10)),
            },
            "metrics": metrics, "seed": args.seed,
        }, args.output_dir / "mcts_policy_mlp.pt")
        pd.DataFrame(matrix, index=names, columns=names).to_csv(
            args.output_dir / "confusion_matrix.csv"
        )
        (args.output_dir / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"TEST accuracy={metrics['test_accuracy']:.4f} "
            f"balanced_accuracy={metrics['test_balanced_accuracy']:.4f} "
            f"macro_f1={metrics['test_macro_f1']:.4f}",
            flush=True,
        )

    elapsed = time.time() - started
    (args.output_dir / "run_summary.json").write_text(
        json.dumps({
            "status": "completed", "elapsed_seconds": elapsed,
            "raw_rows": raw_rows, "valid_rows": valid_rows,
            "epochs": args.epochs, "batch_size": args.batch_size,
            "seed": args.seed,
        }, indent=2),
        encoding="utf-8",
    )
    print(f"Training completed in {elapsed/60:.1f} minutes. Outputs: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
