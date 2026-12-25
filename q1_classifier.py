#!/usr/bin/env python3
"""[정책 모방 학습] MCTS best_action imitation — Q1/Q2 분석과 무관.

Q1/Q2는 통계 분석(q1_matched_at_switch_analysis.py, q2_regression.py)으로 답을 내고,
이 파일은 MCTS 없이 실시간으로 행동을 결정하는 MLP 정책 모델을 만든다.
train-policy.yml 에서 호출되며 Q1/Q2 데이터를 재활용한다.

Parquet 파일을 읽어 단계별로 학습한다.
  단계 1 (baseline): biscuit_tier_*_goal_*_merged.csv → baseline.parquet
  단계 2 (fixed_1):  baseline + fixed_1 누적
  단계 3 (fixed_2):  baseline + fixed_1 + fixed_2 누적
  단계 4 (mixed):    baseline + fixed_1 + fixed_2 전체 혼합

각 단계는 이전 단계의 체크포인트를 이어받아 학습하고
training_output/checkpoint_stage_{stage}.pt 로 저장한다. 모든 단계에서 6개 action 출력 인덱스를 고정한다.

Usage:
  python q1_classifier.py \\
      --parquet-dir parquet \\
      --stage baseline \\
      --resume training_output/checkpoint_stage_baseline.pt  # 선택적
"""
from __future__ import annotations

import argparse
import json
import os
import random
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
    0: "GENERAL_REROLL",
    1: "LIGHT_REROLL_SLOT_0",
    2: "LIGHT_REROLL_SLOT_1",
    3: "LIGHT_REROLL_SLOT_2",
    4: "LIGHT_REROLL_SLOT_3",
    5: "STOP",
}
HIDDEN = [256, 128, 64]

# 누적 커리큘럼: 각 단계는 이전 데이터 전체에 새 데이터셋을 추가한다.
# 티어별로 쪼갠 parquet shard(preprocess.py --tier) 리스트. 디스크 보호를 위해
# 한 번에 한 티어씩만 받아서 변환하므로, 아직 안 만들어진 티어 shard는
# 로더에서 건너뛴다 (파일이 전부 다 있어야 하는 게 아님).
_TIERS = range(5)
_BASELINE_FILES = [f"baseline_t{t}.parquet" for t in _TIERS]
_FIXED1_FILES = [f"fixed_1_t{t}.parquet" for t in _TIERS]
_FIXED2_FILES = [f"fixed_2_t{t}.parquet" for t in _TIERS]
STAGE_FILES = {
    "baseline": _BASELINE_FILES,
    "fixed_1":  _BASELINE_FILES + _FIXED1_FILES,
    "fixed_2":  _BASELINE_FILES + _FIXED1_FILES + _FIXED2_FILES,
    "mixed":    _BASELINE_FILES + _FIXED1_FILES + _FIXED2_FILES,
}
STAGE_ORDER = ["baseline", "fixed_1", "fixed_2", "mixed"]


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ── 데이터 로드 ──────────────────────────────────────────────────────────────

PARQUET_SCHEMA_VERSION = b"3"


def load_parquet_to_memmap(parquet_dir: Path, stage: str, cache_dir: Path,
                           mixed_sample_size: int | None = None):
    """Parquet → numpy memmap 변환. 이미 변환된 경우 재사용.

    mixed stage에서 mixed_sample_size 를 지정하면 각 parquet 파일에서
    균등하게 최대 mixed_sample_size 행을 샘플링한다 (fixed_2와 차별화).
    """
    import pyarrow.parquet as pq

    files = STAGE_FILES.get(stage)
    if files is None:
        raise ValueError(f"알 수 없는 stage: {stage}. 선택: {list(STAGE_FILES)}")
    missing = [f for f in files if not (parquet_dir / f).exists()]
    files = [f for f in files if f not in missing]
    if missing:
        print(f"  건너뜀 (아직 없는 티어 shard {len(missing)}개): {missing}", flush=True)
    if not files:
        raise FileNotFoundError(f"stage={stage}: 사용 가능한 parquet shard가 없습니다 ({parquet_dir})")

    cache_dir.mkdir(parents=True, exist_ok=True)

    # 캐시 키에 샘플링 설정을 포함한다. 샘플 크기가 달라져도 캐시가 섞이지 않는다.
    sampled_mixed = stage == "mixed" and mixed_sample_size is not None
    cache_key = f"{stage}_sample{mixed_sample_size}" if sampled_mixed else stage
    mmap_path = cache_dir / f"{cache_key}.mmap"
    meta_path = cache_dir / f"{cache_key}.meta.npy"

    # 원본 전체 입력은 별도 임시 memmap에 기록한다. 샘플 캐시와 경로를 공유하지 않는다.
    raw_mmap_path = (
        cache_dir / f"{stage}_raw.mmap" if sampled_mixed else mmap_path
    )

    # 입력 Parquet의 크기/수정 시각까지 캐시 유효성에 포함한다.
    source_signature = []
    for fname in files:
        source_path = parquet_dir / fname
        if not source_path.exists():
            raise FileNotFoundError(f"Parquet 없음: {source_path}")
        metadata = pq.ParquetFile(source_path).schema_arrow.metadata or {}
        if (
            metadata.get(b"mcts_csv_schema_version") != PARQUET_SCHEMA_VERSION
            or metadata.get(b"parquet_schema_version") != PARQUET_SCHEMA_VERSION
        ):
            raise RuntimeError(
                f"{source_path} is not merged_v3/parquet_v3. "
                "Rebuild it from merged_v3 using preprocess.py."
            )
        stat = source_path.stat()
        source_signature.append((fname, stat.st_size, stat.st_mtime_ns))

    # 캐시 히트: 데이터 원본과 샘플링 설정이 모두 일치할 때만 재사용한다.
    if mmap_path.exists() and meta_path.exists():
        meta = np.load(meta_path, allow_pickle=True).item()
        n = int(meta["n"])
        expected_sample_size = mixed_sample_size if sampled_mixed else None
        cache_valid = (
            meta.get("source_signature") == source_signature
            and meta.get("mixed_sample_size") == expected_sample_size
            and mmap_path.stat().st_size >= n * 5 * np.dtype("float32").itemsize
        )
        if cache_valid:
            print(f"  memmap 캐시 로드: {mmap_path} ({n:,}행)", flush=True)
            cont_arr   = np.memmap(mmap_path, dtype="float32", mode="r", shape=(n, 5))
            tier_arr   = meta["tier"]
            goal_arr   = meta["goal"]
            action_arr = meta["action"]
            bid_arr    = meta["bid"]
            if not (len(tier_arr) == len(goal_arr) == len(action_arr) == len(bid_arr) == n):
                raise RuntimeError(f"캐시 메타데이터 행 수 불일치: {mmap_path}")
            return cont_arr, tier_arr, goal_arr, action_arr, bid_arr, n
        print(f"  캐시 무효화: 원본 데이터/샘플 설정 변경 또는 캐시 손상 ({cache_key})", flush=True)

    # 1회 스캔: 총 행 수 파악
    total = 0
    for fname in files:
        path = parquet_dir / fname
        if not path.exists():
            raise FileNotFoundError(f"Parquet 없음: {path}")
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            total += pf.metadata.row_group(rg).num_rows

    print(f"  총 행 수 스캔: {total:,}", flush=True)

    # memmap 할당 (연속 열: float32 × 5)
    cont_arr   = np.memmap(raw_mmap_path, dtype="float32", mode="w+", shape=(total, 5))
    tier_arr   = np.empty(total, dtype=np.uint8)
    goal_arr   = np.empty(total, dtype=np.uint8)
    action_arr = np.empty(total, dtype=np.uint8)
    bid_arr    = np.empty(total, dtype=np.int64)

    ptr = 0
    file_boundaries = []  # (start, end) per file — mixed 균등 샘플링에 사용
    for fname in files:
        file_start = ptr
        path = parquet_dir / fname
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=200_000, columns=REQUIRED):
            df = batch.to_pandas()
            mask = (
                (df["state_samples"] > 0)
                & (df["terminal_reason"] == 0)
                & df["best_action"].between(0, 5)
                & df["resource_tier"].between(0, 4)
                & df["goal_id"].between(0, 9)
            )
            df = df.loc[mask]
            n = len(df)
            if n == 0:
                continue
            cont_arr[ptr:ptr+n] = df[CONTINUOUS].to_numpy(dtype=np.float32)
            tier_arr  [ptr:ptr+n] = df["resource_tier"].to_numpy(dtype=np.uint8)
            goal_arr  [ptr:ptr+n] = df["goal_id"].to_numpy(dtype=np.uint8)
            action_arr[ptr:ptr+n] = df["best_action"].to_numpy(dtype=np.uint8)
            bid_arr   [ptr:ptr+n] = df["biscuit_id"].to_numpy(dtype=np.int64)
            ptr += n
        file_boundaries.append((file_start, ptr))
        print(f"  {fname}: ptr={ptr:,}", flush=True)

    # 실제 유효 행만 슬라이스
    cont_arr.flush()
    cont_arr   = np.memmap(raw_mmap_path, dtype="float32", mode="r", shape=(ptr, 5))
    tier_arr   = tier_arr[:ptr]
    goal_arr   = goal_arr[:ptr]
    action_arr = action_arr[:ptr]
    bid_arr    = bid_arr[:ptr]

    # mixed stage 균등 샘플링: 각 parquet 파일에서 N행씩 뽑아 fixed_2와 차별화
    if stage == "mixed" and mixed_sample_size is not None and len(file_boundaries) > 1:
        rng = np.random.default_rng(42)
        keep_idx_list = []
        for fi, (fs, fe) in enumerate(file_boundaries):
            size_i = fe - fs
            k = min(mixed_sample_size, size_i)
            sampled = rng.choice(size_i, size=k, replace=False) + fs
            keep_idx_list.append(sampled)
            print(f"  mixed 샘플링: 파일{fi}에서 {k:,}/{size_i:,}행", flush=True)
        keep_idx = np.sort(np.concatenate(keep_idx_list))
        # 샘플 memmap 작성
        # 샘플 입력은 최종 캐시 경로에 기록해, 다음 실행에서도 메타데이터와 함께 재사용한다.
        cont_sampled = np.memmap(mmap_path, dtype="float32", mode="w+",
                                 shape=(len(keep_idx), 5))
        CHUNK = 500_000
        for ci in range(0, len(keep_idx), CHUNK):
            sl = keep_idx[ci:ci + CHUNK]
            cont_sampled[ci:ci + len(sl)] = cont_arr[sl]
        cont_sampled.flush()
        del cont_sampled
        # 샘플 캐시가 완성된 뒤 원본 임시 memmap을 제거해 디스크 공간을 회수한다.
        del cont_arr
        raw_mmap_path.unlink(missing_ok=True)
        cont_arr   = np.memmap(mmap_path, dtype="float32", mode="r",
                               shape=(len(keep_idx), 5))
        tier_arr   = tier_arr[keep_idx]
        goal_arr   = goal_arr[keep_idx]
        action_arr = action_arr[keep_idx]
        bid_arr    = bid_arr[keep_idx]
        ptr        = len(keep_idx)
        print(f"  mixed 균등 샘플링 완료: 총 {ptr:,}행 (파일당 최대 {mixed_sample_size:,})", flush=True)

    np.save(meta_path, {
        "n": ptr, "tier": tier_arr, "goal": goal_arr,
        "action": action_arr, "bid": bid_arr,
        "source_signature": source_signature,
        "mixed_sample_size": mixed_sample_size if sampled_mixed else None,
    })
    print(f"  memmap 완료: {ptr:,}행", flush=True)
    return cont_arr, tier_arr, goal_arr, action_arr, bid_arr, ptr


# ── 분할 ────────────────────────────────────────────────────────────────────

def make_split(df: pd.DataFrame, seed: int):
    """Deterministic group split without np.unique(return_inverse=True).

    The previous implementation materialized a 184M-element inverse-code array,
    a full row-id array, and several large group arrays.  Here each biscuit group
    is assigned by a stable 64-bit hash, in bounded chunks.  All rows sharing
    (resource_tier, goal_id, biscuit_id) therefore stay in one split.
    """
    print("  split 계산 중 (chunked group hash)...", flush=True)
    tier = df["resource_tier"].to_numpy(dtype=np.uint8, copy=False)
    goal = df["goal_id"].to_numpy(dtype=np.uint8, copy=False)
    bid = df["biscuit_id"].to_numpy(dtype=np.int64, copy=False)
    actions = df["best_action"].to_numpy(dtype=np.uint8, copy=False)

    n = len(df)
    train_parts, val_parts, test_parts = [], [], []
    chunk_size = 1_000_000
    # SplitMix64 finalizer; unsigned overflow is intentional and deterministic.
    seed_key = np.uint64(seed & 0xFFFFFFFFFFFFFFFF)
    threshold_test = np.uint64(0.15 * (2**64 - 1))
    threshold_val = np.uint64(0.30 * (2**64 - 1))

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        tg = tier[start:end].astype(np.uint64) * np.uint64(10) + goal[start:end].astype(np.uint64)
        # Preserve the same composite group identity used by the previous splitter.
        key = tg * np.uint64(10_000_000_000) + (bid[start:end].astype(np.uint64) % np.uint64(10_000_000_000))
        z = key + seed_key + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        h = z ^ (z >> np.uint64(31))

        local = np.arange(start, end, dtype=np.uint32)
        is_test = h < threshold_test
        is_val = (h >= threshold_test) & (h < threshold_val)
        is_train = ~(is_test | is_val)
        if is_train.any():
            train_parts.append(local[is_train])
        if is_val.any():
            val_parts.append(local[is_val])
        if is_test.any():
            test_parts.append(local[is_test])
        if start == 0 or end == n or (end // chunk_size) % 20 == 0:
            print(f"  split 진행: {end:,}/{n:,}", flush=True)

    train = np.concatenate(train_parts) if train_parts else np.empty(0, dtype=np.uint32)
    val = np.concatenate(val_parts) if val_parts else np.empty(0, dtype=np.uint32)
    test = np.concatenate(test_parts) if test_parts else np.empty(0, dtype=np.uint32)
    del train_parts, val_parts, test_parts

    if min(len(train), len(val), len(test)) == 0:
        raise RuntimeError("A data split is empty")
    if len(train) + len(val) + len(test) != n:
        raise RuntimeError("Split does not cover every row exactly once")

    # Hash-based assignment is group-consistent by construction. Verify classes.
    train_classes = np.unique(actions[train])
    all_classes = np.unique(actions)
    if not np.array_equal(all_classes, train_classes):
        missing = sorted(set(all_classes.tolist()) - set(train_classes.tolist()))
        raise RuntimeError(f"Action classes absent from training split: {missing}")

    print(
        f"  group-hash split 완료: train={len(train):,}, "
        f"val={len(val):,}, test={len(test):,}",
        flush=True,
    )
    return train, val, test


# ── Dataset / Collator ───────────────────────────────────────────────────────

class IndexDataset(Dataset):
    def __init__(self, indices: np.ndarray):
        self.indices = indices
    def __len__(self):  return len(self.indices)
    def __getitem__(self, i): return int(self.indices[i])


def make_collator(cont_arr, tier_arr, goal_arr, action_arr, mean, scale, encode):
    mean  = np.asarray(mean,  dtype=np.float32)
    scale = np.asarray(scale, dtype=np.float32)
    def collate(batch):
        idx   = np.asarray(batch, dtype=np.int64)
        x_c   = (np.asarray(cont_arr[idx],   dtype=np.float32) - mean) / scale
        x_t   = np.eye(5,  dtype=np.float32)[np.asarray(tier_arr[idx],   dtype=np.int64)]
        x_g   = np.eye(10, dtype=np.float32)[np.asarray(goal_arr[idx],   dtype=np.int64)]
        x     = np.concatenate((x_c, x_t, x_g), axis=1)
        y_raw = np.asarray(action_arr[idx], dtype=np.int64)
        y     = encode[y_raw]
        return torch.from_numpy(x), torch.from_numpy(y)
    return collate


# ── 모델 ────────────────────────────────────────────────────────────────────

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
    def forward(self, x): return self.net(x)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(model(x.to(device)).argmax(1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def action_diagnostics(y_true, y_pred, title: str, verbose: bool = True) -> dict:
    """Class-wise action preference, prediction share, precision/recall/F1 and confusions."""
    labels = np.arange(len(ACTIONS))
    names = [ACTIONS[i] for i in labels]
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=names,
        output_dict=True, zero_division=0,
    )
    true_n = np.bincount(y_true, minlength=len(ACTIONS))
    pred_n = np.bincount(y_pred, minlength=len(ACTIONS))
    n = max(len(y_true), 1)
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    result = {
        "true_counts": {ACTIONS[i]: int(true_n[i]) for i in labels},
        "predicted_counts": {ACTIONS[i]: int(pred_n[i]) for i in labels},
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
    }
    if verbose:
        print(f"\\n[{title}] 행동별 선호/성능 (실제 비중 | 예측 비중 | 정밀도 | 재현율 | F1)", flush=True)
        for i, name in enumerate(names):
            m = report[name]
            print(
                f"  {name:<24} {true_n[i]/n:6.1%} | {pred_n[i]/n:6.1%} | "
                f"{m['precision']:.3f} | {m['recall']:.3f} | {m['f1-score']:.3f} "
                f"(n={true_n[i]:,})", flush=True
            )
        for i, name in enumerate(names):
            row = matrix[i].copy()
            row[i] = 0
            if row.sum():
                j = int(row.argmax())
                print(f"  오판 패턴: 실제 {name} → {ACTIONS[j]} 예측 {row[j]:,}건", flush=True)
    return result


def behavior_profiles(action_arr, tier_arr, goal_arr, cont_arr, indices, title: str) -> dict:
    """Summarize observed action choices in bounded-memory chunks."""
    action_counts = np.zeros(len(ACTIONS), dtype=np.int64)
    tier_counts = np.zeros((5, len(ACTIONS)), dtype=np.int64)
    goal_counts = np.zeros((10, len(ACTIONS)), dtype=np.int64)
    feature_sums = np.zeros((len(ACTIONS), len(CONTINUOUS)), dtype=np.float64)
    feature_counts = np.zeros(len(ACTIONS), dtype=np.int64)

    # Do not materialize the entire test feature matrix: the dataset can contain
    # tens of millions of rows and this diagnostic must not cause an OOM.
    chunk_size = 500_000
    for start_idx in range(0, len(indices), chunk_size):
        ix = indices[start_idx:start_idx + chunk_size]
        a = np.asarray(action_arr[ix], dtype=np.int64)
        t = np.asarray(tier_arr[ix], dtype=np.int64)
        g = np.asarray(goal_arr[ix], dtype=np.int64)
        x = np.asarray(cont_arr[ix], dtype=np.float32)

        action_counts += np.bincount(a, minlength=len(ACTIONS))
        for tier in range(5):
            mask = t == tier
            if mask.any():
                tier_counts[tier] += np.bincount(a[mask], minlength=len(ACTIONS))
        for goal in range(10):
            mask = g == goal
            if mask.any():
                goal_counts[goal] += np.bincount(a[mask], minlength=len(ACTIONS))
        for action_id in range(len(ACTIONS)):
            mask = a == action_id
            if mask.any():
                feature_sums[action_id] += x[mask].sum(axis=0, dtype=np.float64)
                feature_counts[action_id] += int(mask.sum())

    total = max(int(action_counts.sum()), 1)
    print(f"\\n[{title}] 관측된 정책 성향", flush=True)
    print("  전체 행동 비중: " + " | ".join(
        f"{ACTIONS[i]}={action_counts[i]/total:.1%}" for i in range(len(ACTIONS))
    ), flush=True)

    by_tier, by_goal, by_action_state = {}, {}, {}
    for tier in range(5):
        denom = int(tier_counts[tier].sum())
        if denom:
            share = tier_counts[tier] / denom
            by_tier[str(tier)] = {ACTIONS[i]: float(share[i]) for i in range(len(ACTIONS))}
            top = np.argsort(share)[::-1][:3]
            print(f"  tier {tier} 선호: " + ", ".join(
                f"{ACTIONS[i]} {share[i]:.1%}" for i in top
            ), flush=True)
    for goal in range(10):
        denom = int(goal_counts[goal].sum())
        if denom:
            share = goal_counts[goal] / denom
            by_goal[str(goal)] = {ACTIONS[i]: float(share[i]) for i in range(len(ACTIONS))}
            top = np.argsort(share)[::-1][:2]
            print(f"  goal {goal} 선호: " + ", ".join(
                f"{ACTIONS[i]} {share[i]:.1%}" for i in top
            ), flush=True)
    print("  행동별 상태 평균(원본 특성값):", flush=True)
    for action_id, name in ACTIONS.items():
        count = int(feature_counts[action_id])
        if count:
            means = feature_sums[action_id] / count
            by_action_state[name] = {
                k: float(v) for k, v in zip(CONTINUOUS, means)
            }
            print(f"    {name} (n={count:,}): " + ", ".join(
                f"{k}={v:.4f}" for k, v in zip(CONTINUOUS, means)
            ), flush=True)

    return {
        "action_counts": {ACTIONS[i]: int(action_counts[i]) for i in range(len(ACTIONS))},
        "action_shares": {
            ACTIONS[i]: float(action_counts[i]/total) for i in range(len(ACTIONS))
        },
        "resource_tier_action_shares": by_tier,
        "goal_action_shares": by_goal,
        "mean_state_by_action": by_action_state,
    }


def adapt_checkpoint_state(model: nn.Module, source_state: dict, source_classes: list[int] | None):
    """Map a legacy variable-width action head into the fixed six-action head.

    Earlier checkpoints used output index 0..N-1 for the sorted actions present
    in that dataset. The current model always uses output index == best_action.
    """
    target_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    output_weight = f"net.{len(HIDDEN) * 4}.weight"
    output_bias = f"net.{len(HIDDEN) * 4}.bias"

    if output_weight not in source_state or output_bias not in source_state:
        raise RuntimeError("체크포인트에 정책 출력층 파라미터가 없습니다.")

    source_rows = int(source_state[output_weight].shape[0])
    if source_classes is None:
        if source_rows != len(ACTIONS):
            raise RuntimeError(
                "구형 체크포인트에 classes 메타데이터가 없고 출력층도 6개가 아닙니다. "
                "행동 인덱스를 안전하게 복원할 수 없습니다."
            )
        source_classes = list(range(len(ACTIONS)))
    else:
        source_classes = [int(value) for value in source_classes]

    if len(source_classes) != source_rows or len(set(source_classes)) != len(source_classes):
        raise RuntimeError(f"잘못된 체크포인트 classes 매핑: {source_classes}")

    for key, target_value in target_state.items():
        if key in (output_weight, output_bias):
            source_value = source_state[key]
            if source_value.shape[1:] != target_value.shape[1:]:
                raise RuntimeError(
                    f"정책 출력층 입력 차원 불일치: {key} "
                    f"{tuple(source_value.shape)} != {tuple(target_value.shape)}"
                )
            for source_index, action_id in enumerate(source_classes):
                if action_id < 0 or action_id >= len(ACTIONS):
                    raise RuntimeError(f"지원하지 않는 action id: {action_id}")
                target_value[action_id].copy_(
                    source_value[source_index].to(
                        device=target_value.device, dtype=target_value.dtype
                    )
                )
        else:
            if key not in source_state or source_state[key].shape != target_value.shape:
                old_shape = tuple(source_state[key].shape) if key in source_state else None
                raise RuntimeError(
                    f"체크포인트 구조 불일치: {key} "
                    f"{old_shape} != {tuple(target_value.shape)}"
                )
            target_state[key] = source_state[key].to(
                device=target_value.device, dtype=target_value.dtype
            )

    exact_action_mapping = source_classes == list(range(len(ACTIONS))) and source_rows == len(ACTIONS)
    return target_state, exact_action_mapping


# ── 학습 루프 ────────────────────────────────────────────────────────────────

def train_stage(
    parquet_dir: Path,
    stage: str,
    output_dir: Path,
    resume_path: str | None,
    epochs: int,
    batch_size: int,
    lr: float,
    patience: int,
    seed: int,
    num_threads: int,
    mixed_sample_size: int | None = None,
) -> Path:
    seed_all(seed)
    torch.set_num_threads(num_threads)
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    cache_dir = output_dir / "mmap_cache"
    cont_arr, tier_arr, goal_arr, action_arr, bid_arr, n_rows = \
        load_parquet_to_memmap(parquet_dir, stage, cache_dir,
                               mixed_sample_size=mixed_sample_size)

    # make_split용 임시 DataFrame (가벼운 컬럼만)
    df_split = pd.DataFrame({
        "resource_tier": tier_arr,
        "goal_id":       goal_arr,
        "biscuit_id":    bid_arr,
        "best_action":   action_arr,
    })
    train_idx, val_idx, test_idx = make_split(df_split, seed)
    print(f"Split — train:{len(train_idx):,} val:{len(val_idx):,} test:{len(test_idx):,}", flush=True)

    # 스케일러: 이전 단계 체크포인트가 있으면 상속, 없으면 새로 fit
    # (단계 전환 시 입력 분포 일관성 유지)
    _inherited_scaler = False
    if resume_path:
        _pre = torch.load(Path(resume_path), map_location="cpu")
        if _pre.get("stage") != stage and "scaler_mean" in _pre and "scaler_scale" in _pre:
            scaler_mean = np.array(_pre["scaler_mean"], dtype=np.float64)
            scale       = np.array(_pre["scaler_scale"], dtype=np.float64)
            _inherited_scaler = True
            print(f"[Scaler] 이전 단계({_pre.get('stage')}) scaler 상속", flush=True)

    if not _inherited_scaler:
        scaler = StandardScaler()
        for start in range(0, len(train_idx), 100_000):
            scaler.partial_fit(np.array(cont_arr[train_idx[start:start + 100_000]]))
        scaler_mean = scaler.mean_
        scale       = np.where(scaler.scale_ == 0, 1.0, scaler.scale_)
        print(f"[Scaler] 새로 fit (n_train={len(train_idx):,})", flush=True)

    # 모든 stage에서 출력 인덱스는 best_action과 동일하게 0..5로 고정한다.
    # Fixed 2에서 action 0이 관측되지 않아도 출력 뉴런은 제거하지 않는다.
    classes = list(range(len(ACTIONS)))
    encode  = np.arange(len(ACTIONS), dtype=np.int64)

    collate = make_collator(cont_arr, tier_arr, goal_arr, action_arr,
                            scaler_mean, scale, encode)

    def make_loader(idx, shuffle):
        return DataLoader(IndexDataset(idx), batch_size=batch_size,
                          shuffle=shuffle, num_workers=0, collate_fn=collate)

    train_loader = make_loader(train_idx, True)
    val_loader   = make_loader(val_idx,   False)
    test_loader  = make_loader(test_idx,  False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    model     = PolicyMLP(20, len(ACTIONS)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn   = nn.CrossEntropyLoss()

    start_epoch = 1
    best_f1     = -1.0
    best_state  = None
    best_epoch  = 0
    stale       = 0
    history     = []

    # 체크포인트 이어받기
    if resume_path:
        resume_file = Path(resume_path)
        if not resume_file.is_file():
            raise FileNotFoundError(f"지정한 체크포인트가 없습니다: {resume_file}")

        ckpt = torch.load(resume_file, map_location=device)
        ckpt_stage = ckpt.get("stage")
        source_classes = ckpt.get("classes")
        adapted_state, exact_action_mapping = adapt_checkpoint_state(
            model, ckpt["model_state"], source_classes
        )
        model.load_state_dict(adapted_state, strict=True)

        if ckpt_stage == stage and exact_action_mapping:
            # 같은 stage + 동일한 6-action 매핑일 때만 optimizer/scheduler까지 복원한다.
            if "optimizer_state" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state"])
            if "scheduler_state" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler_state"])
            start_epoch = int(ckpt["epoch"]) + 1
            best_f1     = ckpt.get("best_val_macro_f1", -1.0)
            best_epoch  = ckpt.get("best_epoch", 0)
            stale       = ckpt.get("stale", 0)
            history     = ckpt.get("history", [])
            old_best = ckpt.get("best_model_state")
            if old_best is not None:
                best_state, _ = adapt_checkpoint_state(model, old_best, source_classes)
            print(
                f"[이어받기] 같은 stage / 6-action 매핑 — epoch {start_epoch}부터 재개 "
                f"(best_f1={best_f1:.4f}, stale={stale})",
                flush=True,
            )
        elif ckpt_stage == stage:
            # 구형 5-action 등 클래스 축이 달랐던 체크포인트: 가중치만 매핑한다.
            # 평가 클래스 구성이 달라지므로 optimizer와 early-stopping 기록은 초기화한다.
            start_epoch = 1
            print(
                f"[이어받기] 구형 action 매핑({source_classes})을 6-action으로 확장. "
                "optimizer/early-stopping 상태는 초기화합니다.",
                flush=True,
            )
        else:
            # 이전 단계에서 가져온 모델은 가중치만 사용하고 새 stage의 epoch 1부터 시작한다.
            start_epoch = 1
            print(
                f"[이어받기] 이전 stage({ckpt_stage}) 가중치를 6-action 모델에 매핑 "
                "→ 새 stage epoch 1 시작",
                flush=True,
            )

    ckpt_path = output_dir / f"checkpoint_stage_{stage}.pt"

    epoch_range = range(start_epoch, epochs + 1) if stale < patience else range(0)
    for epoch in epoch_range:
        t0 = time.time()
        model.train()
        total_loss = seen = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
            seen += len(y)

        y_true, y_pred = predict(model, val_loader, device)
        val_f1  = f1_score(y_true, y_pred, average="macro",
                           labels=np.arange(len(classes)), zero_division=0)
        val_acc = accuracy_score(y_true, y_pred)
        # Epoch마다 어떤 행동을 선호하고, 어떤 행동을 구분하지 못하는지 출력한다.
        val_action_diag = action_diagnostics(
            y_true, y_pred, f"{stage} epoch {epoch} VALIDATION", verbose=True
        )
        scheduler.step()

        ep_hist = {
            "stage": stage, "epoch": epoch,
            "train_loss": total_loss / max(seen, 1),
            "val_accuracy": float(val_acc), "val_macro_f1": float(val_f1),
            "epoch_seconds": time.time() - t0,
        }
        history.append(ep_hist)

        if val_f1 > best_f1:
            best_f1    = float(val_f1)
            best_epoch = epoch
            stale      = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1

        # epoch마다 체크포인트 저장 (6시간 초과 시 이어받기용)
        torch.save({
            "checkpoint_format_version": 2,
            "stage": stage, "epoch": epoch,
            "input_dim": 20, "hidden": HIDDEN,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "best_val_macro_f1": best_f1,
            "best_model_state": best_state,   # best epoch 가중치
            "best_epoch": best_epoch,
            "stale": stale,
            "history": history,
            "classes": classes,
            "scaler_mean": np.asarray(scaler_mean).tolist(),
            "scaler_scale": np.asarray(scale).tolist(),
            "seed": seed,
        }, ckpt_path)
        pd.DataFrame(history).to_csv(output_dir / f"history_{stage}.csv", index=False)

        print(f"[{stage}] epoch {epoch} "
              f"loss={ep_hist['train_loss']:.5f} "
              f"val_acc={val_acc:.4f} val_f1={val_f1:.4f} "
              f"best={best_f1:.4f} sec={ep_hist['epoch_seconds']:.1f}", flush=True)

        if stale >= patience:
            print(f"Early stopping: {patience} epochs without improvement.", flush=True)
            break

    if best_state is None:
        raise RuntimeError("No checkpoint selected")

    model.load_state_dict(best_state)
    y_true, y_pred = predict(model, test_loader, device)
    names  = [ACTIONS[a] for a in classes]
    report = classification_report(y_true, y_pred, labels=np.arange(len(classes)),
                                   target_names=names, output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_true, y_pred, labels=np.arange(len(classes)))
    test_action_diag = action_diagnostics(y_true, y_pred, f"{stage} TEST", verbose=True)
    test_behavior = behavior_profiles(
        action_arr, tier_arr, goal_arr, cont_arr, test_idx, f"{stage} TEST DATA"
    )
    metrics = {
        "stage": stage,
        "test_accuracy":          float(accuracy_score(y_true, y_pred)),
        "test_balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "test_macro_f1":          float(f1_score(y_true, y_pred, average="macro",
                                                   labels=np.arange(len(classes)), zero_division=0)),
        "best_validation_macro_f1": best_f1,
        "best_epoch": best_epoch,
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "action_diagnostics": test_action_diag,
        "observed_behavior_profiles": test_behavior,
        "elapsed_seconds": time.time() - started,
    }
    (output_dir / f"metrics_{stage}.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 최종 모델 저장
    final_path = output_dir / f"mcts_policy_mlp_{stage}.pt"
    torch.save({
        "stage": stage,
        "model_state": best_state,
        "input_dim": 20, "hidden": HIDDEN, "dropout": 0.2,
        "classes": classes, "action_names": ACTIONS,
        "continuous_features": CONTINUOUS,
        "scaler_mean": np.asarray(scaler_mean).tolist(), "scaler_scale": np.asarray(scale).tolist(),
        "categorical_encoding": {"resource_tier": list(range(5)), "goal_id": list(range(10))},
        "metrics": metrics, "seed": seed,
    }, final_path)

    print(f"[{stage}] TEST acc={metrics['test_accuracy']:.4f} "
          f"balanced={metrics['test_balanced_accuracy']:.4f} "
          f"f1={metrics['test_macro_f1']:.4f} "
          f"elapsed={metrics['elapsed_seconds']/60:.1f}min", flush=True)
    return ckpt_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet-dir",  type=Path, default=Path("parquet_v3"))
    parser.add_argument("--output-dir",   type=Path, default=Path("training_output"))
    parser.add_argument("--stage",        choices=STAGE_ORDER, required=True)
    parser.add_argument("--resume",       default=None, help="이전 단계 체크포인트 경로")
    parser.add_argument("--epochs",       type=int, default=50)
    parser.add_argument("--batch-size",   type=int, default=512)
    parser.add_argument("--learning-rate",type=float, default=1e-3)
    parser.add_argument("--patience",     type=int, default=8)
    parser.add_argument("--seed",         type=int, default=SEED)
    parser.add_argument("--num-threads",       type=int, default=2)
    parser.add_argument("--mixed-sample-size", type=int, default=None,
                        help="mixed 단계: 파일당 최대 샘플 행 수 (기본: 제한 없음)")
    parser.add_argument("--arch", choices=["mlp", "slot"], default="mlp",
                        help="mlp: 기존 전역 특성 MLP(기본, 기존 체크포인트 호환). "
                             "slot: 슬롯 인식 모델 + Q 보조 헤드 (parquet_v3 필요, slot_policy.py)")
    parser.add_argument("--sample-per-file", type=int, default=None,
                        help="[slot] 모든 stage: parquet 파일당 최대 사용 행 수 (디스크/메모리 제한용)")
    parser.add_argument("--q-weight", type=float, default=0.3, help="[slot] Q 보조 손실 가중치")
    parser.add_argument("--q-visit-cap", type=float, default=100.0,
                        help="[slot] Q 손실에서 방문 횟수 신뢰도 가중치 상한")
    args = parser.parse_args()

    print(f"=== 단계: {args.stage} (arch={args.arch}) ===", flush=True)

    if args.arch == "slot":
        from slot_policy import train_stage_slot
        train_stage_slot(
            parquet_dir=args.parquet_dir, stage=args.stage, output_dir=args.output_dir,
            resume_path=args.resume, epochs=args.epochs, batch_size=args.batch_size,
            lr=args.learning_rate, patience=args.patience, seed=args.seed,
            num_threads=args.num_threads, sample_per_file=args.sample_per_file,
            q_weight=args.q_weight, q_visit_cap=args.q_visit_cap,
        )
        return

    train_stage(
        parquet_dir=args.parquet_dir,
        stage=args.stage,
        output_dir=args.output_dir,
        resume_path=args.resume,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.learning_rate,
        patience=args.patience,
        seed=args.seed,
        num_threads=args.num_threads,
        mixed_sample_size=args.mixed_sample_size,
    )


if __name__ == "__main__":
    main()
