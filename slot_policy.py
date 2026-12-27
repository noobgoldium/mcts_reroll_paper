#!/usr/bin/env python3
"""슬롯 인식 정책 모델 (preprocess.py 의 merged_v3/parquet_v3 스키마 전용).

q1_classifier.py --arch slot 으로 호출된다. 기존 MLP 경로(--arch mlp)와 체크포인트/캐시를
공유하지 않는다 (checkpoint["arch"] == "slot").

구조
  - 슬롯 인코더(4슬롯 가중치 공유): 옵션 종류 embedding + 티어 embedding + (matched, 옵션별 정규화 값)
  - 전역 인코더: state_*_mean, progress, budget_g/l, resource_tier/goal one-hot
  - 빛도우 로짓/Q는 슬롯별로 계산(슬롯 순서에 등변), 일반도우·STOP 은 전역 문맥에서 계산
  - 불법 행동은 로짓 마스킹, Q 는 보조 목표(합법 ∧ 방문 행동만, 방문 횟수 가중·상한)

입력에 쓰지 않는 열(미래/사후 정보): matched_at_switch, goal_achieved, bg_spent, bl_spent,
slot*_match_*, terminal_reason(필터 전용), q_*/visits_*(타깃), best_q.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score,
)
from torch.utils.data import DataLoader

from q1_classifier import (
    ACTIONS, STAGE_FILES, IndexDataset, action_diagnostics, make_split, seed_all,
)

ARCH = "slot"
PARQUET_SCHEMA_VERSION = b"3"
N_ACT = len(ACTIONS)                       # 0=일반, 1..4=빛도우 슬롯0..3, 5=STOP
CONT_COLS = [
    "state_progress_mean", "state_matched_mean", "state_bg_mean",
    "state_bl_mean", "state_score_mean", "progress", "budget_g", "budget_l",
]
N_CONT = len(CONT_COLS)
SLOT_FIELDS = ("opt_idx", "value", "tier", "matched")
Q_COLS = ["q_general", "q_light_0", "q_light_1", "q_light_2", "q_light_3", "q_stop"]
V_COLS = ["visits_general", "visits_light_0", "visits_light_1", "visits_light_2",
          "visits_light_3", "visits_stop"]
LABEL_COLS = ["resource_tier", "goal_id", "best_action", "biscuit_id",
              "state_samples", "terminal_reason"]
SLOT_COLS = [f"slot{s}_{k}" for k in SLOT_FIELDS for s in range(4)]
PARQUET_COLS = CONT_COLS + LABEL_COLS + ["legal_mask"] + SLOT_COLS + Q_COLS + V_COLS
FILTER_COLS = ["state_samples", "terminal_reason", "best_action", "resource_tier", "goal_id"]

N_OPT, N_TIER = 12, 8
# B(uint8) 열 배치
B_OPT, B_TIER, B_MATCH = slice(0, 4), slice(4, 8), slice(8, 12)
B_LEGAL, B_RTIER, B_GOAL, B_ACT = 12, 13, 14, 15
N_B = 16
# F(float32) 열 배치
F_CONT, F_SVAL, F_Q = slice(0, N_CONT), slice(N_CONT, N_CONT + 4), slice(N_CONT + 4, N_CONT + 10)
N_F = N_CONT + 10
VISIT_BUCKETS = [(1, 9), (10, 49), (50, 99), (100, 499), (500, 10**9)]
PROGRESS_EDGES = np.linspace(0.0, 1.0, 6)


# ── 데이터 ───────────────────────────────────────────────────────────────────

class SlotData:
    def __init__(self, F, B, V, bid):
        self.F, self.B, self.V, self.bid = F, B, V, bid
        self.n = len(bid)

    def col_b(self, c: int) -> np.ndarray:
        return np.ascontiguousarray(self.B[:, c])


def _valid_mask(df: pd.DataFrame) -> np.ndarray:
    return (
        (df["state_samples"].to_numpy() > 0)
        & (df["terminal_reason"].to_numpy() == 0)
        & df["best_action"].between(0, 5).to_numpy()
        & df["resource_tier"].between(0, 4).to_numpy()
        & df["goal_id"].between(0, 9).to_numpy()
    )


def load_slot_dataset(parquet_dir: Path, stage: str, cache_dir: Path,
                      sample_per_file: int | None = None, seed: int = 42) -> SlotData:
    """parquet_v3 → 컬럼 묶음 memmap (F float32, B uint8, V uint16). 원본/샘플 설정이 같으면 재사용."""
    import pyarrow.parquet as pq

    files = STAGE_FILES.get(stage)
    if files is None:
        raise ValueError(f"알 수 없는 stage: {stage}")
    missing = [f for f in files if not (parquet_dir / f).exists()]
    files = [f for f in files if f not in missing]
    if missing:
        print(f"  건너뜀 (아직 없는 티어 shard {len(missing)}개): {missing}", flush=True)
    if not files:
        raise FileNotFoundError(f"stage={stage}: 사용 가능한 parquet shard가 없습니다 ({parquet_dir})")
    sig = []
    for fname in files:
        p = parquet_dir / fname
        if not p.exists():
            raise FileNotFoundError(f"Parquet 없음: {p}")
        st = p.stat()
        sig.append([fname, st.st_size, st.st_mtime_ns])
        parquet_file = pq.ParquetFile(p)
        metadata = parquet_file.schema_arrow.metadata or {}
        if (
            metadata.get(b"mcts_csv_schema_version") != PARQUET_SCHEMA_VERSION
            or metadata.get(b"parquet_schema_version") != PARQUET_SCHEMA_VERSION
        ):
            raise RuntimeError(
                f"{p} is not merged_v3/parquet_v3. Re-run preprocess.py from merged_v3."
            )
        missing = set(PARQUET_COLS) - set(parquet_file.schema_arrow.names)
        if missing:
            raise RuntimeError(
                f"{p} 는 slot policy 필수 컬럼이 누락되었습니다 (누락 {sorted(missing)[:5]}...). "
                "merged_v3에서 preprocess.py로 다시 변환하세요.")

    key = f"slot_{stage}_s{sample_per_file}"
    d = cache_dir / key
    meta_path = d / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get("sig") == sig and meta.get("sample") == sample_per_file and \
                meta.get("seed") == seed:
            print(f"  slot 캐시 로드: {d} ({meta['n']:,}행)", flush=True)
            return SlotData(*(np.load(d / f"{k}.npy", mmap_mode="r") for k in ("F", "B", "V")),
                            np.load(d / "bid.npy"))
        print("  slot 캐시 무효화 (원본/샘플 설정 변경)", flush=True)
    d.mkdir(parents=True, exist_ok=True)

    # 패스 1: 유효 행 수 (필터 열만 읽음) + 파일별 샘플 선택
    rng = np.random.default_rng(seed)
    selections, total = [], 0
    for fname in files:
        pf = pq.ParquetFile(parquet_dir / fname)
        n_valid = 0
        for batch in pf.iter_batches(batch_size=500_000, columns=FILTER_COLS):
            n_valid += int(_valid_mask(batch.to_pandas()).sum())
        sel = None
        if sample_per_file is not None and n_valid > sample_per_file:
            sel = np.zeros(n_valid, dtype=bool)
            sel[rng.choice(n_valid, size=sample_per_file, replace=False)] = True
        selections.append(sel)
        kept = n_valid if sel is None else int(sel.sum())
        total += kept
        print(f"  {fname}: 유효 {n_valid:,} → 사용 {kept:,}", flush=True)
    if total == 0:
        raise RuntimeError("유효한 학습 행이 없습니다")

    # 패스 2: 기록
    fmt = np.lib.format.open_memmap
    F = fmt(d / "F.npy", mode="w+", dtype=np.float32, shape=(total, N_F))
    B = fmt(d / "B.npy", mode="w+", dtype=np.uint8, shape=(total, N_B))
    V = fmt(d / "V.npy", mode="w+", dtype=np.uint16, shape=(total, N_ACT))
    bid = np.empty(total, dtype=np.int64)
    ptr = 0
    for fname, sel in zip(files, selections):
        pf = pq.ParquetFile(parquet_dir / fname)
        counter = 0
        for batch in pf.iter_batches(batch_size=200_000, columns=PARQUET_COLS):
            df = batch.to_pandas()
            idx = np.flatnonzero(_valid_mask(df))
            nv = len(idx)
            if sel is not None:
                idx = idx[sel[counter:counter + nv]]
            counter += nv
            n = len(idx)
            if n == 0:
                continue
            sub = df.iloc[idx]
            sl = slice(ptr, ptr + n)
            F[sl, F_CONT] = sub[CONT_COLS].to_numpy(dtype=np.float32)
            F[sl, F_SVAL] = sub[[f"slot{s}_value" for s in range(4)]].to_numpy(dtype=np.float32)
            F[sl, F_Q] = sub[Q_COLS].to_numpy(dtype=np.float32)
            for s in range(4):
                B[sl, s] = sub[f"slot{s}_opt_idx"].to_numpy(dtype=np.uint8)
                B[sl, 4 + s] = sub[f"slot{s}_tier"].to_numpy(dtype=np.uint8)
                B[sl, 8 + s] = sub[f"slot{s}_matched"].to_numpy(dtype=np.uint8)
            B[sl, B_LEGAL] = sub["legal_mask"].to_numpy(dtype=np.uint8)
            B[sl, B_RTIER] = sub["resource_tier"].to_numpy(dtype=np.uint8)
            B[sl, B_GOAL] = sub["goal_id"].to_numpy(dtype=np.uint8)
            B[sl, B_ACT] = sub["best_action"].to_numpy(dtype=np.uint8)
            V[sl] = np.clip(sub[V_COLS].to_numpy(dtype=np.int64), 0, 65535).astype(np.uint16)
            bid[sl] = sub["biscuit_id"].to_numpy(dtype=np.int64)
            ptr += n
        print(f"  {fname}: ptr={ptr:,}", flush=True)
    assert ptr == total, (ptr, total)
    F.flush(); B.flush(); V.flush()
    del F, B, V
    np.save(d / "bid.npy", bid)
    meta_path.write_text(json.dumps({"n": total, "sig": sig, "sample": sample_per_file, "seed": seed}))
    print(f"  slot memmap 완료: {total:,}행", flush=True)
    return SlotData(*(np.load(d / f"{k}.npy", mmap_mode="r") for k in ("F", "B", "V")), bid)


# ── 정규화 통계 ─────────────────────────────────────────────────────────────

def compute_norm(data: SlotData, train_idx: np.ndarray, seed: int) -> dict:
    """train 행에서만: 전역 연속 mean/scale, 옵션별 슬롯 값 mean/std, Q 스케일."""
    n_sum = np.zeros(N_CONT); n_sq = np.zeros(N_CONT); n = 0
    o_cnt = np.zeros(N_OPT); o_sum = np.zeros(N_OPT); o_sq = np.zeros(N_OPT)
    for st in range(0, len(train_idx), 200_000):
        ix = np.sort(train_idx[st:st + 200_000])
        f = np.asarray(data.F[ix], dtype=np.float64)
        b = np.asarray(data.B[ix])
        c = f[:, F_CONT]
        n_sum += c.sum(0); n_sq += (c * c).sum(0); n += len(c)
        sv = f[:, F_SVAL]; so = b[:, B_OPT].astype(np.int64)
        np.add.at(o_cnt, so.ravel(), 1)
        np.add.at(o_sum, so.ravel(), sv.ravel())
        np.add.at(o_sq, so.ravel(), (sv * sv).ravel())
    c_mean = n_sum / n
    c_std = np.sqrt(np.maximum(n_sq / n - c_mean ** 2, 0.0))
    o_mean = np.where(o_cnt > 0, o_sum / np.maximum(o_cnt, 1), 0.0)
    o_std = np.sqrt(np.maximum(np.where(o_cnt > 0, o_sq / np.maximum(o_cnt, 1), 1.0) - o_mean ** 2, 0.0))
    rng = np.random.default_rng(seed)
    sample = np.sort(rng.choice(train_idx, size=min(len(train_idx), 1_000_000), replace=False))
    q = np.asarray(data.F[sample][:, F_Q], dtype=np.float64)
    q = q[np.isfinite(q)]
    q_scale = float(q.mean()) if q.size and q.mean() > 1e-6 else 1.0
    return {
        "cont_mean": c_mean.tolist(),
        "cont_scale": np.where(c_std < 1e-8, 1.0, c_std).tolist(),
        "opt_mean": o_mean.tolist(),
        "opt_std": np.where(o_std < 1e-8, 1.0, o_std).tolist(),
        "q_scale": q_scale,
    }


# ── Collator ────────────────────────────────────────────────────────────────

def make_slot_collator(data: SlotData, norm: dict, q_visit_cap: float):
    cm = np.asarray(norm["cont_mean"], dtype=np.float32)
    cs = np.asarray(norm["cont_scale"], dtype=np.float32)
    om = np.asarray(norm["opt_mean"], dtype=np.float32)
    os_ = np.asarray(norm["opt_std"], dtype=np.float32)
    qs = np.float32(norm["q_scale"])
    eye5, eye10 = np.eye(5, dtype=np.float32), np.eye(10, dtype=np.float32)
    bits = (1 << np.arange(N_ACT)).astype(np.int64)

    def collate(batch):
        ix = np.asarray(batch, dtype=np.int64)
        order = np.argsort(ix)                     # memmap 순차 접근
        sx = ix[order]
        inv = np.empty_like(order); inv[order] = np.arange(len(order))
        f = np.asarray(data.F[sx], dtype=np.float32)[inv]
        b = np.asarray(data.B[sx])[inv]
        v = np.asarray(data.V[sx], dtype=np.float32)[inv]

        rt = b[:, B_RTIER].astype(np.int64); goal = b[:, B_GOAL].astype(np.int64)
        y = b[:, B_ACT].astype(np.int64)
        xg = np.concatenate(((f[:, F_CONT] - cm) / cs, eye5[rt], eye10[goal]), axis=1)
        opt = np.clip(b[:, B_OPT].astype(np.int64), 0, N_OPT - 1)
        tier = np.clip(b[:, B_TIER].astype(np.int64), 0, N_TIER - 1)
        matched = b[:, B_MATCH].astype(np.float32)
        sval = (f[:, F_SVAL] - om[opt]) / os_[opt]
        snum = np.stack((matched, sval), axis=2)

        lm = b[:, B_LEGAL].astype(np.int64)
        legal = ((lm[:, None] & bits[None, :]) > 0)
        legal[np.arange(len(y)), y] = True          # 라벨은 항상 합법으로 취급
        legal[lm == 0] = True                       # 마스크 정보가 없는 행은 마스킹하지 않음

        q = f[:, F_Q]
        qmask = (v > 0) & np.isfinite(q)
        w = np.minimum(v, q_visit_cap) / q_visit_cap * qmask
        t = torch.from_numpy
        return {
            "xg": t(xg), "opt": t(opt), "tier": t(tier), "snum": t(snum.astype(np.float32)),
            "legal": t(legal), "y": t(y),
            "qt": t(np.where(qmask, q / qs, 0.0).astype(np.float32)), "qw": t(w.astype(np.float32)),
            "visits": t(v), "rtier": t(rt), "goal": t(goal),
            "progress": t(f[:, N_CONT - 3].copy()),
            "matched_n": t(b[:, B_MATCH].sum(1).astype(np.int64)),
        }
    return collate


# ── 모델 ────────────────────────────────────────────────────────────────────

class SlotPolicyNet(nn.Module):
    """빛도우 로짓/Q 는 공유 슬롯 인코더로 슬롯마다 계산 → 슬롯 순서를 바꾸면 출력도 같은 순서로 바뀐다."""

    def __init__(self, d_global: int = 5 + 10 + N_CONT, d_slot: int = 64, d_ctx: int = 128,
                 dropout: float = 0.1):
        super().__init__()
        self.cfg = dict(d_global=d_global, d_slot=d_slot, d_ctx=d_ctx, dropout=dropout)
        self.opt_emb = nn.Embedding(N_OPT, 8)
        self.tier_emb = nn.Embedding(N_TIER, 4)
        self.slot_enc = nn.Sequential(
            nn.Linear(8 + 4 + 2, d_slot), nn.LayerNorm(d_slot), nn.ReLU(),
            nn.Linear(d_slot, d_slot), nn.ReLU())
        self.glob_enc = nn.Sequential(nn.Linear(d_global, d_ctx), nn.LayerNorm(d_ctx), nn.ReLU())
        self.ctx = nn.Sequential(
            nn.Linear(d_ctx + 2 * d_slot, d_ctx), nn.LayerNorm(d_ctx), nn.ReLU(), nn.Dropout(dropout))
        self.light = nn.Sequential(nn.Linear(d_slot + d_ctx, 64), nn.ReLU(), nn.Linear(64, 2))
        self.other = nn.Sequential(nn.Linear(d_ctx, 64), nn.ReLU(), nn.Linear(64, 4))

    def forward(self, xg, opt, tier, snum):
        s = self.slot_enc(torch.cat((self.opt_emb(opt), self.tier_emb(tier), snum), dim=-1))
        g = self.glob_enc(xg)
        c = self.ctx(torch.cat((g, s.mean(1), s.max(1).values), dim=-1))
        lt = self.light(torch.cat((s, c[:, None, :].expand(-1, s.shape[1], -1)), dim=-1))
        o = self.other(c)
        logits = torch.cat((o[:, 0:1], lt[:, :, 0], o[:, 2:3]), dim=1)
        q = torch.cat((o[:, 1:2], lt[:, :, 1], o[:, 3:4]), dim=1)
        return logits, q


def forward_batch(model, batch, device):
    logits, q = model(batch["xg"].to(device), batch["opt"].to(device),
                      batch["tier"].to(device), batch["snum"].to(device))
    return logits.masked_fill(~batch["legal"].to(device), -1e4), q


def q_loss(q_pred, batch, device):
    qt, w = batch["qt"].to(device), batch["qw"].to(device)
    per = Fn.smooth_l1_loss(q_pred, qt, reduction="none")
    return (per * w).sum() / w.sum().clamp_min(1e-6), float(w.sum())


# ── 평가 / 진단 ─────────────────────────────────────────────────────────────

class DiagAccumulator:
    """테스트 셋 진단 지표를 배치 단위로 누적한다 (메모리 일정)."""

    def __init__(self, q_scale: float):
        self.qs = q_scale
        z = lambda *s: np.zeros(s, dtype=np.int64)
        self.conf = z(N_ACT, N_ACT)
        self.tier_t, self.tier_p = z(5, N_ACT), z(5, N_ACT)
        self.goal_t, self.goal_p = z(10, N_ACT), z(10, N_ACT)
        self.match_t, self.match_p = z(5, N_ACT), z(5, N_ACT)
        self.prog_t, self.prog_p = z(len(PROGRESS_EDGES) + 1, N_ACT), z(len(PROGRESS_EDGES) + 1, N_ACT)
        self.cand_opt, self.true_opt, self.pred_opt = z(N_OPT), z(N_OPT), z(N_OPT)
        self.cand_tier, self.true_tier, self.pred_tier = z(N_TIER), z(N_TIER), z(N_TIER)
        self.q_cnt = z(N_ACT)
        self.q_sum_t, self.q_sum_p = np.zeros(N_ACT), np.zeros(N_ACT)
        self.q_abs = np.zeros(N_ACT)
        nb = len(VISIT_BUCKETS)
        self.bk_cnt, self.bk_abs = z(nb), np.zeros(nb)
        self.qarg_ok = self.qarg_n = 0

    def update(self, batch, pred, qp):
        y = batch["y"].numpy(); p = pred
        np.add.at(self.conf, (y, p), 1)
        for tgt_t, tgt_p, key, size in ((self.tier_t, self.tier_p, batch["rtier"].numpy(), 5),
                                        (self.goal_t, self.goal_p, batch["goal"].numpy(), 10),
                                        (self.match_t, self.match_p, batch["matched_n"].numpy(), 5)):
            np.add.at(tgt_t, (np.clip(key, 0, size - 1), y), 1)
            np.add.at(tgt_p, (np.clip(key, 0, size - 1), p), 1)
        pb = np.digitize(batch["progress"].numpy(), PROGRESS_EDGES)
        np.add.at(self.prog_t, (pb, y), 1); np.add.at(self.prog_p, (pb, p), 1)

        legal = batch["legal"].numpy(); opt = batch["opt"].numpy(); tier = batch["tier"].numpy()
        cand = legal[:, 1:5]
        rows = np.arange(len(y))
        for s in range(4):
            np.add.at(self.cand_opt, opt[cand[:, s], s], 1)
            np.add.at(self.cand_tier, tier[cand[:, s], s], 1)
            mt, mp = y == 1 + s, p == 1 + s
            np.add.at(self.true_opt, opt[mt, s], 1); np.add.at(self.pred_opt, opt[mp, s], 1)
            np.add.at(self.true_tier, tier[mt, s], 1); np.add.at(self.pred_tier, tier[mp, s], 1)

        v = batch["visits"].numpy(); valid = batch["qw"].numpy() > 0
        qt = batch["qt"].numpy() * self.qs; qpr = qp * self.qs
        for a in range(N_ACT):
            m = valid[:, a]
            if m.any():
                self.q_cnt[a] += int(m.sum()); self.q_sum_t[a] += float(qt[m, a].sum())
                self.q_sum_p[a] += float(qpr[m, a].sum()); self.q_abs[a] += float(np.abs(qpr[m, a] - qt[m, a]).sum())
        err = np.abs(qpr - qt)
        for i, (lo, hi) in enumerate(VISIT_BUCKETS):
            m = valid & (v >= lo) & (v <= hi)
            self.bk_cnt[i] += int(m.sum()); self.bk_abs[i] += float(err[m].sum())
        has = valid.any(1)
        if has.any():
            masked = np.where(valid, qpr, -np.inf)
            self.qarg_ok += int((masked[has].argmax(1) == y[has]).sum()); self.qarg_n += int(has.sum())

    def result(self) -> dict:
        names = [ACTIONS[i] for i in range(N_ACT)]
        share = lambda m: {k: {names[a]: float(r[a] / max(r.sum(), 1)) for a in range(N_ACT)}
                           for k, r in ((str(i), m[i]) for i in range(len(m))) if r.sum() > 0}
        rate = lambda c, d: [float(x / y) if y else None for x, y in zip(c, d)]
        # np.digitize(x, edges): 0 → x<edges[0], i → edges[i-1] <= x < edges[i], 마지막 → x>=edges[-1]
        bins = ["<0.0"] + [f"{lo:.1f}-{hi:.1f}" for lo, hi in zip(PROGRESS_EDGES[:-1], PROGRESS_EDGES[1:])] + [">=1.0"]
        prog = lambda m: {bins[i]: {names[a]: float(m[i][a] / max(m[i].sum(), 1)) for a in range(N_ACT)}
                          for i in range(len(m)) if m[i].sum() > 0}
        mae = lambda s, c: float(s / c) if c else None
        return {
            "confusion_matrix": self.conf.tolist(),
            "by_resource_tier": {"true": share(self.tier_t), "pred": share(self.tier_p)},
            "by_goal": {"true": share(self.goal_t), "pred": share(self.goal_p)},
            "by_matched_slots": {"true": share(self.match_t), "pred": share(self.match_p)},
            "by_goal_progress": {"true": prog(self.prog_t), "pred": prog(self.prog_p)},
            "light_slot_selection": {
                "by_option": {"candidates": self.cand_opt.tolist(), "true_chosen": self.true_opt.tolist(),
                              "pred_chosen": self.pred_opt.tolist(),
                              "true_rate": rate(self.true_opt, self.cand_opt),
                              "pred_rate": rate(self.pred_opt, self.cand_opt)},
                "by_slot_tier": {"candidates": self.cand_tier.tolist(), "true_chosen": self.true_tier.tolist(),
                                 "pred_chosen": self.pred_tier.tolist(),
                                 "true_rate": rate(self.true_tier, self.cand_tier),
                                 "pred_rate": rate(self.pred_tier, self.cand_tier)},
            },
            "q_value": {
                "per_action": {names[a]: {
                    "n": int(self.q_cnt[a]),
                    "mean_true_q": mae(self.q_sum_t[a], self.q_cnt[a]),
                    "mean_pred_q": mae(self.q_sum_p[a], self.q_cnt[a]),
                    "mae": mae(self.q_abs[a], self.q_cnt[a])} for a in range(N_ACT)},
                "mae_by_visit_bucket": {f"{lo}-{hi if hi < 10**9 else 'inf'}": {
                    "n": int(self.bk_cnt[i]), "mae": mae(self.bk_abs[i], self.bk_cnt[i])}
                    for i, (lo, hi) in enumerate(VISIT_BUCKETS)},
                "pred_q_argmax_agreement": mae(self.qarg_ok, self.qarg_n),
            },
        }


@torch.no_grad()
def evaluate(model, loader, device, q_scale: float, diag: bool = False):
    model.eval()
    ys, ps = [], []
    ce_sum = n = 0
    q_abs = q_w = 0.0
    acc = DiagAccumulator(q_scale) if diag else None
    for batch in loader:
        logits, qp = forward_batch(model, batch, device)
        y = batch["y"].to(device)
        ce_sum += float(Fn.cross_entropy(logits, y, reduction="sum")); n += len(y)
        w = batch["qw"].to(device)
        q_abs += float((torch.abs(qp - batch["qt"].to(device)) * w).sum()); q_w += float(w.sum())
        pred = logits.argmax(1).cpu().numpy()
        ys.append(batch["y"].numpy().astype(np.uint8)); ps.append(pred.astype(np.uint8))
        if acc is not None:
            acc.update(batch, pred, qp.cpu().numpy())
    y_true, y_pred = np.concatenate(ys).astype(np.int64), np.concatenate(ps).astype(np.int64)
    out = {"y_true": y_true, "y_pred": y_pred, "loss": ce_sum / max(n, 1),
           "q_mae_norm": q_abs / q_w if q_w else None}
    if acc is not None:
        out["diag"] = acc.result()
    return out


# ── 학습 ────────────────────────────────────────────────────────────────────

def train_stage_slot(parquet_dir: Path, stage: str, output_dir: Path, resume_path: str | None,
                     epochs: int, batch_size: int, lr: float, patience: int, seed: int,
                     num_threads: int, sample_per_file: int | None = None,
                     q_weight: float = 0.3, q_visit_cap: float = 100.0) -> Path:
    seed_all(seed)
    torch.set_num_threads(num_threads)
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    data = load_slot_dataset(parquet_dir, stage, output_dir / "mmap_cache", sample_per_file)
    df_split = pd.DataFrame({
        "resource_tier": data.col_b(B_RTIER), "goal_id": data.col_b(B_GOAL),
        "biscuit_id": data.bid, "best_action": data.col_b(B_ACT)})
    train_idx, val_idx, test_idx = make_split(df_split, seed)
    del df_split
    print(f"Split — train:{len(train_idx):,} val:{len(val_idx):,} test:{len(test_idx):,}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    model = SlotPolicyNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    start_epoch, best_f1, best_epoch, stale, history, best_state, norm = 1, -1.0, 0, 0, [], None, None
    if resume_path:
        rp = Path(resume_path)
        if not rp.is_file():
            raise FileNotFoundError(f"지정한 체크포인트가 없습니다: {rp}")
        ckpt = torch.load(rp, map_location=device)
        if ckpt.get("arch") != ARCH:
            raise RuntimeError(
                f"{rp} 는 arch={ckpt.get('arch')!r} 체크포인트입니다. slot 모델은 같은 구조의 "
                "체크포인트만 이어받을 수 있습니다 (기존 MLP 체크포인트와 호환되지 않음).")
        model.load_state_dict(ckpt["model_state"])
        norm = ckpt["norm"]                         # 단계가 바뀌어도 입력 정규화는 상속한다
        if ckpt.get("stage") == stage:
            optimizer.load_state_dict(ckpt["optimizer_state"]); scheduler.load_state_dict(ckpt["scheduler_state"])
            start_epoch = int(ckpt["epoch"]) + 1
            best_f1, best_epoch = ckpt.get("best_val_macro_f1", -1.0), ckpt.get("best_epoch", 0)
            stale, history = ckpt.get("stale", 0), ckpt.get("history", [])
            best_state = ckpt.get("best_model_state")
            print(f"[이어받기] 같은 stage — epoch {start_epoch}부터 (best_f1={best_f1:.4f}, stale={stale})", flush=True)
        else:
            print(f"[이어받기] 이전 stage({ckpt.get('stage')}) 가중치+정규화 상속 → epoch 1 시작", flush=True)
    if norm is None:
        print("[정규화] 새로 계산", flush=True)
        norm = compute_norm(data, train_idx, seed)
    print(f"[정규화] q_scale={norm['q_scale']:.4f}", flush=True)

    collate = make_slot_collator(data, norm, q_visit_cap)
    mk = lambda ix, sh: DataLoader(IndexDataset(ix), batch_size=batch_size, shuffle=sh,
                                   num_workers=0, collate_fn=collate)
    train_loader, val_loader, test_loader = mk(train_idx, True), mk(val_idx, False), mk(test_idx, False)

    ckpt_path = output_dir / f"checkpoint_stage_{stage}.pt"
    for epoch in (range(start_epoch, epochs + 1) if stale < patience else range(0)):
        t0 = time.time()
        model.train()
        tot = ce_tot = q_tot = 0.0; seen = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits, qp = forward_batch(model, batch, device)
            ce = Fn.cross_entropy(logits, batch["y"].to(device))
            ql, _ = q_loss(qp, batch, device)
            loss = ce + q_weight * ql
            loss.backward(); optimizer.step()
            nb = len(batch["y"]); seen += nb
            tot += loss.item() * nb; ce_tot += ce.item() * nb; q_tot += ql.item() * nb
        scheduler.step()
        ev = evaluate(model, val_loader, device, norm["q_scale"])
        val_f1 = f1_score(ev["y_true"], ev["y_pred"], average="macro", labels=np.arange(N_ACT), zero_division=0)
        val_acc = accuracy_score(ev["y_true"], ev["y_pred"])
        rec = {"stage": stage, "epoch": epoch, "train_loss": tot / max(seen, 1),
               "train_ce": ce_tot / max(seen, 1), "train_q_loss": q_tot / max(seen, 1),
               "val_loss": ev["loss"], "val_q_mae_norm": ev["q_mae_norm"],
               "val_accuracy": float(val_acc), "val_macro_f1": float(val_f1),
               "epoch_seconds": time.time() - t0}
        history.append(rec)
        if val_f1 > best_f1:
            best_f1, best_epoch, stale = float(val_f1), epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        torch.save({
            "checkpoint_format_version": 3, "arch": ARCH, "stage": stage, "epoch": epoch,
            "model_cfg": model.cfg, "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
            "best_val_macro_f1": best_f1, "best_model_state": best_state, "best_epoch": best_epoch,
            "stale": stale, "history": history, "norm": norm, "seed": seed,
        }, ckpt_path)
        pd.DataFrame(history).to_csv(output_dir / f"history_{stage}.csv", index=False)
        qm = rec["val_q_mae_norm"]
        print(f"[{stage}] epoch {epoch} loss={rec['train_loss']:.5f} ce={rec['train_ce']:.5f} "
              f"val_loss={rec['val_loss']:.5f} val_acc={val_acc:.4f} val_f1={val_f1:.4f} "
              f"q_mae={'n/a' if qm is None else f'{qm:.4f}'} best={best_f1:.4f} "
              f"sec={rec['epoch_seconds']:.1f}", flush=True)
        if stale >= patience:
            print(f"Early stopping: {patience} epochs without improvement.", flush=True)
            break

    if best_state is None:
        raise RuntimeError("No checkpoint selected")
    model.load_state_dict(best_state)
    ev = evaluate(model, test_loader, device, norm["q_scale"], diag=True)
    y_true, y_pred = ev["y_true"], ev["y_pred"]
    labels = np.arange(N_ACT)
    names = [ACTIONS[i] for i in labels]
    metrics = {
        "stage": stage, "arch": ARCH,
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "test_balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "test_macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "test_loss": ev["loss"], "test_q_mae_norm": ev["q_mae_norm"], "q_scale": norm["q_scale"],
        "best_validation_macro_f1": best_f1, "best_epoch": best_epoch,
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, target_names=names, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "action_diagnostics": action_diagnostics(y_true, y_pred, f"{stage} TEST", verbose=True),
        "diagnostics": ev["diag"],
        "elapsed_seconds": time.time() - started,
    }
    (output_dir / f"metrics_{stage}.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    torch.save({
        "arch": ARCH, "stage": stage, "model_cfg": model.cfg, "model_state": best_state,
        "norm": norm, "action_names": ACTIONS, "cont_cols": CONT_COLS,
        "metrics": {k: metrics[k] for k in ("test_accuracy", "test_macro_f1", "test_q_mae_norm")},
        "seed": seed,
    }, output_dir / f"mcts_policy_slot_{stage}.pt")
    qm = metrics["test_q_mae_norm"]
    print(f"[{stage}] TEST acc={metrics['test_accuracy']:.4f} balanced={metrics['test_balanced_accuracy']:.4f} "
          f"f1={metrics['test_macro_f1']:.4f} q_mae={'n/a' if qm is None else f'{qm:.4f}'} "
          f"elapsed={metrics['elapsed_seconds']/60:.1f}min", flush=True)
    return ckpt_path
