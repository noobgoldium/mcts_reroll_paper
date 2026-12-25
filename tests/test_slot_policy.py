#!/usr/bin/env python3
"""slot_policy.py 불변식 테스트 (합성 parquet_v3 사용, LFS/엔진 불필요).

  python tests/test_slot_policy.py
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import preprocess as P  # noqa: E402
import slot_policy as S  # noqa: E402


def make_parquet(path: Path, n_biscuits: int = 400, seed: int = 0, drop: list[str] | None = None):
    """엔진 규칙을 따르는 합성 행: best_action 은 항상 합법·방문됨, 빛도우 슬롯은 미매칭 슬롯만."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    rng = np.random.default_rng(seed)
    rows = []
    for bid in range(n_biscuits):
        for step in range(int(rng.integers(2, 7))):
            matched = (rng.random(4) < 0.3).astype(int)
            legal = 1 | 32                                       # 일반 + STOP
            for s in range(4):
                if not matched[s]:
                    legal |= 1 << (1 + s)
            acts = [a for a in range(6) if legal >> a & 1]
            best = int(rng.choice(acts))
            rows.append((bid, step, matched, legal, best))
    n = len(rows)
    cols = {name: np.zeros(n, dtype=P.NP[kind]) for name, kind in P.SPEC}
    for i, (bid, step, matched, legal, best) in enumerate(rows):
        cols["biscuit_id"][i] = bid
        cols["decision_step"][i] = step
        cols["best_action"][i] = best
        cols["legal_mask"][i] = legal
        for s in range(4):
            cols[f"slot{s}_matched"][i] = matched[s]
    cols["resource_tier"][:] = rng.integers(0, 5, n)
    cols["goal_id"][:] = rng.integers(0, 10, n)
    cols["state_samples"][:] = 100
    for c in P.CONTINUOUS:
        cols[c][:] = rng.random(n)
    cols["progress"][:] = rng.random(n)
    cols["budget_g"][:] = rng.integers(0, 200_000, n)           # uint16 초과 값 포함
    cols["budget_l"][:] = rng.integers(0, 500, n)
    for s in range(4):
        cols[f"slot{s}_opt_idx"][:] = rng.integers(0, 12, n)
        cols[f"slot{s}_tier"][:] = rng.integers(0, 6, n)
        cols[f"slot{s}_value"][:] = rng.random(n) * 10
    for a in range(6):
        vis = np.where((cols["legal_mask"] >> a) & 1, rng.integers(1, 400, n), 0)
        vis[cols["best_action"] == a] = np.maximum(vis[cols["best_action"] == a], 5)
        cols[P.V_COLS[a]][:] = vis
        cols[P.Q_COLS[a]][:] = np.where(vis > 0, rng.random(n) * 3, np.nan)
    cols["best_q"][:] = 1.0
    # 합성 신호: 일반도우가 최선이면 progress 낮게 → 모델이 학습할 거리를 준다
    cols["progress"][cols["best_action"] == 0] *= 0.2
    tbl = {k: v for k, v in cols.items() if not (drop and k in drop)}
    schema = P.arrow_schema()
    if drop:
        import pyarrow as pa  # noqa: F811
        schema = pa.schema([f for f in schema if f.name not in drop])
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(tbl, schema=schema), path)
    return cols


class SlotPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.pq = cls.tmp / "pq"
        cls.cols = {
            "baseline": make_parquet(cls.pq / "baseline_t0.parquet", seed=1),
            "fixed_1": make_parquet(cls.pq / "fixed_1_t0.parquet", n_biscuits=200, seed=2),
            "fixed_2": make_parquet(cls.pq / "fixed_2_t0.parquet", n_biscuits=200, seed=3),
        }

    # ---- 모델 불변식 ---------------------------------------------------------
    def _random_batch(self, n=16, seed=0):
        g = torch.Generator().manual_seed(seed)
        return (torch.randn(n, 5 + 10 + S.N_CONT, generator=g),
                torch.randint(0, S.N_OPT, (n, 4), generator=g),
                torch.randint(0, S.N_TIER, (n, 4), generator=g),
                torch.randn(n, 4, 2, generator=g))

    def test_slot_permutation_equivariance(self):
        torch.manual_seed(0)
        m = S.SlotPolicyNet().eval()
        xg, opt, tier, snum = self._random_batch()
        perm = torch.tensor([2, 0, 3, 1])
        with torch.no_grad():
            l0, q0 = m(xg, opt, tier, snum)
            l1, q1 = m(xg, opt[:, perm], tier[:, perm], snum[:, perm])
        # 입력 슬롯을 perm 으로 재배열하면 빛도우 로짓/Q 도 같은 순서로 재배열되어야 한다
        self.assertTrue(torch.allclose(l0[:, 1:5][:, perm], l1[:, 1:5], atol=1e-5))
        self.assertTrue(torch.allclose(q0[:, 1:5][:, perm], q1[:, 1:5], atol=1e-5))
        # 일반도우/STOP 은 슬롯 순서와 무관
        self.assertTrue(torch.allclose(l0[:, [0, 5]], l1[:, [0, 5]], atol=1e-5))
        self.assertEqual(tuple(l0.shape), (16, 6)); self.assertEqual(tuple(q0.shape), (16, 6))

    def test_illegal_actions_never_selected(self):
        torch.manual_seed(1)
        m = S.SlotPolicyNet().eval()
        xg, opt, tier, snum = self._random_batch(256, 3)
        legal = torch.rand(256, 6) < 0.5
        legal[:, 5] = True
        logits, _ = m(xg, opt, tier, snum)
        pred = logits.masked_fill(~legal, -1e4).argmax(1)
        self.assertTrue(legal[torch.arange(256), pred].all())

    def test_q_loss_ignores_unvisited_and_nan_targets(self):
        qp = torch.randn(8, 6)
        batch = {"qt": torch.zeros(8, 6), "qw": torch.zeros(8, 6)}
        loss, wsum = S.q_loss(qp, batch, torch.device("cpu"))
        self.assertEqual(float(loss), 0.0); self.assertEqual(wsum, 0.0)
        batch["qw"][0, 2] = 1.0; batch["qt"][0, 2] = 5.0
        loss, _ = S.q_loss(qp, batch, torch.device("cpu"))
        self.assertAlmostEqual(float(loss), float(torch.nn.functional.smooth_l1_loss(qp[0, 2], torch.tensor(5.0))), places=5)

    # ---- 데이터 / collator ---------------------------------------------------
    def test_loader_and_collator_columns(self):
        data = S.load_slot_dataset(self.pq, "baseline", self.tmp / "cache_a")
        ref = self.cols["baseline"]
        self.assertEqual(data.n, len(ref["best_action"]))
        # budget_g 가 uint16 을 넘는 값도 보존
        self.assertEqual(float(np.asarray(data.F[:, S.N_CONT - 1 - 1]).max()) , float(ref["budget_g"].max()))
        norm = S.compute_norm(data, np.arange(data.n), 0)
        coll = S.make_slot_collator(data, norm, q_visit_cap=100.0)
        ix = [5, 3, 100, 42]
        b = coll(ix)
        self.assertEqual(b["y"].tolist(), ref["best_action"][ix].astype(int).tolist())     # 입력 순서 보존
        self.assertTrue(b["legal"][torch.arange(4), b["y"]].all())
        for s in range(4):
            self.assertEqual(b["opt"][:, s].tolist(), ref[f"slot{s}_opt_idx"][ix].astype(int).tolist())
            self.assertEqual(b["snum"][:, s, 0].tolist(), ref[f"slot{s}_matched"][ix].astype(float).tolist())
        # 가중치 = min(visits, cap)/cap, 미방문은 0, 상한 1
        v = np.stack([ref[c][ix] for c in P.V_COLS], 1).astype(np.float32)
        self.assertTrue(np.allclose(b["qw"].numpy(), np.minimum(v, 100.0) / 100.0))
        self.assertLessEqual(float(b["qw"].max()), 1.0)
        # 불법 행동은 방문 0 → Q 가중치 0
        self.assertTrue(((~b["legal"].numpy()) <= (b["qw"].numpy() == 0)).all())

    def test_sample_per_file_is_uniform_and_cache_keyed(self):
        d = S.load_slot_dataset(self.pq, "mixed", self.tmp / "cache_m", sample_per_file=300)
        self.assertEqual(d.n, 900)
        d2 = S.load_slot_dataset(self.pq, "mixed", self.tmp / "cache_m", sample_per_file=300)   # 캐시 재사용
        self.assertEqual(d2.n, 900)
        d3 = S.load_slot_dataset(self.pq, "mixed", self.tmp / "cache_m", sample_per_file=100)
        self.assertEqual(d3.n, 300)

    def test_v1_parquet_is_rejected(self):
        make_parquet(self.tmp / "v1" / "baseline_t0.parquet", n_biscuits=20, drop=["slot0_opt_idx", "q_light_0"])
        with self.assertRaisesRegex(RuntimeError, "merged_v3/parquet_v3"):
            S.load_slot_dataset(self.tmp / "v1", "baseline", self.tmp / "cache_v1")

    # ---- 학습 파이프라인 -----------------------------------------------------
    def test_staged_training_inherits_norm_and_resumes(self):
        out = self.tmp / "out"
        kw = dict(parquet_dir=self.pq, output_dir=out, epochs=2, batch_size=128, lr=1e-3,
                  patience=3, seed=0, num_threads=1)
        S.train_stage_slot(stage="baseline", resume_path=None, **kw)
        ck1 = torch.load(out / "checkpoint_stage_baseline.pt", map_location="cpu")
        self.assertEqual(ck1["arch"], "slot")
        S.train_stage_slot(stage="fixed_1", resume_path=str(out / "checkpoint_stage_baseline.pt"), **kw)
        ck2 = torch.load(out / "checkpoint_stage_fixed_1.pt", map_location="cpu")
        self.assertEqual(ck1["norm"], ck2["norm"])                      # 정규화 상속 (단계 간 입력 분포 일치)
        self.assertEqual(ck2["epoch"], 2)
        # 같은 단계 재개: 에폭을 더 늘리면 이어서 진행
        S.train_stage_slot(stage="fixed_1", resume_path=str(out / "checkpoint_stage_fixed_1.pt"),
                           **{**kw, "epochs": 3})
        self.assertEqual(torch.load(out / "checkpoint_stage_fixed_1.pt", map_location="cpu")["epoch"], 3)
        import json
        m = json.loads((out / "metrics_fixed_1.json").read_text())
        for key in ("confusion_matrix", "by_resource_tier", "by_goal", "by_matched_slots",
                    "by_goal_progress", "light_slot_selection", "q_value"):
            self.assertIn(key, m["diagnostics"])
        self.assertEqual(sum(map(sum, m["diagnostics"]["confusion_matrix"])),
                         sum(m["action_diagnostics"]["true_counts"].values()))
        # 후보로 제시된 횟수 ≥ 선택된 횟수 (선택률 ≤ 1)
        sel = m["diagnostics"]["light_slot_selection"]["by_option"]
        self.assertTrue(all(c >= t for c, t in zip(sel["candidates"], sel["true_chosen"])))
        self.assertTrue((out / "mcts_policy_slot_fixed_1.pt").is_file())

    def test_legacy_mlp_checkpoint_is_rejected(self):
        legacy = self.tmp / "legacy.pt"
        torch.save({"stage": "baseline", "epoch": 1, "model_state": {}, "classes": [0, 1, 2, 3, 4, 5]}, legacy)
        with self.assertRaisesRegex(RuntimeError, "arch"):
            S.train_stage_slot(parquet_dir=self.pq, stage="baseline", output_dir=self.tmp / "out_legacy",
                               resume_path=str(legacy), epochs=1, batch_size=128, lr=1e-3, patience=1,
                               seed=0, num_threads=1)


if __name__ == "__main__":
    unittest.main(verbosity=1)
