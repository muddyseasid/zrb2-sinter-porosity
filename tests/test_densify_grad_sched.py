"""Unit tests for densify_grad_sched warm-restart clipped gradient accumulation."""

from __future__ import annotations

import unittest

from zrb2_sinter_porosity.densify_grad_sched import (
    DensifyGradSchedService,
    EpochFenceError,
    GradSchedConfig,
    compute_warm_restart_lr,
)
from zrb2_sinter_porosity.porosity_center_norm import NormalizedCavityVector


def _vec(seq: int, z: tuple[float, float, float, float], porosity: float) -> NormalizedCavityVector:
    return NormalizedCavityVector(
        press_unit="HP-01",
        die_cavity="CAV-A",
        reading_seq=seq,
        shard_id=seq % 4,
        apparent_porosity_pct=porosity,
        z_features=z,
    )


class TestDensifyGradSched(unittest.TestCase):
    def test_micro_batch_staging_matches_full_batch_exact_weights(self) -> None:
        vecs = [
            _vec(1, (-1.2, -0.5, 0.8, -0.3), 6.2),
            _vec(2, (0.4, 0.9, -0.4, 0.6), 4.1),
            _vec(3, (1.1, 0.2, -0.9, 1.0), 3.4),
            _vec(4, (-0.3, -0.6, 0.5, -1.3), 5.8),
        ]
        full_svc = DensifyGradSchedService()
        full_stage = full_svc.stage_micro_batch(vecs, batch_epoch=0)
        full_step = full_svc.step_epoch(next_epoch_id=1)

        micro_svc = DensifyGradSchedService()
        for v in reversed(vecs):
            micro_stage = micro_svc.stage_micro_batch([v], batch_epoch=0)
        micro_step = micro_svc.step_epoch(next_epoch_id=1)

        self.assertEqual(full_stage.grad_sum_fp, micro_stage.grad_sum_fp)
        self.assertEqual(full_step.weights_fp, micro_step.weights_fp)

    def test_coordinate_clipping_bounds_extreme_gradients(self) -> None:
        cfg = GradSchedConfig(base_lr=0.1, min_lr=0.01, restart_period=4, clip_bound=1.0)
        svc = DensifyGradSchedService(config=cfg)
        extreme_vec = _vec(1, (10.0, -10.0, 5.0, -5.0), 95.0)
        svc.stage_micro_batch([extreme_vec], batch_epoch=0)
        rcpt = svc.step_epoch(next_epoch_id=1)
        self.assertTrue(len(rcpt.clipped_coords) >= 4)
        for coord_fp in rcpt.mean_grad_fp:
            self.assertLessEqual(abs(coord_fp), 10_000_000_000)

    def test_warm_restart_schedule_decays_and_restarts(self) -> None:
        cfg = GradSchedConfig(base_lr=0.08, min_lr=0.01, restart_period=4, clip_bound=2.0)
        lr0 = compute_warm_restart_lr(0, cfg)
        lr2 = compute_warm_restart_lr(2, cfg)
        lr3 = compute_warm_restart_lr(3, cfg)
        lr4 = compute_warm_restart_lr(4, cfg)
        self.assertAlmostEqual(lr0, 0.08, places=6)
        self.assertLess(lr3, lr2)
        self.assertLess(lr2, lr0)
        self.assertAlmostEqual(lr4, lr0, places=9)

    def test_epoch_fence_rejects_stale_or_future_batch_epoch(self) -> None:
        svc = DensifyGradSchedService()
        v = _vec(1, (0.1, 0.2, -0.1, 0.0), 4.5)
        with self.assertRaises(EpochFenceError):
            svc.stage_micro_batch([v], batch_epoch=2)

    def test_snapshot_restore_purges_uncommitted_staged_gradients(self) -> None:
        svc = DensifyGradSchedService()
        v1 = _vec(1, (0.5, 0.5, -0.5, 0.2), 4.0)
        v2 = _vec(2, (-1.0, -0.8, 1.2, -0.7), 7.5)
        svc.stage_micro_batch([v1], batch_epoch=0)
        svc.step_epoch(next_epoch_id=1)
        ep1_snap = svc.export_state_dict()
        ep1_weights = svc.weights_fp

        svc.stage_micro_batch([v2], batch_epoch=1)
        self.assertEqual(svc.staged_count, 1)
        svc.restore_state_dict(ep1_snap)
        self.assertEqual(svc.staged_count, 0)
        self.assertEqual(svc.weights_fp, ep1_weights)
        self.assertEqual(svc.epoch_id, 1)

    def test_empty_step_advances_epoch_without_mutating_weights(self) -> None:
        svc = DensifyGradSchedService()
        before = svc.weights_fp
        rcpt = svc.step_epoch(next_epoch_id=1)
        self.assertEqual(rcpt.applied_samples, 0)
        self.assertEqual(rcpt.weights_fp, before)
        self.assertEqual(svc.epoch_id, 1)
        self.assertEqual(svc.step_num, 0)


if __name__ == "__main__":
    unittest.main()
