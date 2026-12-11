"""Unit tests for microcrack_gate drift detection, cavity weights, and quarantine."""

from __future__ import annotations

import math
import unittest

from zrb2_sinter_porosity.boride_shard_sum import ShardSummary
from zrb2_sinter_porosity.microcrack_gate import (
    DriftStatus,
    MicrocrackGateConfig,
    MicrocrackGateService,
    VersionFenceError,
    compute_cavity_weights,
)
from zrb2_sinter_porosity.porosity_center_norm import NormBatchOutput


def _summary(mean_p: float, cavity_means: dict[str, float], count: int = 4) -> ShardSummary:
    return ShardSummary(
        count=count,
        porosity_sum_fp=int(mean_p * count * 10_000_000_000),
        mean_porosity_pct=mean_p,
        mean_densify_ratio=(100.0 - mean_p) / 100.0,
        cavity_mean_porosity=cavity_means,
        summary_digest="d0",
    )


def _norm_out(count: int = 4) -> NormBatchOutput:
    return NormBatchOutput(
        count=count,
        is_empty=(count == 0),
        means={"die_temp_c": 1950.0, "uniaxial_load_mpa": 35.0, "vacuum_pa": 2.5, "soak_min": 60.0},
        stds={"die_temp_c": 5.0, "uniaxial_load_mpa": 1.0, "vacuum_pa": 0.4, "soak_min": 4.0},
        zero_variance_features=(),
        vectors=(),
    )


class TestMicrocrackGate(unittest.TestCase):
    def test_extreme_cavity_scores_avoid_overflow_and_underflow(self) -> None:
        weights = compute_cavity_weights({"CAV-A": 1500.0, "CAV-B": 1499.0, "CAV-C": -1500.0})
        self.assertEqual(len(weights), 3)
        self.assertTrue(all(math.isfinite(w) and w >= 0.0 for w in weights.values()))
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=9)
        self.assertGreater(weights["CAV-A"], weights["CAV-B"])
        self.assertEqual(weights["CAV-C"], 0.0)

    def test_empty_and_non_finite_cavity_scores_handled(self) -> None:
        self.assertEqual(compute_cavity_weights({}), {})
        with self.assertRaises(ValueError):
            compute_cavity_weights({"CAV-A": float("nan")})

    def test_outlier_die_quarantine_isolates_cracked_cavity(self) -> None:
        svc = MicrocrackGateService(MicrocrackGateConfig(quarantine_z_threshold=3.5))
        s = _summary(
            mean_p=6.5,
            cavity_means={"CAV-A": 4.1, "CAV-B": 4.2, "CAV-C": 4.0, "CAV-D": 14.5},
        )
        decision = svc.evaluate_batch(s, _norm_out(), request_version=0, advance_version=1)
        self.assertIn("CAV-D", decision.quarantined_cavities)
        self.assertIn("CAV-D", decision.quarantine_reasons)
        self.assertNotIn("CAV-A", decision.quarantined_cavities)
        self.assertIn(decision.status, (DriftStatus.WARN, DriftStatus.HALT))

    def test_drift_escalation_from_nominal_to_halt(self) -> None:
        svc = MicrocrackGateService()
        s0 = _summary(4.2, {"CAV-A": 4.1, "CAV-B": 4.3, "CAV-C": 4.2})
        d0 = svc.evaluate_batch(s0, _norm_out(), request_version=0, advance_version=1)
        self.assertEqual(d0.status, DriftStatus.NOMINAL)

        s1 = _summary(8.5, {"CAV-A": 8.4, "CAV-B": 8.6, "CAV-C": 8.5})
        d1 = svc.evaluate_batch(s1, _norm_out(), request_version=1, advance_version=2)
        self.assertEqual(d1.status, DriftStatus.HALT)
        self.assertGreaterEqual(d1.drift_score, 3.0)

    def test_version_fencing_blocks_stale_requests_after_rollback_restore(self) -> None:
        svc = MicrocrackGateService()
        s0 = _summary(4.2, {"CAV-A": 4.2, "CAV-B": 4.2, "CAV-C": 4.2})
        svc.evaluate_batch(s0, _norm_out(), request_version=0, next_epoch_id=1, advance_version=1)
        ep1_state = svc.export_state_dict()

        s_bad = _summary(9.0, {"CAV-A": 4.0, "CAV-B": 4.1, "CAV-C": 18.9})
        svc.evaluate_batch(s_bad, _norm_out(), request_version=1, next_epoch_id=2, advance_version=2)
        self.assertIn("CAV-C", svc.quarantined_cavities)

        svc.restore_state_dict(ep1_state, fenced_version=3)
        self.assertEqual(svc.quarantined_cavities, ())
        self.assertEqual(svc.active_version, 3)
        with self.assertRaises(VersionFenceError):
            svc.evaluate_batch(s0, _norm_out(), request_version=2)

    def test_empty_batch_evaluation_returns_nominal_safely(self) -> None:
        svc = MicrocrackGateService()
        d = svc.evaluate_batch(_summary(0.0, {}, count=0), _norm_out(count=0), request_version=0)
        self.assertEqual(d.status, DriftStatus.NOMINAL)
        self.assertEqual(d.cavity_weights, {})


if __name__ == "__main__":
    unittest.main()
