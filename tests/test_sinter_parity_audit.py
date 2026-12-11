"""Unit tests for sinter_parity_audit six-mode parity, fault replay, and benchmarks."""

from __future__ import annotations

import unittest

from zrb2_sinter_porosity.sinter_parity_audit import (
    AuditConfig,
    SinterParityAuditService,
    generate_synthetic_readings,
)


class TestSinterParityAudit(unittest.TestCase):
    def test_six_mode_parity_exact_equality(self) -> None:
        audit = SinterParityAuditService(AuditConfig(micro_batch_size=3, shuffle_seed=1511))
        readings = generate_synthetic_readings(15, seed=1511)
        report = audit.verify_six_modes(readings, cutoff_ts_ms=readings[-1].event_ts_ms)
        self.assertTrue(report.all_equal)
        self.assertEqual(report.mismatched_modes, ())
        self.assertEqual(report.max_porosity_diff_fp, 0)
        self.assertEqual(report.max_weight_diff_fp, 0)
        self.assertEqual(
            set(report.modes.keys()),
            {"single", "micro", "full", "shuffled", "sharded", "padded"},
        )

    def test_fault_replay_passes_all_invariant_checks(self) -> None:
        audit = SinterParityAuditService()
        report = audit.run_fault_replay()
        self.assertTrue(report.all_passed)
        names = {chk.name for chk in report.checks}
        self.assertIn("six_mode_parity", names)
        self.assertIn("large_offset_shift_invariance", names)
        self.assertIn("causal_cutoff_guard", names)
        self.assertIn("extreme_cavity_weights_stability", names)
        self.assertIn("late_retraction_exact_inverse", names)
        self.assertIn("cross_module_rollback_fencing", names)

    def test_benchmark_reports_throughput_latency_and_peak_memory(self) -> None:
        audit = SinterParityAuditService()
        rep = audit.run_benchmark(items=80, batches=4)
        self.assertEqual(rep.items, 80)
        self.assertEqual(rep.batches, 4)
        self.assertGreater(rep.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(rep.p95_ms, rep.p50_ms)
        self.assertGreater(rep.peak_memory_kib, 0.0)

    def test_synthetic_generator_is_deterministic(self) -> None:
        r1 = generate_synthetic_readings(10, seed=42)
        r2 = generate_synthetic_readings(10, seed=42)
        self.assertEqual(r1, r2)
        self.assertEqual(len(r1), 10)

    def test_invalid_benchmark_params_rejected(self) -> None:
        audit = SinterParityAuditService()
        with self.assertRaises(ValueError):
            audit.run_benchmark(items=0, batches=2)
        with self.assertRaises(ValueError):
            audit.run_benchmark(items=10, batches=0)

    def test_report_serialization_contains_expected_keys(self) -> None:
        audit = SinterParityAuditService()
        readings = generate_synthetic_readings(6, seed=7)
        parity_dict = audit.verify_six_modes(readings, readings[-1].event_ts_ms).to_dict()
        self.assertTrue(parity_dict["all_equal"])
        self.assertIn("modes", parity_dict)
        bench_dict = audit.run_benchmark(items=30, batches=3).to_dict()
        self.assertIn("peak_memory_kib", bench_dict)
        self.assertIn("p95_ms", bench_dict)


if __name__ == "__main__":
    unittest.main()
