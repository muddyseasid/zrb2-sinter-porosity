"""Unit tests for post-outage resume reconciliation, merge planning, and budgets."""

from __future__ import annotations

import unittest

from zrb2_sinter_porosity.die_press_intake import (
    PROCESS_MODE_HIGH_VACUUM_LEGACY,
    PROCESS_MODE_STANDARD,
    CleanCavityReading,
    RawCavityReading,
)
from zrb2_sinter_porosity.die_press_intake.service import DiePressIntakeService
from zrb2_sinter_porosity.resume_reconcile import (
    BUDGET_EXCEEDED,
    MERGE_OK,
    SPLIT_POROSITY_GAP,
    SPLIT_RESOURCE_BUDGET,
    BatchRegimeProfile,
    MergePlanner,
    ReconcileEngine,
    ResourceBudget,
    ResourceBudgetGuard,
    ResumeConfig,
    run_canonical_replay,
)
from zrb2_sinter_porosity.resume_reconcile.replay import ReplayRunner
from zrb2_sinter_porosity.sinter_parity_audit import generate_synthetic_readings


def _profile(key: str, seq: int, regime: str, mean: float, count: int = 4, **kw) -> BatchRegimeProfile:
    return BatchRegimeProfile(
        batch_key=key, batch_seq=seq, regime=regime, record_count=count,
        mean_porosity_pct=mean, has_quarantine_signal=kw.get("quarantine", False),
        drift_halt=kw.get("halt", False),
    )


class FakeTracer:
    def __init__(self, peak: int = 2048) -> None:
        self._peak = peak
        self._tracing = False

    def is_tracing(self) -> bool:
        return self._tracing

    def start(self) -> None:
        self._tracing = True

    def stop(self) -> None:
        self._tracing = False

    def reset_peak(self) -> None:
        return None

    def get_traced_memory(self) -> tuple[int, int]:
        return 0, self._peak


class TestMergePlanner(unittest.TestCase):
    def setUp(self) -> None:
        self.budget = ResourceBudget(1000, max_seconds=10.0, peak_memory_kib=10_000.0)

    def test_regime_boundary_forces_split_even_when_homogeneous(self) -> None:
        planner = MergePlanner(ResumeConfig(), self.budget)
        profiles = [
            _profile("b1", 1, PROCESS_MODE_STANDARD, 5.0),
            _profile("b2", 2, PROCESS_MODE_HIGH_VACUUM_LEGACY, 5.0),
            _profile("b3", 3, PROCESS_MODE_STANDARD, 5.0),
        ]
        plan = planner.plan(profiles)
        # No merge unit may span the two regimes; every profile becomes its own unit.
        self.assertEqual(plan.separate_unit_count, 3)
        self.assertEqual(plan.merged_unit_count, 0)
        unit_regimes = {u.regime for u in plan.units}
        self.assertEqual(unit_regimes, {PROCESS_MODE_STANDARD, PROCESS_MODE_HIGH_VACUUM_LEGACY})
        for unit in plan.units:
            self.assertEqual(len(unit.batch_regime_pairs), 1)
            self.assertEqual(unit.batch_regime_pairs[0][1], unit.regime)

    def test_same_regime_within_tolerance_merges(self) -> None:
        planner = MergePlanner(ResumeConfig(merge_mean_porosity_tol_pct=0.5), self.budget)
        profiles = [
            _profile("b1", 1, PROCESS_MODE_STANDARD, 5.0),
            _profile("b2", 2, PROCESS_MODE_STANDARD, 5.2),
        ]
        plan = planner.plan(profiles)
        self.assertEqual(plan.merged_unit_count, 1)
        self.assertEqual(plan.units[0].decision_code, MERGE_OK)
        self.assertEqual(plan.units[0].batch_regime_pairs, (("b1", PROCESS_MODE_STANDARD), ("b2", PROCESS_MODE_STANDARD)))

    def test_porosity_gap_forces_split(self) -> None:
        planner = MergePlanner(ResumeConfig(merge_mean_porosity_tol_pct=0.1), self.budget)
        profiles = [
            _profile("b1", 1, PROCESS_MODE_STANDARD, 5.0),
            _profile("b2", 2, PROCESS_MODE_STANDARD, 8.0),
        ]
        plan = planner.plan(profiles)
        self.assertEqual(plan.separate_unit_count, 2)
        self.assertTrue(all(u.decision_code == SPLIT_POROSITY_GAP for u in plan.units))

    def test_resource_budget_projection_forces_split(self) -> None:
        # Projection always exceeds a tiny ceiling.
        projection = lambda records, units: (50.0, 9_000_000.0)
        planner = MergePlanner(ResumeConfig(), self.budget, projection_fn=projection)
        profiles = [
            _profile("b1", 1, PROCESS_MODE_STANDARD, 5.0),
            _profile("b2", 2, PROCESS_MODE_STANDARD, 5.0),
        ]
        plan = planner.plan(profiles)
        self.assertTrue(all(u.decision_code == SPLIT_RESOURCE_BUDGET for u in plan.units))
        self.assertFalse(plan.budget_projection["within_budget"])

    def test_quarantine_signal_forces_split(self) -> None:
        planner = MergePlanner(ResumeConfig(), self.budget)
        profiles = [
            _profile("b1", 1, PROCESS_MODE_STANDARD, 5.0),
            _profile("b2", 2, PROCESS_MODE_STANDARD, 5.0, quarantine=True),
        ]
        plan = planner.plan(profiles)
        self.assertEqual(plan.merged_unit_count, 0)
        self.assertTrue(all(u.strategy == "SEPARATE" for u in plan.units))


class TestResourceBudgetGuard(unittest.TestCase):
    def test_guard_flags_breach_with_injected_clock_and_tracer(self) -> None:
        budget = ResourceBudget(1000, max_seconds=0.01, peak_memory_kib=1.0)
        ticks = iter([0.0, 0.05])
        guard = ResourceBudgetGuard(budget, clock=lambda: next(ticks), memory_tracer=FakeTracer(peak=4096))
        with guard.measure() as record:
            pass
        self.assertEqual(record["budget_status"], BUDGET_EXCEEDED)
        self.assertFalse(record["budget_detail"]["within_budget"])
        self.assertFalse(record["budget_detail"]["time_ok"])
        self.assertFalse(record["budget_detail"]["memory_ok"])

    def test_guard_accepts_usage_within_ceiling(self) -> None:
        budget = ResourceBudget(1000, max_seconds=10.0, peak_memory_kib=10_000.0)
        ticks = iter([0.0, 0.01])
        guard = ResourceBudgetGuard(budget, clock=lambda: next(ticks), memory_tracer=FakeTracer(peak=1024))
        with guard.measure() as record:
            pass
        self.assertEqual(record["budget_status"], "BUDGET_WITHIN_LIMIT")
        self.assertTrue(record["budget_detail"]["within_budget"])


def _batch_entry(key: str, seq: int, rows, mode: str) -> dict:
    service = DiePressIntakeService()
    cutoff = max(r.event_ts_ms for r in rows)
    accepted = service.ingest_batch(rows, cutoff_ts_ms=cutoff).accepted
    return {
        "batch_key": key,
        "batch_seq": seq,
        "record_count": len(accepted),
        "payload_digest": "x",
        "sum_digest": "y",
        "status": "COMMITTED",
        "payload_record": {"cutoff_ts_ms": cutoff, "accepted": [r.to_dict() for r in accepted]},
    }


def _clean(entry: dict) -> list:
    return [CleanCavityReading.from_dict(r) for r in entry["payload_record"]["accepted"]]


class TestReconcileEngine(unittest.TestCase):
    def _readings(self) -> list:
        rows = generate_synthetic_readings(12, seed=1511)
        return rows

    def test_canonical_replay_is_order_invariant_for_fixed_point_totals(self) -> None:
        rows = self._readings()
        b1 = _batch_entry("b1", 1, rows[:4], PROCESS_MODE_STANDARD)
        b2 = _batch_entry("b2", 2, rows[4:8], PROCESS_MODE_STANDARD)
        b3 = _batch_entry("b3", 3, rows[8:], PROCESS_MODE_STANDARD)
        ordered = [b1, b2, b3]
        _runner_a, snap_a = run_canonical_replay(
            [(e["batch_key"], _clean(e), e["batch_seq"]) for e in ordered]
        )
        shuffled = [b3, b1, b2]
        _runner_b, snap_b = run_canonical_replay(
            [(e["batch_key"], _clean(e), e["batch_seq"]) for e in shuffled]
        )
        # Replay itself sorts internally by batch_seq, so arrival order cannot bias totals.
        self.assertEqual(snap_a.porosity_sum_fp, snap_b.porosity_sum_fp)
        self.assertEqual(snap_a.summary_digest, snap_b.summary_digest)
        self.assertEqual(snap_a.global_weights_fp, snap_b.global_weights_fp)

    def test_engine_books_canonical_truth_and_explains_fast_path(self) -> None:
        rows = self._readings()
        standard = [
            RawCavityReading(**{**r.__dict__, "process_mode": PROCESS_MODE_STANDARD}) for r in rows
        ]
        # Legacy molds at distinct continuation sequences so canonical keys stay unique.
        legacy = [
            RawCavityReading(
                **{**r.__dict__, "reading_seq": r.reading_seq + 20_000,
                   "process_mode": PROCESS_MODE_HIGH_VACUUM_LEGACY}
            )
            for r in rows[:4]
        ]
        b1 = _batch_entry("b1", 1, standard[:4], PROCESS_MODE_STANDARD)
        b2 = _batch_entry("b2", 2, standard[4:8] + legacy, "mixed")
        b3 = _batch_entry("b3", 3, standard[8:], PROCESS_MODE_STANDARD)
        budget = ResourceBudget(1000, max_seconds=10.0, peak_memory_kib=10_000.0)
        engine = ReconcileEngine(ResumeConfig(), budget)
        receipt, state = engine.reconcile([b3, b1, b2])  # deliberately shuffled input
        self.assertEqual(receipt.canonical_batch_count, 3)
        self.assertEqual(receipt.replayed_record_count, 16)
        self.assertIn(receipt.status, {"FAST_PATH_PARITY_OK", "FAST_PATH_FALLBACK_CANONICAL"})
        # Porosity fixed-point totals must always be exact regardless of merge strategy.
        self.assertEqual(receipt.fast_path.porosity_diff_fp, 0)
        self.assertTrue(receipt.fast_path.digest_match)
        # Regime-isolated weights exist for both regimes.
        self.assertIn(PROCESS_MODE_STANDARD, state["regime_weights_fp"])
        self.assertIn(PROCESS_MODE_HIGH_VACUUM_LEGACY, state["regime_weights_fp"])
        # Every planner decision carries an explicit basis.
        for unit in receipt.plan.units:
            self.assertTrue(unit.decision_basis)

    def test_regime_heads_are_independent(self) -> None:
        rows = self._readings()
        standard_entry = _batch_entry(
            "s", 1,
            [RawCavityReading(**{**r.__dict__, "process_mode": PROCESS_MODE_STANDARD}) for r in rows[:4]],
            PROCESS_MODE_STANDARD,
        )
        standard = _clean(standard_entry)
        # Legacy readings reuse the same cavities but at later sequences (continuation
        # data), so their canonical keys do not collide with the standard batch.
        legacy_rows = [
            RawCavityReading(
                **{**r.__dict__, "reading_seq": r.reading_seq + 10_000,
                   "process_mode": PROCESS_MODE_HIGH_VACUUM_LEGACY}
            )
            for r in rows[4:8]
        ]
        legacy = _clean(_batch_entry("l", 2, legacy_rows, PROCESS_MODE_HIGH_VACUUM_LEGACY))
        runner = ReplayRunner()
        runner.apply_batch(standard, epoch_id=1)
        weights_standard_only = tuple(runner.regime_grads[PROCESS_MODE_STANDARD].weights_fp)
        runner.apply_batch(legacy, epoch_id=2)
        # Adding legacy readings must not move the standard head.
        self.assertEqual(
            tuple(runner.regime_grads[PROCESS_MODE_STANDARD].weights_fp),
            weights_standard_only,
        )
        self.assertIn(PROCESS_MODE_HIGH_VACUUM_LEGACY, runner.regime_grads)


if __name__ == "__main__":
    unittest.main()
