"""Six-mode execution parity verification, fault-replay suite, and tracemalloc benchmarking."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from collections.abc import Sequence

from zrb2_sinter_porosity.boride_shard_sum.service import BorideShardSumService, merge_accumulators
from zrb2_sinter_porosity.densify_grad_sched.service import DensifyGradSchedService
from zrb2_sinter_porosity.die_press_intake.contracts import CleanCavityReading, RawCavityReading
from zrb2_sinter_porosity.die_press_intake.service import DiePressIntakeService
from zrb2_sinter_porosity.hotpress_wal_store.service import HotPressWalStore
from zrb2_sinter_porosity.microcrack_gate.contracts import VersionFenceError
from zrb2_sinter_porosity.microcrack_gate.service import MicrocrackGateService, compute_cavity_weights
from zrb2_sinter_porosity.porosity_center_norm.contracts import FEATURE_NAMES
from zrb2_sinter_porosity.porosity_center_norm.service import PorosityCenterNormService, merge_anchor_stats
from zrb2_sinter_porosity.sinter_parity_audit.contracts import (
    AuditConfig,
    BenchmarkReport,
    FaultCheckResult,
    FaultReplayReport,
    ModeExecutionSnapshot,
    ParityAuditReport,
)


def generate_synthetic_readings(
    count: int,
    seed: int = 1511,
    base_ts_ms: int = 1_700_000_000_000,
) -> list[RawCavityReading]:
    """Generates deterministic ZrB2 hot-press ceramic telemetry across presses and cavities."""
    rng = random.Random(seed)
    presses, cavities = ("HP-01", "HP-02"), ("CAV-A", "CAV-B", "CAV-C", "CAV-D")
    readings: list[RawCavityReading] = []
    for idx in range(count):
        temp_c = round(1945.0 + rng.uniform(-18.0, 22.0), 4)
        load_mpa = round(35.0 + rng.uniform(-4.0, 5.0), 4)
        vac_pa = round(3.2 + rng.uniform(-1.5, 2.5), 4)
        soak_min = round(60.0 + rng.uniform(-10.0, 15.0), 4)
        raw_p = 6.5 - 0.04 * (temp_c - 1950.0) - 0.12 * (load_mpa - 35.0) + 0.18 * (vac_pa - 3.0) - 0.03 * (soak_min - 60.0)
        porosity = round(max(0.8, min(18.0, raw_p + rng.uniform(-0.35, 0.35))), 4)
        readings.append(
            RawCavityReading(
                presses[idx % 2], cavities[idx % 4], idx + 1, base_ts_ms + idx * 1000,
                temp_c, load_mpa, vac_pa, soak_min, porosity, False,
            )
        )
    return readings


class SinterParityAuditService:
    """Audits six-mode batch parity, rollback fencing, and bounded O(N) memory scaling."""

    def __init__(self, config: AuditConfig | None = None) -> None:
        self._config = config or AuditConfig()

    def _run_chunked_mode(
        self, mode: str, chunks: Sequence[Sequence[RawCavityReading]], cutoff_ts_ms: int
    ) -> ModeExecutionSnapshot:
        intake, norm = DiePressIntakeService(), PorosityCenterNormService()
        reducer, grad, gate = BorideShardSumService(), DensifyGradSchedService(), MicrocrackGateService()
        clean_chunks: list[tuple[CleanCavityReading, ...]] = []
        for chunk in chunks:
            res = intake.ingest_batch(chunk, cutoff_ts_ms=cutoff_ts_ms)
            if res.accepted:
                clean_chunks.append(res.accepted)
                norm.absorb_readings(res.accepted)
                reducer.absorb_readings(res.accepted)
        staged = grad.stage_micro_batch([], batch_epoch=0)
        for grp in clean_chunks:
            staged = grad.stage_micro_batch(norm.transform_readings(grp).vectors, batch_epoch=0)
        all_clean = tuple(rec for grp in clean_chunks for rec in grp)
        full_norm = norm.transform_readings(all_clean)
        step_rcpt = grad.step_epoch(next_epoch_id=1)
        summary = reducer.summarize(reducer.accumulator)
        decision = gate.evaluate_batch(summary, full_norm, request_version=0, next_epoch_id=1)
        return ModeExecutionSnapshot(
            mode, summary.count, summary.porosity_sum_fp, summary.summary_digest,
            staged.grad_sum_fp, step_rcpt.weights_fp, decision.cavity_weights, decision.drift_score,
        )

    def _run_sharded_mode(self, readings: Sequence[RawCavityReading], cutoff_ts_ms: int) -> ModeExecutionSnapshot:
        intake_res = DiePressIntakeService().ingest_batch(readings, cutoff_ts_ms=cutoff_ts_ms)
        norm, reducer = PorosityCenterNormService(), BorideShardSumService()
        grad, gate = DensifyGradSchedService(), MicrocrackGateService()
        merged_stats = norm.compute_batch_stats([])
        merged_acc = reducer.reduce_readings([])
        for sid in sorted(intake_res.shard_buckets):
            rows = intake_res.shard_buckets[sid]
            s_stats = norm.compute_batch_stats(rows)
            for name in FEATURE_NAMES:
                merged_stats[name] = merge_anchor_stats(merged_stats[name], s_stats[name])
            merged_acc = merge_accumulators(merged_acc, reducer.reduce_readings(rows))
        staged = grad.stage_micro_batch([], batch_epoch=0)
        for sid in sorted(intake_res.shard_buckets):
            vecs = norm.transform_readings(intake_res.shard_buckets[sid], reference_stats=merged_stats).vectors
            staged = grad.stage_micro_batch(vecs, batch_epoch=0)
        full_norm = norm.transform_readings(intake_res.accepted, reference_stats=merged_stats)
        step_rcpt = grad.step_epoch(next_epoch_id=1)
        summary = reducer.summarize(merged_acc)
        decision = gate.evaluate_batch(summary, full_norm, request_version=0, next_epoch_id=1)
        return ModeExecutionSnapshot(
            "sharded", summary.count, summary.porosity_sum_fp, summary.summary_digest,
            staged.grad_sum_fp, step_rcpt.weights_fp, decision.cavity_weights, decision.drift_score,
        )

    def verify_six_modes(self, readings: Sequence[RawCavityReading], cutoff_ts_ms: int) -> ParityAuditReport:
        msz = self._config.micro_batch_size
        shuffled = list(readings)
        random.Random(self._config.shuffle_seed).shuffle(shuffled)
        padded: list[RawCavityReading] = []
        for idx, item in enumerate(readings):
            padded.append(item)
            if idx % 2 == 0:
                padded.append(RawCavityReading("HP-DUMMY", "SPACER", 90000 + idx, item.event_ts_ms, 1950.0, 30.0, 2.0, 45.0, 5.0, True))
        padded.append(RawCavityReading("HP-01", "CAV-A", 99999, cutoff_ts_ms, float("nan"), 35.0, 2.0, 50.0, 4.5, False))

        modes = {
            "single": self._run_chunked_mode("single", [[r] for r in readings], cutoff_ts_ms),
            "micro": self._run_chunked_mode("micro", [readings[i : i + msz] for i in range(0, len(readings), msz)], cutoff_ts_ms),
            "full": self._run_chunked_mode("full", [readings], cutoff_ts_ms),
            "shuffled": self._run_chunked_mode("shuffled", [shuffled], cutoff_ts_ms),
            "sharded": self._run_sharded_mode(readings, cutoff_ts_ms),
            "padded": self._run_chunked_mode("padded", [padded], cutoff_ts_ms),
        }
        base = modes["full"]
        mismatched, max_w, max_p = [], 0, 0
        for name, snap in sorted(modes.items()):
            max_p = max(max_p, abs(snap.porosity_sum_fp - base.porosity_sum_fp))
            max_w = max(max_w, max(abs(a - b) for a, b in zip(snap.stepped_weights_fp, base.stepped_weights_fp)))
            if (snap.accepted_count, snap.porosity_sum_fp, snap.summary_digest, snap.staged_grad_sum_fp, snap.stepped_weights_fp, snap.cavity_weights, snap.drift_score) != (
                base.accepted_count, base.porosity_sum_fp, base.summary_digest, base.staged_grad_sum_fp, base.stepped_weights_fp, base.cavity_weights, base.drift_score
            ):
                mismatched.append(name)
        return ParityAuditReport(len(mismatched) == 0, "full", max_w, max_p, tuple(mismatched), modes)

    def _check_rollback_fencing(self, batch_a: Sequence[CleanCavityReading], batch_b: Sequence[CleanCavityReading]) -> FaultCheckResult:
        wal = HotPressWalStore()
        try:
            norm, red, grad, gate = PorosityCenterNormService(), BorideShardSumService(), DensifyGradSchedService(), MicrocrackGateService()
            snap_fn = lambda: {"norm": norm.export_state_dict(), "shard": red.export_state_dict(), "grad": grad.export_state_dict(), "gate": gate.export_state_dict()}
            wal.ensure_genesis_epoch(snap_fn())
            n1, s1 = norm.absorb_readings(batch_a, 1), red.absorb_readings(batch_a, 1)
            grad.stage_micro_batch(n1.vectors, 0)
            grad.step_epoch(1)
            gate.evaluate_batch(s1, n1, 0, next_epoch_id=1, advance_version=1)
            wal.commit_batch_epoch("rb-b1", "d1", len(batch_a), s1.summary_digest, {}, snap_fn())
            ep1_weights = grad.weights_fp

            n2, s2 = norm.absorb_readings(batch_b, 2), red.absorb_readings(batch_b, 2)
            grad.stage_micro_batch(n2.vectors, 1)
            grad.step_epoch(2)
            gate.evaluate_batch(s2, n2, 1, next_epoch_id=2, advance_version=2)
            wal.commit_batch_epoch("rb-b2", "d2", len(batch_b), s2.summary_digest, {}, snap_fn())
            grad.stage_micro_batch(n2.vectors[:2], 2)

            rb = wal.rollback_to_epoch(1, reason="fault_replay")
            norm.restore_state_dict(rb.checkpoint.state["norm"])
            red.restore_state_dict(rb.checkpoint.state["shard"])
            grad.restore_state_dict(rb.checkpoint.state["grad"])
            gate.restore_state_dict(rb.checkpoint.state["gate"], fenced_version=rb.restored_version)
            fenced = False
            try:
                gate.evaluate_batch(s1, n1, request_version=2)
            except VersionFenceError:
                fenced = True
            ok = grad.weights_fp == ep1_weights and grad.staged_count == 0 and red.accumulator.count == len(batch_a) and fenced
            return FaultCheckResult("cross_module_rollback_fencing", ok, f"staged_purged={grad.staged_count == 0}, version_fenced={fenced}")
        finally:
            wal.close()

    def run_fault_replay(self) -> FaultReplayReport:
        readings = generate_synthetic_readings(16, seed=self._config.shuffle_seed)
        cutoff_ts = readings[-1].event_ts_ms
        intake = DiePressIntakeService()
        clean_base = intake.ingest_batch(readings, cutoff_ts_ms=cutoff_ts).accepted
        parity = self.verify_six_modes(readings, cutoff_ts_ms=cutoff_ts)

        shifted_raw = [
            RawCavityReading(r.press_unit, r.die_cavity, r.reading_seq, r.event_ts_ms, r.die_temp_c + self._config.shift_offset_c, r.uniaxial_load_mpa, r.vacuum_pa, r.soak_min, r.apparent_porosity_pct, False)
            for r in readings
        ]
        out_a = PorosityCenterNormService().absorb_readings(clean_base)
        out_b = PorosityCenterNormService().absorb_readings(intake.ingest_batch(shifted_raw, cutoff_ts).accepted)
        max_z_diff = max(abs(va.z_features[0] - vb.z_features[0]) for va, vb in zip(out_a.vectors, out_b.vectors))

        future = RawCavityReading("HP-01", "CAV-A", 5555, cutoff_ts + 5000, 2010.0, 38.0, 2.5, 70.0, 3.1)
        causal_res = intake.ingest_batch(list(readings) + [future], cutoff_ts_ms=cutoff_ts)
        extreme_w = compute_cavity_weights({"CAV-A": 1200.0, "CAV-B": 1198.5, "CAV-C": -1200.0})
        w_sum = math.fsum(extreme_w.values())

        batch_a, batch_b = clean_base[:8], clean_base[8:]
        sum_a = BorideShardSumService().absorb_readings(batch_a)
        red_rev = BorideShardSumService()
        red_rev.absorb_readings(batch_a)
        red_rev.absorb_readings(batch_b)
        _, sum_rev = red_rev.apply_retraction(batch_b)

        checks = (
            FaultCheckResult("six_mode_parity", parity.all_equal, f"mismatched={list(parity.mismatched_modes)}, max_p_diff={parity.max_porosity_diff_fp}"),
            FaultCheckResult("large_offset_shift_invariance", max_z_diff < 1e-12, f"max_z_diff={max_z_diff:.3e}"),
            FaultCheckResult("causal_cutoff_guard", causal_res.future_blocked_count == 1 and len(causal_res.accepted) == len(readings), f"future_blocked={causal_res.future_blocked_count}"),
            FaultCheckResult("extreme_cavity_weights_stability", all(math.isfinite(v) for v in extreme_w.values()) and abs(w_sum - 1.0) < 1e-9, f"weight_sum={w_sum:.12f}"),
            FaultCheckResult("late_retraction_exact_inverse", sum_a.porosity_sum_fp == sum_rev.porosity_sum_fp and sum_a.summary_digest == sum_rev.summary_digest, f"digest_match={sum_a.summary_digest == sum_rev.summary_digest}"),
            self._check_rollback_fencing(batch_a, batch_b),
        )
        return FaultReplayReport(all(c.passed for c in checks), checks)

    def run_benchmark(self, items: int = 400, batches: int = 10) -> BenchmarkReport:
        if items < 1 or batches < 1:
            raise ValueError("items and batches must be >= 1")
        readings = generate_synthetic_readings(items, seed=self._config.shuffle_seed)
        cutoff_ts = readings[-1].event_ts_ms
        chunk_sz = max(1, math.ceil(items / batches))
        chunks = [readings[i : i + chunk_sz] for i in range(0, items, chunk_sz)]
        intake, norm, reducer = DiePressIntakeService(), PorosityCenterNormService(), BorideShardSumService()
        grad, gate = DensifyGradSchedService(), MicrocrackGateService()
        latencies_ms: list[float] = []
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        else:
            tracemalloc.reset_peak()
        start_total = time.perf_counter()
        try:
            for idx, chunk in enumerate(chunks):
                t0 = time.perf_counter()
                res = intake.ingest_batch(chunk, cutoff_ts_ms=cutoff_ts)
                n_out = norm.absorb_readings(res.accepted, next_epoch_id=idx + 1)
                s_out = reducer.absorb_readings(res.accepted, next_epoch_id=idx + 1)
                grad.stage_micro_batch(n_out.vectors, batch_epoch=idx)
                grad.step_epoch(next_epoch_id=idx + 1)
                gate.evaluate_batch(s_out, n_out, request_version=idx, next_epoch_id=idx + 1, advance_version=idx + 1)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            total_sec = max(time.perf_counter() - start_total, 1e-9)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            if not was_tracing:
                tracemalloc.stop()
        latencies_ms.sort()
        p50 = latencies_ms[len(latencies_ms) // 2]
        p95 = latencies_ms[min(len(latencies_ms) - 1, int(math.ceil(0.95 * len(latencies_ms))) - 1)]
        return BenchmarkReport(items, len(chunks), total_sec, items / total_sec, p50, p95, peak_bytes / 1024.0)
