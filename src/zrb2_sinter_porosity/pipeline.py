"""End-to-end orchestration for ZrB2 hot-press porosity aggregation and rollback fencing."""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from zrb2_sinter_porosity.boride_shard_sum import BorideShardSumService, ShardSumConfig
from zrb2_sinter_porosity.densify_grad_sched import DensifyGradSchedService, GradSchedConfig
from zrb2_sinter_porosity.die_press_intake import (
    CleanCavityReading,
    DiePressIntakeService,
    IntakeConfig,
    RawCavityReading,
)
from zrb2_sinter_porosity.hotpress_wal_store import (
    BatchKeyConflictError,
    HotPressWalStore,
    WalStoreConfig,
)
from zrb2_sinter_porosity.microcrack_gate import MicrocrackGateConfig, MicrocrackGateService
from zrb2_sinter_porosity.porosity_center_norm import NormConfig, PorosityCenterNormService
from zrb2_sinter_porosity.resume_reconcile import (
    ReconcileEngine,
    ResourceBudget,
    ResumeConfig,
)
from zrb2_sinter_porosity.sinter_parity_audit import (
    SinterParityAuditService,
    generate_synthetic_readings,
)


def load_default_config(config_path: Path | None = None) -> dict[str, Any]:
    path = config_path or (Path(__file__).resolve().parents[2] / "config" / "defaults.json")
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


class SinterPorosityPipeline:
    """Coordinates intake, scaling, fixed-point reduction, gradients, gating, and WAL store."""

    def __init__(self, db_path: str = ":memory:", config: dict[str, Any] | None = None) -> None:
        cfg = config if config is not None else load_default_config()
        self._lock = threading.RLock()
        self._config = cfg
        self._intake = DiePressIntakeService(IntakeConfig(**cfg.get("intake", {})))
        self._norm = PorosityCenterNormService(NormConfig(**cfg.get("normalization", {})))
        self._reducer = BorideShardSumService(
            ShardSumConfig(scale_digits=int(cfg.get("reduction", {}).get("fixed_scale_digits", 10)))
        )
        self._grad = DensifyGradSchedService(GradSchedConfig(**cfg.get("gradient", {})))
        # Regime-isolated regression heads; the global head above stays the
        # backward-compatible whole-furnace estimator.
        self._regime_grads: dict[str, DensifyGradSchedService] = {}
        self._gate = MicrocrackGateService(MicrocrackGateConfig(**cfg.get("microcrack_gate", {})))
        self._wal = HotPressWalStore(
            WalStoreConfig(db_path=db_path, busy_timeout_ms=int(cfg.get("storage", {}).get("busy_timeout_ms", 5000)))
        )
        self._audit = SinterParityAuditService()
        resume_cfg = cfg.get("resume_reconcile", {})
        self._resume_config = ResumeConfig(
            merge_mean_porosity_tol_pct=float(resume_cfg.get("merge_mean_porosity_tol_pct", 0.5)),
            resource_safety_factor=float(resume_cfg.get("resource_safety_factor", 1.0)),
            weight_parity_tol_fp=int(resume_cfg.get("weight_parity_tol_fp", 0)),
            porosity_parity_tol_fp=int(resume_cfg.get("porosity_parity_tol_fp", 0)),
        )
        self._wal.ensure_genesis_epoch(self._capture_state())
        snap = self._wal.snapshot()
        if snap.active_checkpoint is not None:
            self._restore_state(snap.active_checkpoint.state, fenced_version=snap.active_version)

    def close(self) -> None:
        with self._lock:
            self._wal.close()

    def _capture_state(self) -> dict[str, Any]:
        return {
            "norm": self._norm.export_state_dict(),
            "shard": self._reducer.export_state_dict(),
            "grad": self._grad.export_state_dict(),
            "regime_grads": {r: g.export_state_dict() for r, g in sorted(self._regime_grads.items())},
            "gate": self._gate.export_state_dict(),
        }

    def _restore_state(self, state: dict[str, Any], fenced_version: int | None = None) -> None:
        self._norm.restore_state_dict(state["norm"])
        self._reducer.restore_state_dict(state["shard"])
        self._grad.restore_state_dict(state["grad"])
        self._regime_grads = {}
        for regime, grad_state in sorted((state.get("regime_grads") or {}).items()):
            head = DensifyGradSchedService(GradSchedConfig(**self._config.get("gradient", {})))
            head.restore_state_dict(grad_state)
            self._regime_grads[str(regime)] = head
        self._gate.restore_state_dict(state["gate"], fenced_version=fenced_version)

    @staticmethod
    def _batch_payload_digest(readings: Sequence[RawCavityReading], cutoff_ts_ms: int) -> str:
        rows = [
            [
                r.press_unit, r.die_cavity, r.reading_seq, r.event_ts_ms,
                str(r.die_temp_c), str(r.uniaxial_load_mpa), str(r.vacuum_pa),
                str(r.soak_min), str(r.apparent_porosity_pct), r.is_dummy_die,
                r.process_mode,
            ]
            for r in readings
        ]
        encoded = json.dumps({"cutoff_ts_ms": cutoff_ts_ms, "readings": rows}, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def submit_batch(
        self,
        batch_key: str,
        readings: Sequence[RawCavityReading | dict[str, Any]],
        cutoff_ts_ms: int,
        expected_generation: int | None = None,
        commit_step: bool = True,
        batch_seq: int | None = None,
    ) -> dict[str, Any]:
        if not batch_key.strip():
            raise ValueError("batch_key must be non-empty")
        with self._lock:
            coerced = self._intake.coerce_readings(readings)
            payload_digest = self._batch_payload_digest(coerced, cutoff_ts_ms)

            # Replays against either ledger table must stay idempotent/conflict-aware.
            existing = self._wal.lookup_batch_commit(batch_key)
            if existing is not None:
                if existing.payload_digest != payload_digest:
                    raise BatchKeyConflictError(f"batch_key '{batch_key}' already exists with conflicting payload")
                return {
                    "status": "IDEMPOTENT_REPLAY", "batch_key": batch_key,
                    "epoch_id": existing.epoch_id, "version": existing.version,
                    "generation": existing.generation, "record_count": existing.record_count,
                    "sum_digest": existing.sum_digest,
                }
            empty_existing = self._wal.lookup_empty_batch(batch_key)
            if empty_existing is not None:
                if empty_existing["payload_digest"] != payload_digest:
                    raise BatchKeyConflictError(f"batch_key '{batch_key}' journaled empty with conflicting payload")
                snap = self._wal.snapshot()
                return {
                    "status": "IDEMPOTENT_EMPTY_REPLAY", "batch_key": batch_key,
                    "epoch_id": snap.active_epoch_id,
                    "version": snap.active_version,
                    "generation": snap.generation,
                    "record_count": 0, "accepted_count": 0,
                    "empty_batch": True,
                }

            backup, snap_before = self._capture_state(), self._wal.snapshot()
            try:
                intake_res = self._intake.ingest_batch(coerced, cutoff_ts_ms=cutoff_ts_ms)

                # Empty (dummy-only / fully rejected) batches never advance the
                # official epoch, version, or generation; they are journaled apart.
                if not intake_res.accepted:
                    reason = "all_dummy_masked" if intake_res.dummy_masked_count and not intake_res.rejected else "all_readings_rejected"
                    journal = self._wal.journal_empty_batch(
                        batch_key, payload_digest, raw_count=len(coerced),
                        dummy_masked_count=intake_res.dummy_masked_count,
                        future_blocked_count=intake_res.future_blocked_count,
                        rejected_count=len(intake_res.rejected), reason=reason,
                    )
                    return {
                        "status": journal["status"], "batch_key": batch_key,
                        "epoch_id": journal["active_epoch_id"],
                        "version": journal["active_version"],
                        "generation": journal["generation"],
                        "accepted_count": 0, "rejected_count": len(intake_res.rejected),
                        "dummy_masked_count": intake_res.dummy_masked_count,
                        "future_blocked_count": intake_res.future_blocked_count,
                        "record_count": 0, "empty_batch": True,
                        "porosity_sum_fp": self._reducer.accumulator.porosity_sum_fp,
                        "sum_digest": self._reducer.summarize(self._reducer.accumulator).summary_digest,
                    }

                next_ep, next_ver = snap_before.active_epoch_id + 1, snap_before.active_version + 1
                norm_out = self._norm.absorb_readings(intake_res.accepted, next_epoch_id=next_ep)
                shard_sum = self._reducer.absorb_readings(intake_res.accepted, next_epoch_id=next_ep)
                self._grad.stage_micro_batch(norm_out.vectors, batch_epoch=self._grad.epoch_id)
                step_rcpt = self._grad.step_epoch(next_epoch_id=next_ep) if commit_step else None

                # Regime-isolated heads: each head only sees its own readings.
                regime_vectors: dict[str, list] = {}
                ordered_accepted = sorted(intake_res.accepted, key=lambda r: r.canonical_key)
                for vec, rec in zip(norm_out.vectors, ordered_accepted):
                    regime_vectors.setdefault(rec.process_mode, []).append(vec)
                touched_regimes = set(regime_vectors)
                for regime in set(self._regime_grads) | touched_regimes:
                    head = self._regime_grads.get(regime)
                    if head is None:
                        head = DensifyGradSchedService(GradSchedConfig(**self._config.get("gradient", {})))
                        self._regime_grads[regime] = head
                    if regime in regime_vectors:
                        head.stage_micro_batch(regime_vectors[regime], batch_epoch=head.epoch_id)
                    if commit_step:
                        head.step_epoch(next_epoch_id=next_ep)

                drift = self._gate.evaluate_batch(
                    shard_sum, norm_out, self._gate.active_version, next_epoch_id=next_ep, advance_version=next_ver
                )
                canonical_seq = batch_seq if batch_seq is not None else self._wal.max_batch_seq() + 1
                payload_rec = {
                    "cutoff_ts_ms": cutoff_ts_ms,
                    "batch_seq": canonical_seq,
                    "process_modes": sorted(touched_regimes),
                    "accepted": [r.to_dict() for r in intake_res.accepted],
                }
                receipt = self._wal.commit_batch_epoch(
                    batch_key, payload_digest, len(intake_res.accepted), shard_sum.summary_digest,
                    payload_rec, self._capture_state(), expected_generation=expected_generation,
                    batch_seq=canonical_seq,
                )
                return {
                    "status": receipt.status, "batch_key": receipt.batch_key,
                    "epoch_id": receipt.epoch_id, "version": receipt.version, "generation": receipt.generation,
                    "batch_seq": canonical_seq,
                    "accepted_count": len(intake_res.accepted), "rejected_count": len(intake_res.rejected),
                    "dummy_masked_count": intake_res.dummy_masked_count,
                    "future_blocked_count": intake_res.future_blocked_count,
                    "porosity_sum_fp": shard_sum.porosity_sum_fp,
                    "mean_porosity_pct": round(shard_sum.mean_porosity_pct, 6),
                    "sum_digest": shard_sum.summary_digest,
                    "weights": list(step_rcpt.weights if step_rcpt else self._grad.weights),
                    "regime_weights": {r: list(g.weights) for r, g in sorted(self._regime_grads.items())},
                    "drift_status": drift.status.value, "drift_score": drift.drift_score,
                    "quarantined_cavities": list(drift.quarantined_cavities),
                }
            except Exception:
                self._restore_state(backup, fenced_version=snap_before.active_version)
                raise

    def retract_batch(
        self,
        batch_key: str,
        reading_keys: Sequence[str] | None = None,
        reason: str = "late_qc_retraction",
        expected_generation: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            stored = self._wal.fetch_batch_payload(batch_key)
            if stored is None:
                raise KeyError(f"unknown batch_key '{batch_key}'")
            rows = [CleanCavityReading.from_dict(item) for item in stored["payload"].get("accepted", [])]
            target_keys = set(reading_keys) if reading_keys is not None else {r.key_str for r in rows}
            to_revoke = [r for r in rows if r.key_str in target_keys and r.key_str in self._reducer.accumulator.active_keys]
            if not to_revoke:
                snap = self._wal.snapshot()
                return {"status": "IDEMPOTENT_REVOCATION", "batch_key": batch_key, "epoch_id": snap.active_epoch_id, "generation": snap.generation, "retracted_count": 0}
            backup, snap_before = self._capture_state(), self._wal.snapshot()
            try:
                self._norm.retract_readings(to_revoke)
                delta, updated = self._reducer.apply_retraction(to_revoke)
                rcpt = self._wal.record_revocation(
                    batch_key, [r.key_str for r in to_revoke], reason,
                    delta.to_dict(), self._capture_state(), expected_generation=expected_generation,
                )
                return {
                    "status": rcpt.status, "batch_key": rcpt.batch_key, "epoch_id": rcpt.epoch_id,
                    "generation": rcpt.generation, "retracted_count": delta.retracted_count,
                    "porosity_sum_fp": updated.porosity_sum_fp, "sum_digest": updated.summary_digest,
                }
            except Exception:
                self._restore_state(backup, fenced_version=snap_before.active_version)
                raise

    def rollback_version(
        self, target_epoch_id: int, reason: str = "operator_rollback", expected_generation: int | None = None
    ) -> dict[str, Any]:
        with self._lock:
            rcpt = self._wal.rollback_to_epoch(target_epoch_id, reason=reason, expected_generation=expected_generation)
            self._restore_state(rcpt.checkpoint.state, fenced_version=rcpt.restored_version)
            summary = self._reducer.summarize(self._reducer.accumulator)
            return {
                "status": "ROLLED_BACK", "target_epoch_id": rcpt.target_epoch_id,
                "restored_version": rcpt.restored_version, "generation": rcpt.generation,
                "rolled_back_epochs": list(rcpt.rolled_back_epochs),
                "rolled_back_batches": list(rcpt.rolled_back_batches),
                "staged_gradients_purged": self._grad.staged_count == 0,
                "porosity_sum_fp": summary.porosity_sum_fp, "sum_digest": summary.summary_digest,
                "weights": list(self._grad.weights),
            }

    def get_ledger_state(self) -> dict[str, Any]:
        with self._lock:
            snap = self._wal.snapshot()
            summary = self._reducer.summarize(self._reducer.accumulator)
            means, stds, zero_var = self._norm.current_moments()
            gate_snap = self._gate.export_snapshot()
            return {
                "active_epoch_id": snap.active_epoch_id, "active_version": snap.active_version,
                "generation": snap.generation, "committed_batch_count": snap.committed_batch_count,
                "revoked_die_count": snap.revoked_die_count, "empty_batch_count": snap.empty_batch_count,
                "journal_mode": snap.journal_mode,
                "active_record_count": summary.count, "porosity_sum_fp": summary.porosity_sum_fp,
                "mean_porosity_pct": round(summary.mean_porosity_pct, 6), "sum_digest": summary.summary_digest,
                "feature_means": means, "feature_stds": stds, "zero_variance_features": list(zero_var),
                "weights": list(self._grad.weights), "staged_grad_count": self._grad.staged_count,
                "regime_weights": {r: list(g.weights) for r, g in sorted(self._regime_grads.items())},
                "regime_weights_fp": {r: list(g.weights_fp) for r, g in sorted(self._regime_grads.items())},
                "drift_status": gate_snap.last_status.value, "quarantined_cavities": list(gate_snap.quarantined_cavities),
            }

    def calibrate_resource_budget(self, reference_items: int = 1000, batches: int = 10) -> dict[str, Any]:
        """Measures the current-network production-shaped run to set the hard ceiling."""
        report = self._audit.run_benchmark(items=reference_items, batches=batches)
        budget = ResourceBudget.from_benchmark(report, safety_factor=self._resume_config.resource_safety_factor)
        return {"benchmark": report.to_dict(), "budget": budget.to_dict()}

    def resume_reconcile(
        self,
        new_batches: Sequence[dict[str, Any]] | None = None,
        resource_budget: ResourceBudget | None = None,
        reject_on_budget_breach: bool = False,
    ) -> dict[str, Any]:
        """Reconnects an interrupted run to collected batches and re-books canonical truth.

        Already-committed batches are pulled from the WAL; any supplied new batches are
        validated/idempotency-checked first. Everything is then replayed in canonical
        ``batch_seq`` order so out-of-order arrivals book the same porosity totals and
        weights as an uninterrupted whole-furnace run. Empty batches stay in their own
        journal and never create an epoch.
        """
        with self._lock:
            # 1. Ingest any new batches through the normal guarded path so validation,
            #    idempotency, conflict detection, and empty-batch journaling all apply.
            new_batches = list(new_batches or [])
            for item in new_batches:
                self.submit_batch(
                    batch_key=str(item["batch_key"]),
                    readings=item["readings"],
                    cutoff_ts_ms=int(item["cutoff_ts_ms"]),
                    batch_seq=int(item["batch_seq"]) if item.get("batch_seq") is not None else None,
                    expected_generation=int(item["expected_generation"])
                    if item.get("expected_generation") is not None else None,
                )

            # 2. Assemble the canonical batch list from durable storage.
            canonical = self._wal.list_canonical_batches()
            if not canonical:
                return {"status": "NOTHING_TO_RECONCILE", "canonical_batch_count": 0}

            gate_snap = self._gate.export_snapshot()
            budget = resource_budget or ResourceBudget(
                reference_items=1000, max_seconds=float("inf"), peak_memory_kib=float("inf"),
                safety_factor=self._resume_config.resource_safety_factor,
            )
            engine = ReconcileEngine(config=self._resume_config, budget=budget)
            receipt, canonical_state = engine.reconcile(
                canonical,
                quarantined=set(gate_snap.quarantined_cavities),
                drift_halt=gate_snap.last_status.value == "HALT",
            )
            receipt_dict = receipt.to_dict()
            receipt_dict["empty_batch_count"] = self._wal.empty_batch_count()

            if reject_on_budget_breach and receipt.budget_status == "BUDGET_EXCEEDED":
                receipt_dict["status"] = "REJECTED_BUDGET_BREACH"
                return receipt_dict

            # 3. Verify the canonical replay is consistent with the fixed-point totals
            #    already booked for the overlapping (previously committed) batches.
            live_summary = self._reducer.summarize(self._reducer.accumulator)
            if live_summary.porosity_sum_fp != receipt.canonical_snapshot.porosity_sum_fp:
                receipt_dict["overlap_parity"] = {
                    "match": False,
                    "booked_sum_fp": live_summary.porosity_sum_fp,
                    "canonical_sum_fp": receipt.canonical_snapshot.porosity_sum_fp,
                }
            else:
                receipt_dict["overlap_parity"] = {"match": True}

            # 4. Atomically rebuild the epoch chain in canonical order so out-of-order
            #    arrivals end up with the same epochs as an uninterrupted furnace run,
            #    then point the live modules at the final replay snapshot.
            self._rebook_canonical_epochs(canonical)
            self._restore_state(
                {
                    "norm": canonical_state["norm_state"],
                    "shard": canonical_state["shard_state"],
                    "grad": canonical_state["global_grad_state"],
                    "regime_grads": canonical_state["regime_grad_states"],
                    "gate": canonical_state["gate_state"],
                },
                fenced_version=self._wal.snapshot().active_version,
            )
            receipt_dict["status"] = receipt.status
            receipt_dict["ledger"] = self.get_ledger_state()
            return receipt_dict

    def _rebook_canonical_epochs(self, canonical: Sequence[dict[str, Any]]) -> None:
        """Rebuilds durable epochs/checkpoints from a canonical whole-furnace replay."""
        from zrb2_sinter_porosity.resume_reconcile.replay import ReplayRunner

        runner = ReplayRunner()
        ordered_entries: list[dict[str, Any]] = []
        for idx, entry in enumerate(sorted(canonical, key=lambda b: (b["batch_seq"], b["batch_key"])), start=1):
            readings = [CleanCavityReading.from_dict(row) for row in entry["payload_record"]["accepted"]]
            runner.apply_batch(readings, epoch_id=idx)
            summary = runner.reducer.summarize(runner.reducer.accumulator)
            ordered_entries.append(
                {
                    "batch_key": entry["batch_key"],
                    "batch_seq": entry["batch_seq"],
                    "payload_digest": entry["payload_digest"],
                    "record_count": entry["record_count"],
                    "sum_digest": summary.summary_digest,
                    "payload_record": entry["payload_record"],
                    "epoch_state": {
                        "norm": runner.norm.export_state_dict(),
                        "shard": runner.reducer.export_state_dict(),
                        "grad": runner.global_grad.export_state_dict(),
                        "regime_grads": {
                            r: g.export_state_dict() for r, g in sorted(runner.regime_grads.items())
                        },
                        "gate": runner.gate.export_state_dict(),
                    },
                }
            )
        self._wal.rebuild_canonical_epochs(ordered_entries)

    def run_parity_audit(
        self, readings: Sequence[RawCavityReading | dict[str, Any]] | None = None, cutoff_ts_ms: int | None = None
    ) -> dict[str, Any]:
        raw_list = generate_synthetic_readings(12) if readings is None else self._intake.coerce_readings(readings)
        eff_cutoff = cutoff_ts_ms if cutoff_ts_ms is not None else (max((r.event_ts_ms for r in raw_list), default=0) + 1000)
        return self._audit.verify_six_modes(raw_list, cutoff_ts_ms=eff_cutoff).to_dict()
