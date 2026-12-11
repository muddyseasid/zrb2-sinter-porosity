"""Canonical whole-furnace replay and merge/split fast-path execution.

Both the authoritative canonical replay and the merge/split fast path run through
the same deterministic runner so their outputs are directly comparable. The only
difference is the granularity at which optimizer steps are taken (one per canonical
batch versus one per planned merge unit), which is exactly the bias source the
reconciliation cross-check is designed to catch.
"""

from __future__ import annotations

from collections.abc import Sequence

from zrb2_sinter_porosity.boride_shard_sum import BorideShardSumService
from zrb2_sinter_porosity.densify_grad_sched import DensifyGradSchedService
from zrb2_sinter_porosity.die_press_intake import CleanCavityReading
from zrb2_sinter_porosity.microcrack_gate import MicrocrackGateService
from zrb2_sinter_porosity.porosity_center_norm import PorosityCenterNormService
from zrb2_sinter_porosity.resume_reconcile.contracts import CanonicalReplaySnapshot


class ReplayRunner:
    """Holds an isolated, in-memory copy of every stateful sintering module."""

    def __init__(self) -> None:
        self.norm = PorosityCenterNormService()
        self.reducer = BorideShardSumService()
        self.global_grad = DensifyGradSchedService()
        self.gate = MicrocrackGateService()
        # One independent regression head per sintering regime so legacy
        # high-vacuum tooling can never move the standard-cavity weights.
        self.regime_grads: dict[str, DensifyGradSchedService] = {}

    def _regime_grad(self, regime: str) -> DensifyGradSchedService:
        grad = self.regime_grads.get(regime)
        if grad is None:
            grad = DensifyGradSchedService()
            self.regime_grads[regime] = grad
        return grad

    def apply_batch(self, readings: Sequence[CleanCavityReading], epoch_id: int) -> None:
        """Absorbs one ordered batch with one global and one per-regime optimizer step."""
        norm_out = self.norm.absorb_readings(readings, next_epoch_id=epoch_id)
        shard_summary = self.reducer.absorb_readings(readings, next_epoch_id=epoch_id)

        # Global head trains on every accepted reading (backward-compatible weights).
        self.global_grad.stage_micro_batch(norm_out.vectors, batch_epoch=epoch_id - 1)
        self.global_grad.step_epoch(next_epoch_id=epoch_id)

        # Regime heads train only on their own readings; regimes absent this batch
        # still fence their epoch forward so no head lags behind the ledger.
        by_regime: dict[str, list] = {}
        for vec, rec in zip(norm_out.vectors, sorted(readings, key=lambda r: r.canonical_key)):
            by_regime.setdefault(rec.process_mode, []).append((vec, rec.process_mode))
        touched = set(by_regime)
        for regime in set(self.regime_grads) | touched:
            grad = self._regime_grad(regime)
            # A head first seen mid-campaign must catch up its epoch fence before it
            # can stage anything; empty steps advance the fence without moving weights.
            while grad.epoch_id < epoch_id - 1:
                grad.step_epoch(next_epoch_id=grad.epoch_id + 1)
            if regime in by_regime:
                grad.stage_micro_batch([v for v, _ in by_regime[regime]], batch_epoch=epoch_id - 1)
            grad.step_epoch(next_epoch_id=epoch_id)

        self.gate.evaluate_batch(
            shard_summary, norm_out, request_version=epoch_id - 1,
            next_epoch_id=epoch_id, advance_version=epoch_id,
        )

    def snapshot(self) -> CanonicalReplaySnapshot:
        summary = self.reducer.summarize(self.reducer.accumulator)
        gate_snap = self.gate.export_snapshot()
        return CanonicalReplaySnapshot(
            norm_state=self.norm.export_state_dict(),
            shard_state=self.reducer.export_state_dict(),
            gate_state=self.gate.export_state_dict(),
            global_grad_state=self.global_grad.export_state_dict(),
            regime_grad_states={r: g.export_state_dict() for r, g in sorted(self.regime_grads.items())},
            porosity_sum_fp=summary.porosity_sum_fp,
            count=summary.count,
            summary_digest=summary.summary_digest,
            global_weights_fp=tuple(self.global_grad.weights_fp),
            regime_weights_fp={r: tuple(g.weights_fp) for r, g in sorted(self.regime_grads.items())},
            drift_status=gate_snap.last_status.value,
            quarantined_cavities=tuple(sorted(gate_snap.quarantined_cavities)),
        )


def run_canonical_replay(
    ordered_batches: Sequence[tuple],
) -> tuple[ReplayRunner, CanonicalReplaySnapshot]:
    """Replays every batch in canonical order: the whole-furnace source of truth.

    Entries are accepted as ``(batch_key, readings)`` or ``(batch_key, readings,
    batch_seq)``. When a sequence is present it drives ordering, so batches committed
    out of arrival order after an outage still replay in the same order as an
    uninterrupted whole-furnace run.
    """
    enriched = [
        entry if len(entry) == 3 else (entry[0], entry[1], idx)
        for idx, entry in enumerate(ordered_batches, start=1)
    ]
    enriched.sort(key=lambda e: (e[2], e[0]))
    runner = ReplayRunner()
    for idx, (_batch_key, readings, _seq) in enumerate(enriched, start=1):
        runner.apply_batch(readings, epoch_id=idx)
    return runner, runner.snapshot()


def run_fast_path(
    units: Sequence[dict],
    slices_by_pair: dict[tuple[str, str], Sequence[CleanCavityReading]],
) -> tuple[ReplayRunner, CanonicalReplaySnapshot]:
    """Runs the planned merge/split units; each unit is a single optimizer step.

    Readings are addressed by exact ``(batch_key, regime)`` slices, so a mixed-regime
    batch is never double counted and no unit can see another regime's data.
    """
    runner = ReplayRunner()
    epoch_id = 0
    for unit in units:
        merged: list[CleanCavityReading] = []
        for pair in unit.get("batch_regime_pairs") or [(k, unit["regime"]) for k in unit["batch_keys"]]:
            merged.extend(slices_by_pair.get(tuple(pair), ()))
        merged.sort(key=lambda r: r.canonical_key)
        epoch_id += 1
        runner.apply_batch(merged, epoch_id=epoch_id)
    return runner, runner.snapshot()
