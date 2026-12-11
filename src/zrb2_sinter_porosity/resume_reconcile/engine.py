"""Resume reconciliation engine orchestrating replay, planning, parity, and booking."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from zrb2_sinter_porosity.boride_shard_sum.service import BorideShardSumService
from zrb2_sinter_porosity.die_press_intake import CleanCavityReading
from zrb2_sinter_porosity.resume_reconcile.budget_guard import ResourceBudgetGuard
from zrb2_sinter_porosity.resume_reconcile.contracts import (
    FAST_PATH_FALLBACK_CANONICAL,
    FAST_PATH_PARITY_OK,
    BatchRegimeProfile,
    FastPathResult,
    ReconcileReceipt,
    ResourceBudget,
    ResumeConfig,
)
from zrb2_sinter_porosity.resume_reconcile.planner import MergePlanner
from zrb2_sinter_porosity.resume_reconcile.replay import run_canonical_replay, run_fast_path


def _batch_regime_profiles(
    batch_key: str,
    batch_seq: int,
    readings: Sequence[CleanCavityReading],
    quarantined: set[str],
    drift_halt: bool,
) -> list[BatchRegimeProfile]:
    """Splits a batch into one profile per sintering regime.

    A raw batch can mix standard cavities with legacy high-vacuum molds. Keeping the
    regimes as separate planning rows guarantees the merge planner never lets two
    regimes share a densification step across a group boundary.
    """
    by_regime: dict[str, list[CleanCavityReading]] = {}
    for rec in readings:
        by_regime.setdefault(rec.process_mode, []).append(rec)

    profiles: list[BatchRegimeProfile] = []
    reducer = BorideShardSumService()
    for regime in sorted(by_regime):
        rows = by_regime[regime]
        acc = reducer.reduce_readings(rows)
        mean_p = reducer.summarize(acc).mean_porosity_pct
        has_quarantine = any(r.die_cavity in quarantined for r in rows)
        profiles.append(
            BatchRegimeProfile(
                batch_key=batch_key,
                batch_seq=batch_seq,
                regime=regime,
                record_count=len(rows),
                mean_porosity_pct=round(mean_p, 9),
                has_quarantine_signal=has_quarantine,
                drift_halt=drift_halt,
            )
        )
    return profiles


class ReconcileEngine:
    """Runs the whole-furnace resume reconciliation and emits a fully explained receipt."""

    def __init__(
        self,
        config: ResumeConfig | None = None,
        budget: ResourceBudget | None = None,
        projection_fn=None,
        guard: ResourceBudgetGuard | None = None,
    ) -> None:
        self._config = config or ResumeConfig()
        self._budget = budget or ResourceBudget(
            reference_items=1000, max_seconds=float("inf"), peak_memory_kib=float("inf")
        )
        self._projection_fn = projection_fn or (lambda records, units: (0.0, 0.0))
        self._guard = guard or ResourceBudgetGuard(self._budget)

    def reconcile(
        self,
        canonical_batches: Sequence[dict[str, Any]],
        quarantined: set[str] | None = None,
        drift_halt: bool = False,
    ) -> tuple[ReconcileReceipt, dict[str, Any]]:
        """Returns (receipt, canonical_snapshot_dict) without touching any ledger."""
        quarantined = set(quarantined or set())
        ordered = sorted(canonical_batches, key=lambda b: (b["batch_seq"], b["batch_key"]))

        batches_by_key: dict[str, list[CleanCavityReading]] = {}
        slices_by_pair: dict[tuple[str, str], list[CleanCavityReading]] = {}
        profiles: list[BatchRegimeProfile] = []
        total_records = 0
        for entry in ordered:
            readings = [CleanCavityReading.from_dict(row) for row in entry["payload_record"]["accepted"]]
            batches_by_key[entry["batch_key"]] = readings
            total_records += len(readings)
            entry_profiles = _batch_regime_profiles(
                entry["batch_key"], entry["batch_seq"], readings, quarantined, drift_halt
            )
            profiles.extend(entry_profiles)
            for profile in entry_profiles:
                slices_by_pair[(entry["batch_key"], profile.regime)] = [
                    r for r in readings if r.process_mode == profile.regime
                ]

        planner = MergePlanner(self._config, self._budget, self._projection_fn)
        plan = planner.plan(profiles)

        ordered_pairs = [
            (entry["batch_key"], batches_by_key[entry["batch_key"]], entry["batch_seq"])
            for entry in ordered
        ]

        with self._guard.measure() as record:
            canonical_runner, canonical_snap = run_canonical_replay(ordered_pairs)
            fast_units = [u.to_dict() for u in plan.units]
            _fast_runner, fast_snap = run_fast_path(fast_units, slices_by_pair)

            porosity_diff = abs(fast_snap.porosity_sum_fp - canonical_snap.porosity_sum_fp)
            digest_match = fast_snap.summary_digest == canonical_snap.summary_digest
            weight_diffs = [
                abs(a - b)
                for a, b in zip(fast_snap.global_weights_fp, canonical_snap.global_weights_fp)
            ]
            max_weight_diff = max(weight_diffs, default=0)
            parity_ok = (
                porosity_diff <= self._config.porosity_parity_tol_fp
                and max_weight_diff <= self._config.weight_parity_tol_fp
                and digest_match
            )
            if parity_ok:
                fast_path = FastPathResult(
                    strategy="MERGE_SPLIT_FAST_PATH",
                    parity_ok=True,
                    porosity_diff_fp=porosity_diff,
                    max_weight_diff_fp=max_weight_diff,
                    digest_match=True,
                    detail=(
                        f"fast path matched canonical replay within tolerances "
                        f"(porosity_diff_fp={porosity_diff}, max_weight_diff_fp={max_weight_diff})"
                    ),
                )
                fast_status = FAST_PATH_PARITY_OK
            else:
                fast_path = FastPathResult(
                    strategy="CANONICAL_REPLAY_ONLY",
                    parity_ok=False,
                    porosity_diff_fp=porosity_diff,
                    max_weight_diff_fp=max_weight_diff,
                    digest_match=digest_match,
                    detail=(
                        "fast path diverged from canonical replay; booked values come from "
                        f"canonical replay (porosity_diff_fp={porosity_diff}, "
                        f"max_weight_diff_fp={max_weight_diff}, digest_match={digest_match})"
                    ),
                )
                fast_status = FAST_PATH_FALLBACK_CANONICAL

        # A run that breaches the production ceiling is reported explicitly via
        # budget_status/budget_detail rather than silently accepted; the pipeline caller
        # decides whether to reject the booking based on reject_on_budget_breach.
        receipt = ReconcileReceipt(
            status=fast_status,
            canonical_batch_count=len(ordered),
            replayed_record_count=total_records,
            empty_batch_count=0,
            plan=plan,
            canonical_snapshot=canonical_snap,
            fast_path=fast_path,
            measured_seconds=record["seconds"],
            measured_peak_memory_kib=record["peak_memory_kib"],
            budget_status=record["budget_status"],
            budget_detail=record["budget_detail"],
            rebooked_batch_keys=tuple(entry["batch_key"] for entry in ordered),
        )
        return receipt, canonical_snap.to_dict()
