"""Deterministic merge/split planning with explicit, receipt-ready decision bases."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from zrb2_sinter_porosity.resume_reconcile.contracts import (
    MERGE_OK,
    SPLIT_POROSITY_GAP,
    SPLIT_QUARANTINE_OR_HALT,
    SPLIT_REGIME_MISMATCH,
    SPLIT_RESOURCE_BUDGET,
    SPLIT_SINGLE_BATCH,
    BatchRegimeProfile,
    PlannedUnit,
    ReconcilePlan,
    ResourceBudget,
)


class MergePlanner:
    """Decides per contiguous batch group whether merging is safe and worth it.

    Merging saves per-batch optimizer/ledger overhead but changes the learning-rate
    schedule, so it is only allowed when the batches are homogeneous enough that the
    canonical whole-furnace replay remains the booked truth and the fast path stays
    within parity. Any failed guard produces a split with an explicit reason code.
    """

    def __init__(
        self,
        config,
        budget: ResourceBudget,
        projection_fn: Callable[[int, int], tuple[float, float]] | None = None,
    ) -> None:
        self._config = config
        self._budget = budget
        # projection_fn(total_records, unit_count) -> (projected_seconds, projected_kib)
        self._projection_fn = projection_fn or (lambda records, units: (0.0, 0.0))

    def plan(
        self,
        profiles: Sequence[BatchRegimeProfile],
    ) -> ReconcilePlan:
        ordered = sorted(profiles, key=lambda p: (p.batch_seq, p.batch_key))
        total_records = sum(p.record_count for p in ordered)

        units: list[PlannedUnit] = []
        unit_id = 0
        cursor = 0
        while cursor < len(ordered):
            head = ordered[cursor]
            # Grow a maximal contiguous group sharing the head batch's regime.
            end = cursor + 1
            while end < len(ordered) and ordered[end].regime == head.regime:
                end += 1
            group = ordered[cursor:end]

            decision_code, basis = self._evaluate_group(group, total_records)
            if decision_code == MERGE_OK and len(group) > 1:
                unit_id += 1
                units.append(
                    PlannedUnit(
                        unit_id=unit_id,
                        strategy="MERGED",
                        batch_keys=tuple(p.batch_key for p in group),
                        regime=head.regime,
                        decision_code=MERGE_OK,
                        decision_basis=basis,
                        record_count=sum(p.record_count for p in group),
                        batch_regime_pairs=tuple((p.batch_key, p.regime) for p in group),
                    )
                )
            else:
                for profile in group:
                    # A group of one has nothing to merge only when it passed all
                    # guards; a guard rejection keeps its explanatory code.
                    code = SPLIT_SINGLE_BATCH if decision_code == MERGE_OK else decision_code
                    units.append(
                        PlannedUnit(
                            unit_id=unit_id,
                            strategy="SEPARATE",
                            batch_keys=(profile.batch_key,),
                            regime=profile.regime,
                            decision_code=code,
                            decision_basis=self._split_basis(code, profile),
                            record_count=profile.record_count,
                            batch_regime_pairs=((profile.batch_key, profile.regime),),
                        )
                    )
                    unit_id += 1
            cursor = end

        merged_units = sum(1 for u in units if u.strategy == "MERGED")
        projected_seconds, projected_kib = self._projection_fn(total_records, len(units))
        projection = self._budget.headroom_for(projected_seconds, projected_kib)
        return ReconcilePlan(
            units=tuple(units),
            merged_unit_count=merged_units,
            separate_unit_count=len(units) - merged_units,
            budget=self._budget,
            budget_projection=projection,
        )

    def _evaluate_group(
        self,
        group: Sequence[BatchRegimeProfile],
        total_records: int,
    ) -> tuple[str, str]:
        head = group[0]
        regimes = {p.regime for p in group}
        if len(regimes) > 1:
            return SPLIT_REGIME_MISMATCH, (
                f"regimes {sorted(regimes)} share a boundary; legacy high-vacuum tooling "
                "must not share a densification step with standard cavities"
            )
        if any(p.drift_halt or p.has_quarantine_signal for p in group):
            flagged = [p.batch_key for p in group if p.drift_halt or p.has_quarantine_signal]
            return SPLIT_QUARANTINE_OR_HALT, (
                f"quarantine/HALT signal on {flagged}; isolate to avoid propagating drift bias"
            )
        means = [p.mean_porosity_pct for p in group]
        gap = max(means) - min(means) if means else 0.0
        if gap > self._config.merge_mean_porosity_tol_pct:
            return SPLIT_POROSITY_GAP, (
                f"mean porosity gap {gap:.4f}% exceeds merge tolerance "
                f"{self._config.merge_mean_porosity_tol_pct:.4f}%"
            )

        projected_units = 1  # evaluate the cost of running this group as one merged unit
        projected_seconds, projected_kib = self._projection_fn(
            sum(p.record_count for p in group), projected_units
        )
        headroom = self._budget.headroom_for(projected_seconds, projected_kib)
        if not headroom["within_budget"]:
            return SPLIT_RESOURCE_BUDGET, (
                f"merged projection {projected_seconds:.6f}s/{projected_kib:.2f}KiB breaches "
                f"ceiling {self._budget.max_seconds:.6f}s/{self._budget.peak_memory_kib:.2f}KiB"
            )
        return MERGE_OK, (
            f"homogeneous regime={head.regime}, gap={gap:.4f}% within tolerance "
            f"{self._config.merge_mean_porosity_tol_pct:.4f}%, projection within 1000-blank ceiling"
        )

    @staticmethod
    def _split_basis(code: str, profile: BatchRegimeProfile) -> str:
        if code == SPLIT_SINGLE_BATCH:
            return "single-batch group; nothing to merge"
        if code == SPLIT_POROSITY_GAP:
            return f"batch {profile.batch_key} split: porosity homogeneity guard"
        if code == SPLIT_QUARANTINE_OR_HALT:
            return f"batch {profile.batch_key} split: drift/quarantine guard"
        if code == SPLIT_RESOURCE_BUDGET:
            return f"batch {profile.batch_key} split: resource-budget guard"
        if code == SPLIT_REGIME_MISMATCH:
            return f"batch {profile.batch_key} split: regime isolation guard"
        return f"batch {profile.batch_key} split: {code}"
