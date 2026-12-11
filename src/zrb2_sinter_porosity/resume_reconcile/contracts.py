"""Contracts for post-outage resume reconciliation, merge planning, and resource budgets.

The resume engine restores the whole-furnace sintering account after an interrupted
night-shift run. Its source of truth is a *canonical whole-furnace replay* of every
collected batch in canonical ``batch_seq`` order, which is independent of the arrival
order in which out-of-sequence batches happened to be committed. A merge/split fast
path is planned alongside it and cross-checked against that replay so that merging
work for speed can never bias the booked porosity totals or regression weights.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


# Decision codes returned by the merge planner. Every code is a stable, machine- and
# human-readable statement of *why* the system merged or split a piece of work.
MERGE_OK = "MERGE_OK"
SPLIT_REGIME_MISMATCH = "SPLIT_REGIME_MISMATCH"
SPLIT_SINGLE_BATCH = "SPLIT_SINGLE_BATCH"
SPLIT_QUARANTINE_OR_HALT = "SPLIT_QUARANTINE_OR_HALT"
SPLIT_POROSITY_GAP = "SPLIT_POROSITY_GAP"
SPLIT_RESOURCE_BUDGET = "SPLIT_RESOURCE_BUDGET"

FAST_PATH_PARITY_OK = "FAST_PATH_PARITY_OK"
FAST_PATH_FALLBACK_CANONICAL = "FAST_PATH_FALLBACK_CANONICAL"
BUDGET_WITHIN_LIMIT = "BUDGET_WITHIN_LIMIT"
BUDGET_EXCEEDED = "BUDGET_EXCEEDED"


@dataclass(frozen=True)
class ResumeConfig:
    """Tunables for regime-aware reconciliation and the merge/split decision."""

    merge_mean_porosity_tol_pct: float = 0.5
    resource_safety_factor: float = 1.0
    weight_parity_tol_fp: int = 0
    porosity_parity_tol_fp: int = 0

    def __post_init__(self) -> None:
        if self.merge_mean_porosity_tol_pct < 0.0:
            raise ValueError("merge_mean_porosity_tol_pct must be >= 0.0")
        if self.resource_safety_factor <= 0.0:
            raise ValueError("resource_safety_factor must be > 0.0")
        if self.weight_parity_tol_fp < 0 or self.porosity_parity_tol_fp < 0:
            raise ValueError("parity tolerances must be >= 0")


@dataclass(frozen=True)
class ResourceBudget:
    """Hard ceiling derived from the current-network 1000-blank production benchmark."""

    reference_items: int
    max_seconds: float
    peak_memory_kib: float
    safety_factor: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_benchmark(cls, report: Any, safety_factor: float = 1.0) -> "ResourceBudget":
        return cls(
            reference_items=int(report.items),
            max_seconds=float(report.total_seconds) * safety_factor,
            peak_memory_kib=float(report.peak_memory_kib) * safety_factor,
            safety_factor=float(safety_factor),
        )

    def headroom_for(self, projected_seconds: float, projected_memory_kib: float) -> dict[str, Any]:
        time_ok = projected_seconds <= self.max_seconds
        mem_ok = projected_memory_kib <= self.peak_memory_kib
        return {
            "within_budget": bool(time_ok and mem_ok),
            "time_ok": bool(time_ok),
            "memory_ok": bool(mem_ok),
            "max_seconds": round(self.max_seconds, 6),
            "peak_memory_kib": round(self.peak_memory_kib, 2),
            "projected_seconds": round(projected_seconds, 6),
            "projected_memory_kib": round(projected_memory_kib, 2),
        }


@dataclass(frozen=True)
class BatchRegimeProfile:
    """Lightweight, deterministically derived statistics used by the merge planner."""

    batch_key: str
    batch_seq: int
    regime: str
    record_count: int
    mean_porosity_pct: float
    has_quarantine_signal: bool
    drift_halt: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PlannedUnit:
    """A unit of fast-path work: either a single batch/regime run or a merged run."""

    unit_id: int
    strategy: str  # "MERGED" or "SEPARATE"
    batch_keys: tuple[str, ...]
    regime: str
    decision_code: str
    decision_basis: str
    record_count: int
    # Exact (batch_key, regime) slices this unit consumes; a mixed-regime batch is
    # therefore never double counted across units.
    batch_regime_pairs: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["batch_keys"] = list(self.batch_keys)
        data["batch_regime_pairs"] = [list(pair) for pair in self.batch_regime_pairs]
        return data


@dataclass(frozen=True)
class ReconcilePlan:
    units: tuple[PlannedUnit, ...]
    merged_unit_count: int
    separate_unit_count: int
    budget: ResourceBudget
    budget_projection: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "units": [u.to_dict() for u in self.units],
            "merged_unit_count": self.merged_unit_count,
            "separate_unit_count": self.separate_unit_count,
            "budget": self.budget.to_dict(),
            "budget_projection": self.budget_projection,
        }


@dataclass(frozen=True)
class CanonicalReplaySnapshot:
    """The whole-furnace-truth state produced by ordered canonical replay."""

    norm_state: dict[str, Any]
    shard_state: dict[str, Any]
    gate_state: dict[str, Any]
    global_grad_state: dict[str, Any]
    regime_grad_states: dict[str, dict[str, Any]]
    porosity_sum_fp: int
    count: int
    summary_digest: str
    global_weights_fp: tuple[int, ...]
    regime_weights_fp: dict[str, tuple[int, ...]]
    drift_status: str
    quarantined_cavities: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "norm_state": self.norm_state,
            "shard_state": self.shard_state,
            "gate_state": self.gate_state,
            "global_grad_state": self.global_grad_state,
            "regime_grad_states": self.regime_grad_states,
            "porosity_sum_fp": self.porosity_sum_fp,
            "count": self.count,
            "summary_digest": self.summary_digest,
            "global_weights_fp": list(self.global_weights_fp),
            "regime_weights_fp": {k: list(v) for k, v in sorted(self.regime_weights_fp.items())},
            "drift_status": self.drift_status,
            "quarantined_cavities": list(self.quarantined_cavities),
        }


@dataclass(frozen=True)
class FastPathResult:
    strategy: str
    parity_ok: bool
    porosity_diff_fp: int
    max_weight_diff_fp: int
    digest_match: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReconcileReceipt:
    """Full receipt of a resume run, including the explicit basis for every decision."""

    status: str
    canonical_batch_count: int
    replayed_record_count: int
    empty_batch_count: int
    plan: ReconcilePlan
    canonical_snapshot: CanonicalReplaySnapshot
    fast_path: FastPathResult
    measured_seconds: float
    measured_peak_memory_kib: float
    budget_status: str
    budget_detail: dict[str, Any]
    rebooked_batch_keys: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "canonical_batch_count": self.canonical_batch_count,
            "replayed_record_count": self.replayed_record_count,
            "empty_batch_count": self.empty_batch_count,
            "plan": self.plan.to_dict(),
            "canonical_snapshot": self.canonical_snapshot.to_dict(),
            "fast_path": self.fast_path.to_dict(),
            "measured_seconds": round(self.measured_seconds, 6),
            "measured_peak_memory_kib": round(self.measured_peak_memory_kib, 2),
            "budget_status": self.budget_status,
            "budget_detail": self.budget_detail,
            "rebooked_batch_keys": list(self.rebooked_batch_keys),
        }
