"""Post-outage resume reconciliation: canonical whole-furnace replay, merge planning, budgets."""

from zrb2_sinter_porosity.resume_reconcile.budget_guard import ResourceBudgetGuard
from zrb2_sinter_porosity.resume_reconcile.contracts import (
    BUDGET_EXCEEDED,
    BUDGET_WITHIN_LIMIT,
    FAST_PATH_FALLBACK_CANONICAL,
    FAST_PATH_PARITY_OK,
    MERGE_OK,
    SPLIT_POROSITY_GAP,
    SPLIT_QUARANTINE_OR_HALT,
    SPLIT_REGIME_MISMATCH,
    SPLIT_RESOURCE_BUDGET,
    SPLIT_SINGLE_BATCH,
    BatchRegimeProfile,
    CanonicalReplaySnapshot,
    FastPathResult,
    PlannedUnit,
    ReconcilePlan,
    ReconcileReceipt,
    ResourceBudget,
    ResumeConfig,
)
from zrb2_sinter_porosity.resume_reconcile.engine import ReconcileEngine
from zrb2_sinter_porosity.resume_reconcile.planner import MergePlanner
from zrb2_sinter_porosity.resume_reconcile.replay import ReplayRunner, run_canonical_replay, run_fast_path

__all__ = [
    "BUDGET_EXCEEDED",
    "BUDGET_WITHIN_LIMIT",
    "FAST_PATH_FALLBACK_CANONICAL",
    "FAST_PATH_PARITY_OK",
    "MERGE_OK",
    "SPLIT_POROSITY_GAP",
    "SPLIT_QUARANTINE_OR_HALT",
    "SPLIT_REGIME_MISMATCH",
    "SPLIT_RESOURCE_BUDGET",
    "SPLIT_SINGLE_BATCH",
    "BatchRegimeProfile",
    "CanonicalReplaySnapshot",
    "FastPathResult",
    "MergePlanner",
    "PlannedUnit",
    "ReconcileEngine",
    "ReconcilePlan",
    "ReconcileReceipt",
    "ReplayRunner",
    "ResourceBudget",
    "ResourceBudgetGuard",
    "ResumeConfig",
    "run_canonical_replay",
    "run_fast_path",
]
