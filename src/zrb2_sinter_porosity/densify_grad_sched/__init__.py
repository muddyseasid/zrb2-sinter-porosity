"""Warm-restart coordinate-clipped fixed-point gradient accumulator with epoch fencing."""

from zrb2_sinter_porosity.densify_grad_sched.contracts import (
    PARAM_COUNT,
    EpochFenceError,
    GradSchedConfig,
    GradSnapshot,
    GradStepReceipt,
    StagedGradSummary,
)
from zrb2_sinter_porosity.densify_grad_sched.service import (
    DensifyGradSchedService,
    compute_warm_restart_lr,
)

__all__ = [
    "DensifyGradSchedService",
    "EpochFenceError",
    "GradSchedConfig",
    "GradSnapshot",
    "GradStepReceipt",
    "PARAM_COUNT",
    "StagedGradSummary",
    "compute_warm_restart_lr",
]
