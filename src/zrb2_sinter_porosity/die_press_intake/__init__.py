"""Die-press telemetry intake, causal cutoff, masking, and canonical shard routing."""

from zrb2_sinter_porosity.die_press_intake.contracts import (
    CleanCavityReading,
    IntakeBatchResult,
    IntakeConfig,
    RawCavityReading,
    RejectedReading,
    RejectionReason,
)
from zrb2_sinter_porosity.die_press_intake.service import (
    DiePressIntakeService,
    canonical_reading_key,
    compute_shard_id,
)

__all__ = [
    "CleanCavityReading",
    "DiePressIntakeService",
    "IntakeBatchResult",
    "IntakeConfig",
    "RawCavityReading",
    "RejectedReading",
    "RejectionReason",
    "canonical_reading_key",
    "compute_shard_id",
]
