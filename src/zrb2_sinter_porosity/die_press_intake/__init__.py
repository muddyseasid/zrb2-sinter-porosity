"""Die-press telemetry intake, causal cutoff, masking, and canonical shard routing."""

from zrb2_sinter_porosity.die_press_intake.contracts import (
    PROCESS_MODE_HIGH_VACUUM_LEGACY,
    PROCESS_MODE_STANDARD,
    VALID_PROCESS_MODES,
    CleanCavityReading,
    IntakeBatchResult,
    IntakeConfig,
    RawCavityReading,
    RejectedReading,
    RejectionReason,
    normalize_process_mode,
)
from zrb2_sinter_porosity.die_press_intake.service import (
    DiePressIntakeService,
    canonical_reading_key,
    compute_shard_id,
)

__all__ = [
    "PROCESS_MODE_HIGH_VACUUM_LEGACY",
    "PROCESS_MODE_STANDARD",
    "VALID_PROCESS_MODES",
    "CleanCavityReading",
    "DiePressIntakeService",
    "IntakeBatchResult",
    "IntakeConfig",
    "RawCavityReading",
    "RejectedReading",
    "RejectionReason",
    "canonical_reading_key",
    "compute_shard_id",
    "normalize_process_mode",
]
