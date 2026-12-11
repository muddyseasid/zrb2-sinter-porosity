"""Six-mode parity verifier, fault-replay suite, and tracemalloc benchmark runner."""

from zrb2_sinter_porosity.sinter_parity_audit.contracts import (
    AuditConfig,
    BenchmarkReport,
    FaultCheckResult,
    FaultReplayReport,
    ModeExecutionSnapshot,
    ParityAuditReport,
)
from zrb2_sinter_porosity.sinter_parity_audit.service import (
    SinterParityAuditService,
    generate_synthetic_readings,
)

__all__ = [
    "AuditConfig",
    "BenchmarkReport",
    "FaultCheckResult",
    "FaultReplayReport",
    "ModeExecutionSnapshot",
    "ParityAuditReport",
    "SinterParityAuditService",
    "generate_synthetic_readings",
]
