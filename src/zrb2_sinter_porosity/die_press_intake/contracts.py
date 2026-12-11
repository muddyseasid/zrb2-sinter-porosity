"""Data contracts for ultra-high-temperature ZrB2 die-press telemetry intake."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any


class RejectionReason(str, Enum):
    DUMMY_MASKED = "DUMMY_MASKED"
    FUTURE_TIMESTAMP = "FUTURE_TIMESTAMP"
    NON_FINITE = "NON_FINITE"
    OUT_OF_RANGE = "OUT_OF_RANGE"
    INVALID_IDENTITY = "INVALID_IDENTITY"
    DUPLICATE_KEY = "DUPLICATE_KEY"
    INVALID_PROCESS_MODE = "INVALID_PROCESS_MODE"


# Sintering process regimes. Legacy high-vacuum tooling mixed into the same
# campaign must not contaminate the standard-cavity densification estimate, so
# every reading carries an explicit regime tag (defaulting to STANDARD).
PROCESS_MODE_STANDARD = "STANDARD"
PROCESS_MODE_HIGH_VACUUM_LEGACY = "HIGH_VACUUM_LEGACY"
VALID_PROCESS_MODES: frozenset[str] = frozenset(
    {PROCESS_MODE_STANDARD, PROCESS_MODE_HIGH_VACUUM_LEGACY}
)


def normalize_process_mode(raw: Any) -> str:
    """Coerces an inbound process-mode tag to a canonical uppercase regime string."""
    mode = str(raw if raw is not None else PROCESS_MODE_STANDARD).strip().upper()
    return mode or PROCESS_MODE_STANDARD


@dataclass(frozen=True)
class IntakeConfig:
    shard_count: int = 4
    min_temp_c: float = 20.0
    max_temp_c: float = 1_000_000_000.0
    min_load_mpa: float = 0.0
    max_load_mpa: float = 500.0
    min_vacuum_pa: float = 0.0
    max_vacuum_pa: float = 101_325.0
    min_soak_min: float = 0.0
    max_soak_min: float = 10_080.0
    min_porosity_pct: float = 0.0
    max_porosity_pct: float = 100.0

    def __post_init__(self) -> None:
        if self.shard_count < 1:
            raise ValueError("shard_count must be >= 1")


@dataclass(frozen=True)
class RawCavityReading:
    press_unit: str
    die_cavity: str
    reading_seq: int
    event_ts_ms: int
    die_temp_c: float
    uniaxial_load_mpa: float
    vacuum_pa: float
    soak_min: float
    apparent_porosity_pct: float
    is_dummy_die: bool = False
    process_mode: str = PROCESS_MODE_STANDARD

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> RawCavityReading:
        nan = float("nan")
        return cls(
            str(raw.get("press_unit", "")),
            str(raw.get("die_cavity", "")),
            int(raw.get("reading_seq", -1)),
            int(raw.get("event_ts_ms", -1)),
            float(raw.get("die_temp_c", nan)),
            float(raw.get("uniaxial_load_mpa", nan)),
            float(raw.get("vacuum_pa", nan)),
            float(raw.get("soak_min", nan)),
            float(raw.get("apparent_porosity_pct", nan)),
            bool(raw.get("is_dummy_die", False)),
            normalize_process_mode(raw.get("process_mode", PROCESS_MODE_STANDARD)),
        )


@dataclass(frozen=True)
class CleanCavityReading:
    press_unit: str
    die_cavity: str
    reading_seq: int
    event_ts_ms: int
    die_temp_c: float
    uniaxial_load_mpa: float
    vacuum_pa: float
    soak_min: float
    apparent_porosity_pct: float
    shard_id: int
    process_mode: str = PROCESS_MODE_STANDARD

    @property
    def canonical_key(self) -> tuple[str, str, int]:
        return (self.press_unit, self.die_cavity, self.reading_seq)

    @property
    def key_str(self) -> str:
        return f"{self.press_unit}|{self.die_cavity}|{self.reading_seq}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CleanCavityReading:
        return cls(
            str(payload["press_unit"]),
            str(payload["die_cavity"]),
            int(payload["reading_seq"]),
            int(payload["event_ts_ms"]),
            float(payload["die_temp_c"]),
            float(payload["uniaxial_load_mpa"]),
            float(payload["vacuum_pa"]),
            float(payload["soak_min"]),
            float(payload["apparent_porosity_pct"]),
            int(payload["shard_id"]),
            normalize_process_mode(payload.get("process_mode", PROCESS_MODE_STANDARD)),
        )


@dataclass(frozen=True)
class RejectedReading:
    press_unit: str
    die_cavity: str
    reading_seq: int
    event_ts_ms: int
    reason: RejectionReason
    detail: str


@dataclass(frozen=True)
class IntakeBatchResult:
    cutoff_ts_ms: int
    accepted: tuple[CleanCavityReading, ...]
    shard_buckets: dict[int, tuple[CleanCavityReading, ...]]
    rejected: tuple[RejectedReading, ...]
    dummy_masked_count: int
    future_blocked_count: int
    non_finite_count: int
    duplicate_count: int
    intake_digest: str
