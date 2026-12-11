"""Contracts for thermal-shock microcrack drift gating and cavity quarantine."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class VersionFenceError(Exception):
    """Raised when an evaluation request presents a stale sintering version."""


class DriftStatus(str, Enum):
    NOMINAL = "NOMINAL"
    WARN = "WARN"
    HALT = "HALT"


@dataclass(frozen=True)
class MicrocrackGateConfig:
    drift_warn_threshold: float = 1.5
    drift_halt_threshold: float = 3.0
    quarantine_z_threshold: float = 3.5
    min_cavities_for_quarantine: int = 3
    porosity_scale_floor: float = 0.25

    def __post_init__(self) -> None:
        if self.drift_warn_threshold <= 0.0 or self.drift_halt_threshold <= self.drift_warn_threshold:
            raise ValueError("drift thresholds must satisfy 0 < warn < halt")
        if self.quarantine_z_threshold <= 0.0:
            raise ValueError("quarantine_z_threshold must be > 0")
        if self.min_cavities_for_quarantine < 2:
            raise ValueError("min_cavities_for_quarantine must be >= 2")


@dataclass(frozen=True)
class GateSnapshot:
    active_version: int
    active_epoch_id: int
    baseline_porosity_pct: float | None
    baseline_temp_c: float | None
    quarantined_cavities: tuple[str, ...]
    last_drift_score: float
    last_status: DriftStatus

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_version": self.active_version,
            "active_epoch_id": self.active_epoch_id,
            "baseline_porosity_pct": self.baseline_porosity_pct,
            "baseline_temp_c": self.baseline_temp_c,
            "quarantined_cavities": list(self.quarantined_cavities),
            "last_drift_score": self.last_drift_score,
            "last_status": self.last_status.value,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> GateSnapshot:
        raw_base_p = payload.get("baseline_porosity_pct")
        raw_base_t = payload.get("baseline_temp_c")
        return cls(
            active_version=int(payload.get("active_version", 0)),
            active_epoch_id=int(payload.get("active_epoch_id", 0)),
            baseline_porosity_pct=float(raw_base_p) if raw_base_p is not None else None,
            baseline_temp_c=float(raw_base_t) if raw_base_t is not None else None,
            quarantined_cavities=tuple(sorted(str(c) for c in payload.get("quarantined_cavities", []))),
            last_drift_score=float(payload.get("last_drift_score", 0.0)),
            last_status=DriftStatus(str(payload.get("last_status", DriftStatus.NOMINAL.value))),
        )


@dataclass(frozen=True)
class DriftDecision:
    active_version: int
    status: DriftStatus
    drift_score: float
    cavity_weights: dict[str, float]
    quarantined_cavities: tuple[str, ...]
    quarantine_reasons: dict[str, str]
    baseline_porosity_pct: float | None
