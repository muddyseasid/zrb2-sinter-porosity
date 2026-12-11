"""Contracts for offset-invariant two-pass dispersion scaling."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

FEATURE_NAMES: tuple[str, ...] = (
    "die_temp_c",
    "uniaxial_load_mpa",
    "vacuum_pa",
    "soak_min",
)


@dataclass(frozen=True)
class NormConfig:
    min_variance_floor: float = 1e-12
    decimal_precision: int = 38

    def __post_init__(self) -> None:
        if self.min_variance_floor < 0.0:
            raise ValueError("min_variance_floor must be >= 0.0")
        if self.decimal_precision < 20:
            raise ValueError("decimal_precision must be >= 20")


@dataclass(frozen=True)
class FeatureAnchorStats:
    count: int
    anchor: Decimal
    shifted_sum: Decimal
    shifted_sq: Decimal

    @classmethod
    def empty(cls) -> FeatureAnchorStats:
        zero = Decimal("0")
        return cls(count=0, anchor=zero, shifted_sum=zero, shifted_sq=zero)

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "anchor": str(self.anchor),
            "shifted_sum": str(self.shifted_sum),
            "shifted_sq": str(self.shifted_sq),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> FeatureAnchorStats:
        return cls(
            count=int(payload["count"]),
            anchor=Decimal(str(payload["anchor"])),
            shifted_sum=Decimal(str(payload["shifted_sum"])),
            shifted_sq=Decimal(str(payload["shifted_sq"])),
        )


@dataclass(frozen=True)
class NormalizedCavityVector:
    press_unit: str
    die_cavity: str
    reading_seq: int
    shard_id: int
    apparent_porosity_pct: float
    z_features: tuple[float, float, float, float]

    @property
    def key_str(self) -> str:
        return f"{self.press_unit}|{self.die_cavity}|{self.reading_seq}"


@dataclass(frozen=True)
class NormEpochSnapshot:
    epoch_id: int
    feature_stats: dict[str, FeatureAnchorStats]

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_id": self.epoch_id,
            "feature_stats": {k: v.to_dict() for k, v in sorted(self.feature_stats.items())},
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> NormEpochSnapshot:
        raw_stats = payload.get("feature_stats", {})
        return cls(
            epoch_id=int(payload.get("epoch_id", 0)),
            feature_stats={
                name: FeatureAnchorStats.from_dict(raw_stats[name])
                if name in raw_stats
                else FeatureAnchorStats.empty()
                for name in FEATURE_NAMES
            },
        )


@dataclass(frozen=True)
class NormBatchOutput:
    count: int
    is_empty: bool
    means: dict[str, float]
    stds: dict[str, float]
    zero_variance_features: tuple[str, ...]
    vectors: tuple[NormalizedCavityVector, ...]
