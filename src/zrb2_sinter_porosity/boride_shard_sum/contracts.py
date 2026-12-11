"""Contracts for fixed-point 10^10 scaled-integer shard reduction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

FIXED_SCALE: int = 10_000_000_000


@dataclass(frozen=True)
class ShardSumConfig:
    scale_digits: int = 10

    def __post_init__(self) -> None:
        if self.scale_digits != 10:
            raise ValueError("scale_digits must be 10 to preserve fixed 10^10 scaling")


@dataclass(frozen=True)
class CavityContribution:
    key_str: str
    die_cavity: str
    shard_id: int
    porosity_fp: int
    temp_fp: int
    load_fp: int
    vacuum_fp: int
    soak_fp: int
    densify_index_fp: int


@dataclass(frozen=True)
class ShardAccumulator:
    count: int
    porosity_sum_fp: int
    temp_sum_fp: int
    load_sum_fp: int
    vacuum_sum_fp: int
    soak_sum_fp: int
    densify_sum_fp: int
    cavity_counts: dict[str, int]
    cavity_porosity_fp: dict[str, int]
    active_keys: frozenset[str]

    @classmethod
    def empty(cls) -> ShardAccumulator:
        return cls(0, 0, 0, 0, 0, 0, 0, {}, {}, frozenset())

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "porosity_sum_fp": self.porosity_sum_fp,
            "temp_sum_fp": self.temp_sum_fp,
            "load_sum_fp": self.load_sum_fp,
            "vacuum_sum_fp": self.vacuum_sum_fp,
            "soak_sum_fp": self.soak_sum_fp,
            "densify_sum_fp": self.densify_sum_fp,
            "cavity_counts": dict(sorted(self.cavity_counts.items())),
            "cavity_porosity_fp": dict(sorted(self.cavity_porosity_fp.items())),
            "active_keys": sorted(self.active_keys),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ShardAccumulator:
        return cls(
            int(payload.get("count", 0)),
            int(payload.get("porosity_sum_fp", 0)),
            int(payload.get("temp_sum_fp", 0)),
            int(payload.get("load_sum_fp", 0)),
            int(payload.get("vacuum_sum_fp", 0)),
            int(payload.get("soak_sum_fp", 0)),
            int(payload.get("densify_sum_fp", 0)),
            {str(k): int(v) for k, v in payload.get("cavity_counts", {}).items()},
            {str(k): int(v) for k, v in payload.get("cavity_porosity_fp", {}).items()},
            frozenset(str(k) for k in payload.get("active_keys", [])),
        )


@dataclass(frozen=True)
class RetractionDelta:
    retracted_count: int
    retracted_keys: tuple[str, ...]
    porosity_delta_fp: int
    temp_delta_fp: int
    load_delta_fp: int
    vacuum_delta_fp: int
    soak_delta_fp: int
    densify_delta_fp: int

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["retracted_keys"] = list(self.retracted_keys)
        return data


@dataclass(frozen=True)
class ShardSummary:
    count: int
    porosity_sum_fp: int
    mean_porosity_pct: float
    mean_densify_ratio: float
    cavity_mean_porosity: dict[str, float]
    summary_digest: str
