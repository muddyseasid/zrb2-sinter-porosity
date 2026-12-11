"""Contracts for six-mode execution parity, fault replay, and memory benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class AuditConfig:
    micro_batch_size: int = 3
    shuffle_seed: int = 1511
    shift_offset_c: float = 10_000_000.0

    def __post_init__(self) -> None:
        if self.micro_batch_size < 1:
            raise ValueError("micro_batch_size must be >= 1")


@dataclass(frozen=True)
class ModeExecutionSnapshot:
    mode: str
    accepted_count: int
    porosity_sum_fp: int
    summary_digest: str
    staged_grad_sum_fp: tuple[int, int, int, int, int]
    stepped_weights_fp: tuple[int, int, int, int, int]
    cavity_weights: dict[str, float]
    drift_score: float

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["staged_grad_sum_fp"] = list(self.staged_grad_sum_fp)
        data["stepped_weights_fp"] = list(self.stepped_weights_fp)
        return data


@dataclass(frozen=True)
class ParityAuditReport:
    all_equal: bool
    baseline_mode: str
    max_weight_diff_fp: int
    max_porosity_diff_fp: int
    mismatched_modes: tuple[str, ...]
    modes: dict[str, ModeExecutionSnapshot]

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_equal": self.all_equal,
            "baseline_mode": self.baseline_mode,
            "max_weight_diff_fp": self.max_weight_diff_fp,
            "max_porosity_diff_fp": self.max_porosity_diff_fp,
            "mismatched_modes": list(self.mismatched_modes),
            "modes": {k: v.to_dict() for k, v in sorted(self.modes.items())},
        }


@dataclass(frozen=True)
class FaultCheckResult:
    name: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FaultReplayReport:
    all_passed: bool
    checks: tuple[FaultCheckResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"all_passed": self.all_passed, "checks": [c.to_dict() for c in self.checks]}


@dataclass(frozen=True)
class BenchmarkReport:
    items: int
    batches: int
    total_seconds: float
    throughput_items_per_sec: float
    p50_ms: float
    p95_ms: float
    peak_memory_kib: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": self.items, "batches": self.batches,
            "total_seconds": round(self.total_seconds, 6),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p50_ms": round(self.p50_ms, 4), "p95_ms": round(self.p95_ms, 4),
            "peak_memory_kib": round(self.peak_memory_kib, 2),
        }
