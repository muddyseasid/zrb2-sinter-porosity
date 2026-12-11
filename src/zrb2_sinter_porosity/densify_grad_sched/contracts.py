"""Contracts for warm-restart coordinate-clipped porosity gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

PARAM_COUNT: int = 5


class EpochFenceError(Exception):
    """Raised when a micro-batch carries a stale or mismatched sintering epoch id."""


@dataclass(frozen=True)
class GradSchedConfig:
    base_lr: float = 0.05
    min_lr: float = 0.005
    restart_period: int = 8
    clip_bound: float = 2.5

    def __post_init__(self) -> None:
        if self.base_lr <= 0.0 or self.min_lr < 0.0 or self.min_lr > self.base_lr:
            raise ValueError("invalid learning rate bounds")
        if self.restart_period < 1:
            raise ValueError("restart_period must be >= 1")
        if self.clip_bound <= 0.0:
            raise ValueError("clip_bound must be > 0.0")


@dataclass(frozen=True)
class GradSnapshot:
    epoch_id: int
    step_num: int
    weights_fp: tuple[int, int, int, int, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_id": self.epoch_id,
            "step_num": self.step_num,
            "weights_fp": list(self.weights_fp),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> GradSnapshot:
        raw_w = payload.get("weights_fp", [0, 0, 0, 0, 0])
        if len(raw_w) != PARAM_COUNT:
            raise ValueError(f"weights_fp must contain {PARAM_COUNT} entries")
        return cls(
            epoch_id=int(payload.get("epoch_id", 0)),
            step_num=int(payload.get("step_num", 0)),
            weights_fp=(
                int(raw_w[0]),
                int(raw_w[1]),
                int(raw_w[2]),
                int(raw_w[3]),
                int(raw_w[4]),
            ),
        )


@dataclass(frozen=True)
class StagedGradSummary:
    epoch_id: int
    staged_count: int
    grad_sum_fp: tuple[int, int, int, int, int]
    staged_loss_sum_fp: int


@dataclass(frozen=True)
class GradStepReceipt:
    epoch_id: int
    step_num: int
    learning_rate: float
    applied_samples: int
    clipped_coords: tuple[int, ...]
    mean_grad_fp: tuple[int, int, int, int, int]
    weights: tuple[float, float, float, float, float]
    weights_fp: tuple[int, int, int, int, int]
