"""Epoch-fenced fixed-point micro-batch gradient accumulation and warm-restart updates."""

from __future__ import annotations

import math
from collections.abc import Sequence
from decimal import Decimal
from typing import Any

from zrb2_sinter_porosity.boride_shard_sum.contracts import FIXED_SCALE
from zrb2_sinter_porosity.boride_shard_sum.service import from_fixed, to_fixed
from zrb2_sinter_porosity.densify_grad_sched.contracts import (
    PARAM_COUNT,
    EpochFenceError,
    GradSchedConfig,
    GradSnapshot,
    GradStepReceipt,
    StagedGradSummary,
)
from zrb2_sinter_porosity.porosity_center_norm.contracts import NormalizedCavityVector

_SCALE_DEC = Decimal(FIXED_SCALE)


def compute_warm_restart_lr(step_num: int, config: GradSchedConfig) -> float:
    """Deterministic cosine warm-restart schedule indexed by integer step count."""
    if step_num < 0:
        raise ValueError("step_num must be >= 0")
    cycle_pos = step_num % config.restart_period
    phase = math.pi * (cycle_pos / config.restart_period)
    factor = 0.5 * (1.0 + math.cos(phase))
    raw_lr = config.min_lr + (config.base_lr - config.min_lr) * factor
    return from_fixed(to_fixed(raw_lr))


class DensifyGradSchedService:
    """Accumulates fixed-point gradients across micro-batches and steps regression weights."""

    def __init__(
        self,
        config: GradSchedConfig | None = None,
        initial_weights: Sequence[float] | None = None,
    ) -> None:
        self._config = config or GradSchedConfig()
        self._epoch_id = 0
        self._step_num = 0
        if initial_weights is None:
            self._weights_fp: tuple[int, int, int, int, int] = (
                to_fixed(-0.8),
                to_fixed(-0.6),
                to_fixed(0.4),
                to_fixed(-0.3),
                to_fixed(5.0),
            )
        else:
            if len(initial_weights) != PARAM_COUNT:
                raise ValueError(f"initial_weights must have length {PARAM_COUNT}")
            self._weights_fp = tuple(to_fixed(w) for w in initial_weights)  # type: ignore[assignment]
        self._staged_grad_sum_fp: list[int] = [0] * PARAM_COUNT
        self._staged_loss_sum_fp: int = 0
        self._staged_count: int = 0
        self._staged_keys: set[str] = set()

    @property
    def epoch_id(self) -> int:
        return self._epoch_id

    @property
    def step_num(self) -> int:
        return self._step_num

    @property
    def weights_fp(self) -> tuple[int, int, int, int, int]:
        return self._weights_fp

    @property
    def weights(self) -> tuple[float, float, float, float, float]:
        return tuple(from_fixed(w) for w in self._weights_fp)  # type: ignore[return-value]

    @property
    def staged_count(self) -> int:
        return self._staged_count

    def export_snapshot(self) -> GradSnapshot:
        return GradSnapshot(
            epoch_id=self._epoch_id,
            step_num=self._step_num,
            weights_fp=self._weights_fp,
        )

    def restore_snapshot(self, snapshot: GradSnapshot) -> None:
        """Restores committed weights and completely purges any uncommitted staged gradients."""
        self._epoch_id = snapshot.epoch_id
        self._step_num = snapshot.step_num
        self._weights_fp = snapshot.weights_fp
        self.purge_staged_buffer()

    def export_state_dict(self) -> dict[str, Any]:
        return self.export_snapshot().to_dict()

    def restore_state_dict(self, payload: dict[str, Any]) -> None:
        self.restore_snapshot(GradSnapshot.from_dict(payload))

    def purge_staged_buffer(self) -> None:
        self._staged_grad_sum_fp = [0] * PARAM_COUNT
        self._staged_loss_sum_fp = 0
        self._staged_count = 0
        self._staged_keys.clear()

    def predict_porosity(self, vector: NormalizedCavityVector) -> float:
        w_decs = [Decimal(w) / _SCALE_DEC for w in self._weights_fp]
        x_decs = [Decimal(str(z)) for z in vector.z_features] + [Decimal("1")]
        pred = sum((w * x for w, x in zip(w_decs, x_decs)), Decimal("0"))
        return float(pred)

    def stage_micro_batch(
        self,
        vectors: Sequence[NormalizedCavityVector],
        batch_epoch: int,
    ) -> StagedGradSummary:
        if batch_epoch != self._epoch_id:
            raise EpochFenceError(
                f"batch epoch {batch_epoch} does not match active optimizer epoch {self._epoch_id}"
            )
        w_decs = [Decimal(w) / _SCALE_DEC for w in self._weights_fp]
        ordered = sorted(vectors, key=lambda v: v.key_str)

        for vec in ordered:
            if vec.key_str in self._staged_keys:
                continue
            self._staged_keys.add(vec.key_str)
            x_decs = [Decimal(str(z)) for z in vec.z_features] + [Decimal("1")]
            pred = sum((w * x for w, x in zip(w_decs, x_decs)), Decimal("0"))
            target = Decimal(str(float(vec.apparent_porosity_pct)))
            residual = pred - target
            sq_err = residual * residual * Decimal("0.5")
            self._staged_loss_sum_fp += to_fixed(sq_err)
            for idx in range(PARAM_COUNT):
                self._staged_grad_sum_fp[idx] += to_fixed(residual * x_decs[idx])
            self._staged_count += 1

        return StagedGradSummary(
            epoch_id=self._epoch_id,
            staged_count=self._staged_count,
            grad_sum_fp=tuple(self._staged_grad_sum_fp),  # type: ignore[arg-type]
            staged_loss_sum_fp=self._staged_loss_sum_fp,
        )

    def step_epoch(self, next_epoch_id: int | None = None) -> GradStepReceipt:
        lr = compute_warm_restart_lr(self._step_num, self._config)
        if self._staged_count == 0:
            if next_epoch_id is not None:
                self._epoch_id = next_epoch_id
            return GradStepReceipt(
                epoch_id=self._epoch_id,
                step_num=self._step_num,
                learning_rate=lr,
                applied_samples=0,
                clipped_coords=(),
                mean_grad_fp=(0, 0, 0, 0, 0),
                weights=self.weights,
                weights_fp=self._weights_fp,
            )

        count_dec = Decimal(self._staged_count)
        lr_dec = Decimal(str(lr))
        clip_dec = Decimal(str(self._config.clip_bound))
        mean_grads_fp: list[int] = []
        clipped_indices: list[int] = []
        updated_weights: list[int] = []

        for idx in range(PARAM_COUNT):
            mean_g = Decimal(self._staged_grad_sum_fp[idx]) / (count_dec * _SCALE_DEC)
            if mean_g > clip_dec:
                mean_g = clip_dec
                clipped_indices.append(idx)
            elif mean_g < -clip_dec:
                mean_g = -clip_dec
                clipped_indices.append(idx)
            mean_g_fp = to_fixed(mean_g)
            mean_grads_fp.append(mean_g_fp)
            delta_fp = to_fixed(lr_dec * mean_g)
            updated_weights.append(self._weights_fp[idx] - delta_fp)

        applied = self._staged_count
        self._weights_fp = tuple(updated_weights)  # type: ignore[assignment]
        self._step_num += 1
        self._epoch_id = next_epoch_id if next_epoch_id is not None else (self._epoch_id + 1)
        self.purge_staged_buffer()

        return GradStepReceipt(
            epoch_id=self._epoch_id,
            step_num=self._step_num,
            learning_rate=lr,
            applied_samples=applied,
            clipped_coords=tuple(clipped_indices),
            mean_grad_fp=tuple(mean_grads_fp),  # type: ignore[arg-type]
            weights=self.weights,
            weights_fp=self._weights_fp,
        )
