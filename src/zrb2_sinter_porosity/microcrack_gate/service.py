"""Thermal-shock drift gating, shifted cavity severity weighting, and outlier quarantine."""

from __future__ import annotations

import math
import statistics
from typing import Any

from zrb2_sinter_porosity.boride_shard_sum.contracts import ShardSummary
from zrb2_sinter_porosity.microcrack_gate.contracts import (
    DriftDecision,
    DriftStatus,
    GateSnapshot,
    MicrocrackGateConfig,
    VersionFenceError,
)
from zrb2_sinter_porosity.porosity_center_norm.contracts import NormBatchOutput


def compute_cavity_weights(cavity_scores: dict[str, float]) -> dict[str, float]:
    """Computes overflow/underflow-safe normalized attention weights over die cavities."""
    if not cavity_scores:
        return {}
    ordered_keys = sorted(cavity_scores.keys())
    values: list[float] = []
    for key in ordered_keys:
        val = float(cavity_scores[key])
        if not math.isfinite(val):
            raise ValueError(f"non-finite severity score for cavity {key}")
        values.append(val)

    peak = max(values)
    exp_vals: list[float] = []
    for val in values:
        shifted = val - peak
        exp_vals.append(0.0 if shifted < -700.0 else math.exp(shifted))

    total = math.fsum(exp_vals)
    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / len(ordered_keys)
        return {key: uniform for key in ordered_keys}
    return {key: round(ev / total, 12) for key, ev in zip(ordered_keys, exp_vals)}


class MicrocrackGateService:
    """Evaluates thermal-shock porosity drift, quarantines outlier cavities, and fences versions."""

    def __init__(self, config: MicrocrackGateConfig | None = None) -> None:
        self._config = config or MicrocrackGateConfig()
        self._active_version = 0
        self._active_epoch_id = 0
        self._baseline_porosity_pct: float | None = None
        self._baseline_temp_c: float | None = None
        self._quarantined: set[str] = set()
        self._last_drift_score = 0.0
        self._last_status = DriftStatus.NOMINAL

    @property
    def active_version(self) -> int:
        return self._active_version

    @property
    def quarantined_cavities(self) -> tuple[str, ...]:
        return tuple(sorted(self._quarantined))

    def export_snapshot(self) -> GateSnapshot:
        return GateSnapshot(
            active_version=self._active_version,
            active_epoch_id=self._active_epoch_id,
            baseline_porosity_pct=self._baseline_porosity_pct,
            baseline_temp_c=self._baseline_temp_c,
            quarantined_cavities=tuple(sorted(self._quarantined)),
            last_drift_score=self._last_drift_score,
            last_status=self._last_status,
        )

    def restore_snapshot(
        self,
        snapshot: GateSnapshot,
        fenced_version: int | None = None,
    ) -> None:
        """Atomically restores gate state and optionally advances the version fence."""
        self._active_version = (
            fenced_version if fenced_version is not None else snapshot.active_version
        )
        self._active_epoch_id = snapshot.active_epoch_id
        self._baseline_porosity_pct = snapshot.baseline_porosity_pct
        self._baseline_temp_c = snapshot.baseline_temp_c
        self._quarantined = set(snapshot.quarantined_cavities)
        self._last_drift_score = snapshot.last_drift_score
        self._last_status = snapshot.last_status

    def export_state_dict(self) -> dict[str, Any]:
        return self.export_snapshot().to_dict()

    def restore_state_dict(
        self,
        payload: dict[str, Any],
        fenced_version: int | None = None,
    ) -> None:
        self.restore_snapshot(GateSnapshot.from_dict(payload), fenced_version=fenced_version)

    def detect_outlier_cavities(
        self,
        cavity_mean_porosity: dict[str, float],
    ) -> tuple[tuple[str, ...], dict[str, str]]:
        if len(cavity_mean_porosity) < self._config.min_cavities_for_quarantine:
            return (), {}
        ordered_items = sorted(cavity_mean_porosity.items())
        values = [val for _, val in ordered_items]
        med = statistics.median(values)
        abs_devs = [abs(v - med) for v in values]
        mad = statistics.median(abs_devs)
        robust_scale = max(1.4826 * mad, self._config.porosity_scale_floor)

        flagged: list[str] = []
        reasons: dict[str, str] = {}
        for cavity, mean_p in ordered_items:
            z_robust = abs(mean_p - med) / robust_scale
            if z_robust >= self._config.quarantine_z_threshold:
                flagged.append(cavity)
                reasons[cavity] = (
                    f"cavity porosity {mean_p:.3f}% deviates from median {med:.3f}% "
                    f"(robust_z={z_robust:.2f})"
                )
        return tuple(flagged), reasons

    def evaluate_batch(
        self,
        summary: ShardSummary,
        norm_output: NormBatchOutput,
        request_version: int,
        next_epoch_id: int | None = None,
        advance_version: int | None = None,
    ) -> DriftDecision:
        if request_version != self._active_version:
            raise VersionFenceError(
                f"request version {request_version} fenced against active version {self._active_version}"
            )

        if summary.count == 0:
            if advance_version is not None:
                self._active_version = advance_version
            if next_epoch_id is not None:
                self._active_epoch_id = next_epoch_id
            return DriftDecision(
                active_version=self._active_version,
                status=DriftStatus.NOMINAL,
                drift_score=0.0,
                cavity_weights={},
                quarantined_cavities=tuple(sorted(self._quarantined)),
                quarantine_reasons={},
                baseline_porosity_pct=self._baseline_porosity_pct,
            )

        if self._baseline_porosity_pct is None:
            self._baseline_porosity_pct = summary.mean_porosity_pct
            self._baseline_temp_c = norm_output.means.get("die_temp_c", 0.0)

        flagged, reasons = self.detect_outlier_cavities(summary.cavity_mean_porosity)
        for cavity in flagged:
            self._quarantined.add(cavity)

        severity_logits: dict[str, float] = {}
        for cavity, mean_p in sorted(summary.cavity_mean_porosity.items()):
            delta_p = abs(mean_p - self._baseline_porosity_pct)
            penalty = 2.0 if cavity in self._quarantined else 0.0
            severity_logits[cavity] = round(delta_p + penalty, 9)
        cavity_weights = compute_cavity_weights(severity_logits)

        porosity_shift = abs(summary.mean_porosity_pct - self._baseline_porosity_pct)
        drift_score = round(porosity_shift + 0.75 * len(flagged), 9)

        if drift_score >= self._config.drift_halt_threshold:
            status = DriftStatus.HALT
        elif drift_score >= self._config.drift_warn_threshold or flagged:
            status = DriftStatus.WARN
        else:
            status = DriftStatus.NOMINAL

        self._last_drift_score = drift_score
        self._last_status = status
        if next_epoch_id is not None:
            self._active_epoch_id = next_epoch_id
        if advance_version is not None:
            self._active_version = advance_version

        return DriftDecision(
            active_version=self._active_version,
            status=status,
            drift_score=drift_score,
            cavity_weights=cavity_weights,
            quarantined_cavities=tuple(sorted(self._quarantined)),
            quarantine_reasons=reasons,
            baseline_porosity_pct=self._baseline_porosity_pct,
        )
