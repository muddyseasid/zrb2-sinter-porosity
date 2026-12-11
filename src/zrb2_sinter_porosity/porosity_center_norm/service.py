"""Offset-invariant two-pass sample-anchor standardization for ZrB2 sintering telemetry."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal, localcontext
from typing import Any

from zrb2_sinter_porosity.die_press_intake.contracts import CleanCavityReading
from zrb2_sinter_porosity.porosity_center_norm.contracts import (
    FEATURE_NAMES,
    FeatureAnchorStats,
    NormBatchOutput,
    NormConfig,
    NormEpochSnapshot,
    NormalizedCavityVector,
)


def _to_dec(val: float) -> Decimal:
    return Decimal(str(float(val)))


def merge_anchor_stats(
    left: FeatureAnchorStats,
    right: FeatureAnchorStats,
    precision: int = 38,
) -> FeatureAnchorStats:
    """Associative, commutative merge of two sample-anchored moment blocks."""
    if left.count == 0:
        return right
    if right.count == 0:
        return left

    with localcontext() as ctx:
        ctx.prec = precision
        common = left.anchor if left.anchor <= right.anchor else right.anchor
        dl, dr = left.anchor - common, right.anchor - common
        nl, nr = Decimal(left.count), Decimal(right.count)
        sum_l = left.shifted_sum + nl * dl
        sq_l = left.shifted_sq + Decimal(2) * dl * left.shifted_sum + nl * dl * dl
        sum_r = right.shifted_sum + nr * dr
        sq_r = right.shifted_sq + Decimal(2) * dr * right.shifted_sum + nr * dr * dr
        return FeatureAnchorStats(left.count + right.count, common, sum_l + sum_r, sq_l + sq_r)


class PorosityCenterNormService:
    """Maintains sample-anchored feature dispersion moments and standardizes readings."""

    def __init__(self, config: NormConfig | None = None) -> None:
        self._config = config or NormConfig()
        self._epoch_id = 0
        self._stats: dict[str, FeatureAnchorStats] = {n: FeatureAnchorStats.empty() for n in FEATURE_NAMES}

    @property
    def epoch_id(self) -> int:
        return self._epoch_id

    def export_snapshot(self) -> NormEpochSnapshot:
        return NormEpochSnapshot(self._epoch_id, dict(self._stats))

    def restore_snapshot(self, snapshot: NormEpochSnapshot) -> None:
        self._epoch_id = snapshot.epoch_id
        self._stats = {n: snapshot.feature_stats.get(n, FeatureAnchorStats.empty()) for n in FEATURE_NAMES}

    def export_state_dict(self) -> dict[str, Any]:
        return self.export_snapshot().to_dict()

    def restore_state_dict(self, payload: dict[str, Any]) -> None:
        self.restore_snapshot(NormEpochSnapshot.from_dict(payload))

    def compute_batch_stats(self, readings: Sequence[CleanCavityReading]) -> dict[str, FeatureAnchorStats]:
        if not readings:
            return {name: FeatureAnchorStats.empty() for name in FEATURE_NAMES}
        result: dict[str, FeatureAnchorStats] = {}
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            for name in FEATURE_NAMES:
                vals = [_to_dec(getattr(rec, name)) for rec in readings]
                anchor = min(vals)
                shifted = [v - anchor for v in vals]
                result[name] = FeatureAnchorStats(
                    len(vals), anchor, sum(shifted, Decimal("0")), sum((d * d for d in shifted), Decimal("0"))
                )
        return result

    def absorb_readings(
        self, readings: Sequence[CleanCavityReading], next_epoch_id: int | None = None
    ) -> NormBatchOutput:
        batch_stats = self.compute_batch_stats(readings)
        for name in FEATURE_NAMES:
            self._stats[name] = merge_anchor_stats(
                self._stats[name], batch_stats[name], precision=self._config.decimal_precision
            )
        if next_epoch_id is not None:
            self._epoch_id = next_epoch_id
        return self.transform_readings(readings)

    def retract_readings(self, revoked_readings: Sequence[CleanCavityReading]) -> None:
        if not revoked_readings:
            return
        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            for name in FEATURE_NAMES:
                cur = self._stats[name]
                if cur.count == 0:
                    continue
                cnt, s_sum, s_sq = cur.count, cur.shifted_sum, cur.shifted_sq
                for rec in revoked_readings:
                    delta = _to_dec(getattr(rec, name)) - cur.anchor
                    cnt -= 1
                    s_sum -= delta
                    s_sq -= delta * delta
                if cnt <= 0:
                    self._stats[name] = FeatureAnchorStats.empty()
                else:
                    self._stats[name] = FeatureAnchorStats(cnt, cur.anchor, s_sum, max(s_sq, Decimal("0")))

    def _resolve_moments(
        self, active_stats: dict[str, FeatureAnchorStats]
    ) -> tuple[dict[str, float], dict[str, float], tuple[str, ...], dict[str, Decimal], dict[str, Decimal]]:
        means: dict[str, float] = {}
        stds: dict[str, float] = {}
        zero_var: list[str] = []
        mean_offsets: dict[str, Decimal] = {}
        std_decs: dict[str, Decimal] = {}
        floor_dec = Decimal(str(self._config.min_variance_floor))

        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            for name in FEATURE_NAMES:
                st = active_stats[name]
                if st.count == 0:
                    means[name], stds[name] = 0.0, 1.0
                    mean_offsets[name], std_decs[name] = Decimal("0"), Decimal("0")
                    continue
                n_dec = Decimal(st.count)
                m_off = st.shifted_sum / n_dec
                mean_offsets[name] = m_off
                means[name] = float(st.anchor + m_off)
                m2 = max(st.shifted_sq - (st.shifted_sum * st.shifted_sum) / n_dec, Decimal("0"))
                var_dec = m2 / n_dec
                if var_dec <= floor_dec:
                    stds[name], std_decs[name] = 0.0, Decimal("0")
                    zero_var.append(name)
                else:
                    s_dec = var_dec.sqrt()
                    stds[name], std_decs[name] = float(s_dec), s_dec
        return means, stds, tuple(zero_var), mean_offsets, std_decs

    def current_moments(self) -> tuple[dict[str, float], dict[str, float], tuple[str, ...]]:
        means, stds, zero_var, _, _ = self._resolve_moments(self._stats)
        return means, stds, zero_var

    def transform_readings(
        self,
        readings: Sequence[CleanCavityReading],
        reference_stats: dict[str, FeatureAnchorStats] | None = None,
    ) -> NormBatchOutput:
        active = reference_stats if reference_stats is not None else self._stats
        means, stds, zero_var, mean_offsets, std_decs = self._resolve_moments(active)
        ordered = sorted(readings, key=lambda r: r.canonical_key)
        vectors: list[NormalizedCavityVector] = []

        with localcontext() as ctx:
            ctx.prec = self._config.decimal_precision
            for rec in ordered:
                z_vals = []
                for name in FEATURE_NAMES:
                    st, s_dec = active[name], std_decs[name]
                    if st.count == 0 or s_dec == Decimal("0"):
                        z_vals.append(0.0)
                    else:
                        centered = (_to_dec(getattr(rec, name)) - st.anchor) - mean_offsets[name]
                        z_vals.append(float(centered / s_dec))
                vectors.append(
                    NormalizedCavityVector(
                        rec.press_unit, rec.die_cavity, rec.reading_seq, rec.shard_id,
                        rec.apparent_porosity_pct, (z_vals[0], z_vals[1], z_vals[2], z_vals[3]),
                    )
                )

        total_count = sum(active[name].count for name in FEATURE_NAMES) // len(FEATURE_NAMES)
        return NormBatchOutput(total_count, len(ordered) == 0, means, stds, zero_var, tuple(vectors))
