"""Exact 10^10 fixed-point associative reduction and inverse retraction for die shards."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from decimal import ROUND_HALF_EVEN, Decimal
from typing import Any

from zrb2_sinter_porosity.boride_shard_sum.contracts import (
    FIXED_SCALE,
    CavityContribution,
    RetractionDelta,
    ShardAccumulator,
    ShardSumConfig,
    ShardSummary,
)
from zrb2_sinter_porosity.die_press_intake.contracts import CleanCavityReading
from zrb2_sinter_porosity.porosity_center_norm.contracts import NormalizedCavityVector

_SCALE_DEC = Decimal(FIXED_SCALE)


def to_fixed(value: float | Decimal) -> int:
    dec = value if isinstance(value, Decimal) else Decimal(str(float(value)))
    return int((dec * _SCALE_DEC).quantize(Decimal("1"), rounding=ROUND_HALF_EVEN))


def from_fixed(scaled: int) -> float:
    return float(Decimal(int(scaled)) / _SCALE_DEC)


def merge_accumulators(left: ShardAccumulator, right: ShardAccumulator) -> ShardAccumulator:
    """Pure integer associative merge of two shard accumulators."""
    if left.count == 0:
        return right
    if right.count == 0:
        return left
    overlap = left.active_keys & right.active_keys
    if overlap:
        raise ValueError(f"overlapping active keys during shard merge: {sorted(overlap)[:3]}")

    c_cnt = dict(left.cavity_counts)
    c_por = dict(left.cavity_porosity_fp)
    for cav, cnt in right.cavity_counts.items():
        c_cnt[cav] = c_cnt.get(cav, 0) + cnt
    for cav, p_fp in right.cavity_porosity_fp.items():
        c_por[cav] = c_por.get(cav, 0) + p_fp

    return ShardAccumulator(
        left.count + right.count,
        left.porosity_sum_fp + right.porosity_sum_fp,
        left.temp_sum_fp + right.temp_sum_fp,
        left.load_sum_fp + right.load_sum_fp,
        left.vacuum_sum_fp + right.vacuum_sum_fp,
        left.soak_sum_fp + right.soak_sum_fp,
        left.densify_sum_fp + right.densify_sum_fp,
        c_cnt,
        c_por,
        left.active_keys | right.active_keys,
    )


class BorideShardSumService:
    """Maintains epoch-scoped 10^10 fixed-point shard totals with exact retraction."""

    def __init__(self, config: ShardSumConfig | None = None) -> None:
        self._config = config or ShardSumConfig()
        self._epoch_id = 0
        self._accumulator = ShardAccumulator.empty()

    @property
    def epoch_id(self) -> int:
        return self._epoch_id

    @property
    def accumulator(self) -> ShardAccumulator:
        return self._accumulator

    def export_state_dict(self) -> dict[str, Any]:
        return {"epoch_id": self._epoch_id, "accumulator": self._accumulator.to_dict()}

    def restore_state_dict(self, payload: dict[str, Any]) -> None:
        self._epoch_id = int(payload.get("epoch_id", 0))
        self._accumulator = ShardAccumulator.from_dict(payload.get("accumulator", {}))

    @staticmethod
    def build_contribution(reading: CleanCavityReading) -> CavityContribution:
        por_dec = Decimal(str(float(reading.apparent_porosity_pct)))
        dens_dec = (Decimal("100") - por_dec) / Decimal("100")
        return CavityContribution(
            reading.key_str, reading.die_cavity, reading.shard_id,
            to_fixed(por_dec), to_fixed(reading.die_temp_c),
            to_fixed(reading.uniaxial_load_mpa), to_fixed(reading.vacuum_pa),
            to_fixed(reading.soak_min), to_fixed(dens_dec),
        )

    def reduce_readings(self, readings: Sequence[CleanCavityReading]) -> ShardAccumulator:
        ordered = sorted(readings, key=lambda r: r.canonical_key)
        sums = [0, 0, 0, 0, 0, 0]
        c_cnt: dict[str, int] = {}
        c_por: dict[str, int] = {}
        keys: set[str] = set()
        for rec in ordered:
            c = self.build_contribution(rec)
            if c.key_str in keys:
                raise ValueError(f"duplicate key in shard reduction: {c.key_str}")
            keys.add(c.key_str)
            sums[0] += c.porosity_fp
            sums[1] += c.temp_fp
            sums[2] += c.load_fp
            sums[3] += c.vacuum_fp
            sums[4] += c.soak_fp
            sums[5] += c.densify_index_fp
            c_cnt[c.die_cavity] = c_cnt.get(c.die_cavity, 0) + 1
            c_por[c.die_cavity] = c_por.get(c.die_cavity, 0) + c.porosity_fp
        return ShardAccumulator(len(ordered), sums[0], sums[1], sums[2], sums[3], sums[4], sums[5], c_cnt, c_por, frozenset(keys))

    def reduce_sharded(self, shard_buckets: dict[int, tuple[CleanCavityReading, ...]]) -> ShardAccumulator:
        merged = ShardAccumulator.empty()
        for sid in sorted(shard_buckets):
            merged = merge_accumulators(merged, self.reduce_readings(shard_buckets[sid]))
        return merged

    def absorb_readings(
        self, readings: Sequence[CleanCavityReading], next_epoch_id: int | None = None
    ) -> ShardSummary:
        self._accumulator = merge_accumulators(self._accumulator, self.reduce_readings(readings))
        if next_epoch_id is not None:
            self._epoch_id = next_epoch_id
        return self.summarize(self._accumulator)

    def apply_retraction(
        self, revoked_readings: Sequence[CleanCavityReading]
    ) -> tuple[RetractionDelta, ShardSummary]:
        acc = self._accumulator
        deltas = [0, 0, 0, 0, 0, 0]
        c_cnt, c_por = dict(acc.cavity_counts), dict(acc.cavity_porosity_fp)
        active = set(acc.active_keys)
        retracted: list[str] = []

        for rec in sorted(revoked_readings, key=lambda r: r.canonical_key):
            if rec.key_str not in active:
                raise KeyError(f"cannot retract unknown or already revoked key: {rec.key_str}")
            c = self.build_contribution(rec)
            active.remove(c.key_str)
            retracted.append(c.key_str)
            deltas[0] -= c.porosity_fp
            deltas[1] -= c.temp_fp
            deltas[2] -= c.load_fp
            deltas[3] -= c.vacuum_fp
            deltas[4] -= c.soak_fp
            deltas[5] -= c.densify_index_fp
            new_cnt = c_cnt.get(c.die_cavity, 0) - 1
            if new_cnt <= 0:
                c_cnt.pop(c.die_cavity, None)
                c_por.pop(c.die_cavity, None)
            else:
                c_cnt[c.die_cavity] = new_cnt
                c_por[c.die_cavity] = c_por.get(c.die_cavity, 0) - c.porosity_fp

        self._accumulator = ShardAccumulator(
            acc.count - len(retracted),
            acc.porosity_sum_fp + deltas[0], acc.temp_sum_fp + deltas[1],
            acc.load_sum_fp + deltas[2], acc.vacuum_sum_fp + deltas[3],
            acc.soak_sum_fp + deltas[4], acc.densify_sum_fp + deltas[5],
            c_cnt, c_por, frozenset(active),
        )
        delta = RetractionDelta(len(retracted), tuple(retracted), *deltas)
        return delta, self.summarize(self._accumulator)

    @staticmethod
    def fixed_vector_checksum(vectors: Sequence[NormalizedCavityVector]) -> int:
        return sum(
            to_fixed(coord)
            for vec in sorted(vectors, key=lambda v: v.key_str)
            for coord in vec.z_features
        )

    @staticmethod
    def summarize(acc: ShardAccumulator) -> ShardSummary:
        if acc.count == 0:
            mean_p, mean_d, cav_means = 0.0, 0.0, {}
        else:
            denom = Decimal(acc.count) * _SCALE_DEC
            mean_p = float(Decimal(acc.porosity_sum_fp) / denom)
            mean_d = float(Decimal(acc.densify_sum_fp) / denom)
            cav_means = {
                cav: float(Decimal(acc.cavity_porosity_fp[cav]) / (Decimal(cnt) * _SCALE_DEC))
                for cav, cnt in sorted(acc.cavity_counts.items())
                if cnt > 0
            }
        encoded = json.dumps(acc.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        digest = hashlib.sha256(encoded).hexdigest()
        return ShardSummary(acc.count, acc.porosity_sum_fp, mean_p, mean_d, cav_means, digest)
