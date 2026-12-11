"""Intake validation, causal cutoff enforcement, and canonical shard routing."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Sequence
from typing import Any

from zrb2_sinter_porosity.die_press_intake.contracts import (
    VALID_PROCESS_MODES,
    CleanCavityReading,
    IntakeBatchResult,
    IntakeConfig,
    RawCavityReading,
    RejectedReading,
    RejectionReason,
    normalize_process_mode,
)


def canonical_reading_key(press_unit: str, die_cavity: str, reading_seq: int) -> str:
    return f"{press_unit.strip()}|{die_cavity.strip()}|{int(reading_seq)}"


def compute_shard_id(press_unit: str, die_cavity: str, reading_seq: int, shard_count: int) -> int:
    if shard_count < 1:
        raise ValueError("shard_count must be >= 1")
    token = canonical_reading_key(press_unit, die_cavity, reading_seq).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(token, digest_size=8).digest(), "big") % shard_count


class DiePressIntakeService:
    """Validates raw ZrB2 die-cavity telemetry into canonical shard-routed records."""

    def __init__(self, config: IntakeConfig | None = None) -> None:
        self._config = config or IntakeConfig()

    @property
    def config(self) -> IntakeConfig:
        return self._config

    def coerce_readings(
        self, raw_items: Iterable[RawCavityReading | dict[str, Any]]
    ) -> list[RawCavityReading]:
        coerced: list[RawCavityReading] = []
        for item in raw_items:
            if isinstance(item, RawCavityReading):
                coerced.append(item)
            elif isinstance(item, dict):
                coerced.append(RawCavityReading.from_mapping(item))
            else:
                raise TypeError(f"Unsupported reading item type: {type(item).__name__}")
        return coerced

    def ingest_batch(
        self,
        raw_items: Iterable[RawCavityReading | dict[str, Any]],
        cutoff_ts_ms: int,
    ) -> IntakeBatchResult:
        if cutoff_ts_ms < 0:
            raise ValueError("cutoff_ts_ms must be non-negative")
        candidates: list[CleanCavityReading] = []
        rejected: list[RejectedReading] = []
        counts = {RejectionReason.DUMMY_MASKED: 0, RejectionReason.FUTURE_TIMESTAMP: 0, RejectionReason.NON_FINITE: 0}

        for item in self.coerce_readings(raw_items):
            reason, detail = self._validate_reading(item, cutoff_ts_ms)
            if reason is not None:
                if reason in counts:
                    counts[reason] += 1
                rejected.append(
                    RejectedReading(item.press_unit, item.die_cavity, item.reading_seq, item.event_ts_ms, reason, detail)
                )
                continue
            press, cavity = item.press_unit.strip(), item.die_cavity.strip()
            shard_id = compute_shard_id(press, cavity, item.reading_seq, self._config.shard_count)
            candidates.append(
                CleanCavityReading(
                    press, cavity, item.reading_seq, item.event_ts_ms,
                    float(item.die_temp_c), float(item.uniaxial_load_mpa),
                    float(item.vacuum_pa), float(item.soak_min),
                    float(item.apparent_porosity_pct), shard_id,
                    normalize_process_mode(item.process_mode),
                )
            )

        candidates.sort(key=self._sort_key_with_payload)
        accepted: list[CleanCavityReading] = []
        seen_keys: set[tuple[str, str, int]] = set()
        duplicate_count = 0
        for rec in candidates:
            if rec.canonical_key in seen_keys:
                duplicate_count += 1
                rejected.append(
                    RejectedReading(
                        rec.press_unit, rec.die_cavity, rec.reading_seq, rec.event_ts_ms,
                        RejectionReason.DUPLICATE_KEY, f"duplicate canonical key {rec.key_str}",
                    )
                )
                continue
            seen_keys.add(rec.canonical_key)
            accepted.append(rec)

        shard_lists: dict[int, list[CleanCavityReading]] = {sid: [] for sid in range(self._config.shard_count)}
        for rec in accepted:
            shard_lists[rec.shard_id].append(rec)
        shard_buckets = {sid: tuple(rows) for sid, rows in shard_lists.items()}
        rejected_sorted = tuple(
            sorted(rejected, key=lambda r: (r.press_unit, r.die_cavity, r.reading_seq, r.reason.value, r.detail))
        )
        accepted_tuple = tuple(accepted)
        return IntakeBatchResult(
            cutoff_ts_ms=cutoff_ts_ms,
            accepted=accepted_tuple,
            shard_buckets=shard_buckets,
            rejected=rejected_sorted,
            dummy_masked_count=counts[RejectionReason.DUMMY_MASKED],
            future_blocked_count=counts[RejectionReason.FUTURE_TIMESTAMP],
            non_finite_count=counts[RejectionReason.NON_FINITE],
            duplicate_count=duplicate_count,
            intake_digest=self._compute_intake_digest(accepted_tuple),
        )

    def _validate_reading(self, item: RawCavityReading, cutoff_ts_ms: int) -> tuple[RejectionReason | None, str]:
        if item.is_dummy_die:
            return RejectionReason.DUMMY_MASKED, "graphite spacer dummy die masked"
        if not item.press_unit.strip() or not item.die_cavity.strip() or item.reading_seq < 0:
            return RejectionReason.INVALID_IDENTITY, "empty press/cavity identity or negative seq"
        mode = normalize_process_mode(item.process_mode)
        if mode not in VALID_PROCESS_MODES:
            return RejectionReason.INVALID_PROCESS_MODE, f"unknown process_mode '{mode}'"
        if item.event_ts_ms < 0:
            return RejectionReason.OUT_OF_RANGE, "negative event timestamp"
        if item.event_ts_ms > cutoff_ts_ms:
            return RejectionReason.FUTURE_TIMESTAMP, f"event_ts_ms {item.event_ts_ms} exceeds {cutoff_ts_ms}"

        cfg = self._config
        checks = (
            ("die_temp_c", item.die_temp_c, cfg.min_temp_c, cfg.max_temp_c),
            ("uniaxial_load_mpa", item.uniaxial_load_mpa, cfg.min_load_mpa, cfg.max_load_mpa),
            ("vacuum_pa", item.vacuum_pa, cfg.min_vacuum_pa, cfg.max_vacuum_pa),
            ("soak_min", item.soak_min, cfg.min_soak_min, cfg.max_soak_min),
            ("apparent_porosity_pct", item.apparent_porosity_pct, cfg.min_porosity_pct, cfg.max_porosity_pct),
        )
        for name, val, lo, hi in checks:
            if not math.isfinite(val):
                return RejectionReason.NON_FINITE, f"{name} is non-finite"
            if val < lo or val > hi:
                return RejectionReason.OUT_OF_RANGE, f"{name}={val} outside [{lo}, {hi}]"
        return None, ""

    @staticmethod
    def _sort_key_with_payload(rec: CleanCavityReading) -> tuple[Any, ...]:
        return (
            rec.press_unit, rec.die_cavity, rec.reading_seq, rec.event_ts_ms,
            rec.die_temp_c, rec.uniaxial_load_mpa, rec.vacuum_pa, rec.soak_min, rec.apparent_porosity_pct,
        )

    @staticmethod
    def _compute_intake_digest(accepted: Sequence[CleanCavityReading]) -> str:
        encoded = json.dumps([r.to_dict() for r in accepted], sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()
