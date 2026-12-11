"""Unit tests for die_press_intake causal cutoff, masking, and shard routing."""

from __future__ import annotations

import unittest

from zrb2_sinter_porosity.die_press_intake import (
    DiePressIntakeService,
    IntakeConfig,
    PROCESS_MODE_HIGH_VACUUM_LEGACY,
    PROCESS_MODE_STANDARD,
    RawCavityReading,
    RejectionReason,
    compute_shard_id,
)


def _make_reading(
    seq: int = 1,
    ts: int = 1_000,
    temp: float = 1950.0,
    load: float = 35.0,
    vacuum: float = 2.5,
    soak: float = 60.0,
    porosity: float = 4.2,
    dummy: bool = False,
    press: str = "HP-01",
    cavity: str = "CAV-A",
) -> RawCavityReading:
    return RawCavityReading(
        press_unit=press,
        die_cavity=cavity,
        reading_seq=seq,
        event_ts_ms=ts,
        die_temp_c=temp,
        uniaxial_load_mpa=load,
        vacuum_pa=vacuum,
        soak_min=soak,
        apparent_porosity_pct=porosity,
        is_dummy_die=dummy,
    )


class TestDiePressIntake(unittest.TestCase):
    def test_causal_cutoff_blocks_future_timestamps(self) -> None:
        svc = DiePressIntakeService()
        rows = [_make_reading(seq=1, ts=1000), _make_reading(seq=2, ts=1501)]
        res = svc.ingest_batch(rows, cutoff_ts_ms=1500)
        self.assertEqual(len(res.accepted), 1)
        self.assertEqual(res.future_blocked_count, 1)
        self.assertEqual(res.rejected[0].reason, RejectionReason.FUTURE_TIMESTAMP)

    def test_dummy_die_masking_matches_unpadded_digest(self) -> None:
        svc = DiePressIntakeService()
        clean_rows = [_make_reading(seq=1, ts=1000), _make_reading(seq=2, ts=1100)]
        padded_rows = [
            _make_reading(seq=99, ts=1050, dummy=True),
            clean_rows[1],
            clean_rows[0],
            _make_reading(seq=100, ts=1080, dummy=True),
        ]
        r_clean = svc.ingest_batch(clean_rows, cutoff_ts_ms=2000)
        r_padded = svc.ingest_batch(padded_rows, cutoff_ts_ms=2000)
        self.assertEqual(r_clean.accepted, r_padded.accepted)
        self.assertEqual(r_clean.intake_digest, r_padded.intake_digest)
        self.assertEqual(r_padded.dummy_masked_count, 2)

    def test_non_finite_and_out_of_range_rejected(self) -> None:
        svc = DiePressIntakeService()
        rows = [
            _make_reading(seq=1, temp=float("nan")),
            _make_reading(seq=2, load=float("inf")),
            _make_reading(seq=3, porosity=125.0),
            _make_reading(seq=4, press=""),
            _make_reading(seq=5),
        ]
        res = svc.ingest_batch(rows, cutoff_ts_ms=2000)
        self.assertEqual(len(res.accepted), 1)
        self.assertEqual(res.non_finite_count, 2)
        reasons = {r.reason for r in res.rejected}
        self.assertIn(RejectionReason.NON_FINITE, reasons)
        self.assertIn(RejectionReason.OUT_OF_RANGE, reasons)
        self.assertIn(RejectionReason.INVALID_IDENTITY, reasons)

    def test_duplicate_canonical_key_deduplicated_deterministically(self) -> None:
        svc = DiePressIntakeService()
        rows = [
            _make_reading(seq=7, porosity=5.1),
            _make_reading(seq=7, porosity=4.9),
            _make_reading(seq=8, porosity=4.5),
        ]
        res_a = svc.ingest_batch(rows, cutoff_ts_ms=2000)
        res_b = svc.ingest_batch(list(reversed(rows)), cutoff_ts_ms=2000)
        self.assertEqual(res_a.duplicate_count, 1)
        self.assertEqual(res_a.accepted, res_b.accepted)
        self.assertEqual(res_a.intake_digest, res_b.intake_digest)

    def test_shard_routing_is_deterministic_and_bounded(self) -> None:
        svc = DiePressIntakeService(IntakeConfig(shard_count=5))
        rows = [_make_reading(seq=i, cavity=f"CAV-{i % 3}") for i in range(1, 20)]
        res = svc.ingest_batch(rows, cutoff_ts_ms=5000)
        total_in_buckets = sum(len(v) for v in res.shard_buckets.values())
        self.assertEqual(total_in_buckets, len(res.accepted))
        for rec in res.accepted:
            expected = compute_shard_id(rec.press_unit, rec.die_cavity, rec.reading_seq, 5)
            self.assertEqual(rec.shard_id, expected)
            self.assertIn(rec, res.shard_buckets[expected])

    def test_dict_coercion_and_invalid_cutoff_error(self) -> None:
        svc = DiePressIntakeService()
        raw_dict = {
            "press_unit": "HP-02",
            "die_cavity": "CAV-B",
            "reading_seq": 3,
            "event_ts_ms": 900,
            "die_temp_c": 1965.0,
            "uniaxial_load_mpa": 36.0,
            "vacuum_pa": 3.0,
            "soak_min": 55.0,
            "apparent_porosity_pct": 3.8,
        }
        res = svc.ingest_batch([raw_dict], cutoff_ts_ms=1000)
        self.assertEqual(len(res.accepted), 1)
        with self.assertRaises(ValueError):
            svc.ingest_batch([raw_dict], cutoff_ts_ms=-1)

    def test_process_mode_defaults_and_is_validated(self) -> None:
        svc = DiePressIntakeService()
        default_row = _make_reading(seq=1)
        res = svc.ingest_batch([default_row], cutoff_ts_ms=2000)
        self.assertEqual(res.accepted[0].process_mode, PROCESS_MODE_STANDARD)

        legacy = RawCavityReading(
            **{**_make_reading(seq=2).__dict__, "process_mode": "high_vacuum_legacy"}
        )
        res_legacy = svc.ingest_batch([legacy], cutoff_ts_ms=2000)
        self.assertEqual(res_legacy.accepted[0].process_mode, PROCESS_MODE_HIGH_VACUUM_LEGACY)

        bad = RawCavityReading(**{**_make_reading(seq=3).__dict__, "process_mode": "MYSTERY_MODE"})
        res_bad = svc.ingest_batch([bad], cutoff_ts_ms=2000)
        self.assertEqual(len(res_bad.accepted), 0)
        self.assertEqual(res_bad.rejected[0].reason, RejectionReason.INVALID_PROCESS_MODE)


if __name__ == "__main__":
    unittest.main()
