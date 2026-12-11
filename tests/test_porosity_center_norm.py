"""Unit tests for porosity_center_norm shift-invariant two-pass dispersion scaling."""

from __future__ import annotations

import unittest

from zrb2_sinter_porosity.die_press_intake import CleanCavityReading
from zrb2_sinter_porosity.porosity_center_norm import (
    FEATURE_NAMES,
    PorosityCenterNormService,
    merge_anchor_stats,
)


def _clean(
    seq: int,
    temp: float,
    load: float = 35.0,
    vacuum: float = 2.5,
    soak: float = 60.0,
    porosity: float = 4.5,
) -> CleanCavityReading:
    return CleanCavityReading(
        press_unit="HP-01",
        die_cavity="CAV-A",
        reading_seq=seq,
        event_ts_ms=1000 + seq,
        die_temp_c=temp,
        uniaxial_load_mpa=load,
        vacuum_pa=vacuum,
        soak_min=soak,
        apparent_porosity_pct=porosity,
        shard_id=seq % 4,
    )


class TestPorosityCenterNorm(unittest.TestCase):
    def test_large_offset_shift_invariance_prevents_cancellation(self) -> None:
        base = [
            _clean(1, 1948.1, 34.0, 2.0, 58.0),
            _clean(2, 1950.3, 35.5, 2.4, 60.0),
            _clean(3, 1952.7, 36.2, 2.9, 62.5),
            _clean(4, 1955.9, 37.1, 3.3, 64.0),
        ]
        offset = 100_000_000.0
        shifted = [
            _clean(r.reading_seq, r.die_temp_c + offset, r.uniaxial_load_mpa, r.vacuum_pa, r.soak_min)
            for r in base
        ]
        svc_a = PorosityCenterNormService()
        svc_b = PorosityCenterNormService()
        out_a = svc_a.absorb_readings(base)
        out_b = svc_b.absorb_readings(shifted)
        self.assertAlmostEqual(out_a.stds["die_temp_c"], out_b.stds["die_temp_c"], places=12)
        for va, vb in zip(out_a.vectors, out_b.vectors):
            self.assertAlmostEqual(va.z_features[0], vb.z_features[0], places=12)

    def test_micro_batch_merge_equals_full_batch_and_shuffled(self) -> None:
        rows = [
            _clean(1, 1940.0, 32.0, 1.5, 50.0),
            _clean(2, 1947.5, 34.0, 2.2, 55.0),
            _clean(3, 1953.2, 36.5, 3.1, 63.0),
            _clean(4, 1961.8, 38.0, 3.8, 70.0),
            _clean(5, 1958.4, 37.2, 2.7, 66.0),
        ]
        full_svc = PorosityCenterNormService()
        full_out = full_svc.absorb_readings(rows)

        micro_svc = PorosityCenterNormService()
        for rec in reversed(rows):
            micro_svc.absorb_readings([rec])
        micro_out = micro_svc.transform_readings(rows)

        self.assertEqual(full_out.means, micro_out.means)
        self.assertEqual(full_out.stds, micro_out.stds)
        self.assertEqual(full_out.vectors, micro_out.vectors)

    def test_zero_variance_feature_outputs_safe_zero_z_score(self) -> None:
        rows = [_clean(i, 1950.0, 35.0, 2.5, 60.0) for i in range(1, 5)]
        svc = PorosityCenterNormService()
        out = svc.absorb_readings(rows)
        self.assertEqual(set(out.zero_variance_features), set(FEATURE_NAMES))
        for vec in out.vectors:
            self.assertEqual(vec.z_features, (0.0, 0.0, 0.0, 0.0))

    def test_empty_cavity_batch_returns_safe_defaults(self) -> None:
        svc = PorosityCenterNormService()
        out = svc.absorb_readings([])
        self.assertTrue(out.is_empty)
        self.assertEqual(out.count, 0)
        self.assertEqual(out.vectors, ())
        for name in FEATURE_NAMES:
            self.assertEqual(out.means[name], 0.0)
            self.assertEqual(out.stds[name], 1.0)

    def test_retraction_recovers_exact_pre_batch_moments(self) -> None:
        batch_a = [_clean(1, 1942.0, 33.0, 1.8, 52.0), _clean(2, 1954.0, 36.0, 2.6, 61.0)]
        batch_b = [_clean(3, 1970.0, 40.0, 4.1, 75.0), _clean(4, 1935.0, 31.0, 1.2, 48.0)]
        ref_svc = PorosityCenterNormService()
        ref_svc.absorb_readings(batch_a)
        ref_means, ref_stds, _ = ref_svc.current_moments()

        svc = PorosityCenterNormService()
        svc.absorb_readings(batch_a)
        svc.absorb_readings(batch_b)
        svc.retract_readings(batch_b)
        got_means, got_stds, _ = svc.current_moments()
        for name in FEATURE_NAMES:
            self.assertAlmostEqual(ref_means[name], got_means[name], places=12)
            self.assertAlmostEqual(ref_stds[name], got_stds[name], places=12)

    def test_snapshot_roundtrip_and_associative_merge_helper(self) -> None:
        rows = [_clean(1, 1945.0), _clean(2, 1955.0), _clean(3, 1965.0)]
        svc = PorosityCenterNormService()
        svc.absorb_readings(rows[:2], next_epoch_id=2)
        state = svc.export_state_dict()
        svc.absorb_readings(rows[2:], next_epoch_id=3)
        svc.restore_state_dict(state)
        self.assertEqual(svc.epoch_id, 2)
        self.assertEqual(svc.current_moments()[0]["die_temp_c"], 1950.0)

        s1 = svc.compute_batch_stats(rows[:1])["die_temp_c"]
        s2 = svc.compute_batch_stats(rows[1:2])["die_temp_c"]
        s3 = svc.compute_batch_stats(rows[2:])["die_temp_c"]
        left_assoc = merge_anchor_stats(merge_anchor_stats(s1, s2), s3)
        right_assoc = merge_anchor_stats(s1, merge_anchor_stats(s2, s3))
        self.assertEqual(left_assoc, right_assoc)


if __name__ == "__main__":
    unittest.main()
