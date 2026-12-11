"""Unit tests for boride_shard_sum fixed-point 10^10 associative reducer."""

from __future__ import annotations

import random
import unittest

from zrb2_sinter_porosity.boride_shard_sum import (
    FIXED_SCALE,
    BorideShardSumService,
    from_fixed,
    merge_accumulators,
    to_fixed,
)
from zrb2_sinter_porosity.die_press_intake import CleanCavityReading


def _clean(seq: int, cavity: str, porosity: float, shard: int) -> CleanCavityReading:
    return CleanCavityReading(
        press_unit="HP-01",
        die_cavity=cavity,
        reading_seq=seq,
        event_ts_ms=2000 + seq,
        die_temp_c=1950.0 + seq * 0.3,
        uniaxial_load_mpa=35.0 + seq * 0.1,
        vacuum_pa=2.5 + seq * 0.05,
        soak_min=60.0 + seq * 0.5,
        apparent_porosity_pct=porosity,
        shard_id=shard,
    )


class TestBorideShardSum(unittest.TestCase):
    def test_fixed_point_scale_roundtrip(self) -> None:
        self.assertEqual(FIXED_SCALE, 10_000_000_000)
        scaled = to_fixed(4.1234567891)
        self.assertEqual(scaled, 41_234_567_891)
        self.assertAlmostEqual(from_fixed(scaled), 4.1234567891, places=10)

    def test_single_micro_full_shuffled_sharded_exact_equality(self) -> None:
        rows = [
            _clean(i, f"CAV-{chr(65 + (i % 3))}", round(3.1 + (i * 0.37) % 4.5, 4), i % 4)
            for i in range(1, 13)
        ]
        svc_full = BorideShardSumService()
        full_sum = svc_full.absorb_readings(rows)

        svc_single = BorideShardSumService()
        for r in rows:
            single_sum = svc_single.absorb_readings([r])

        shuffled = list(rows)
        random.Random(99).shuffle(shuffled)
        svc_shuf = BorideShardSumService()
        for idx in range(0, len(shuffled), 3):
            shuf_sum = svc_shuf.absorb_readings(shuffled[idx : idx + 3])

        buckets: dict[int, tuple[CleanCavityReading, ...]] = {}
        for sid in range(4):
            buckets[sid] = tuple(r for r in rows if r.shard_id == sid)
        sharded_acc = svc_full.reduce_sharded(buckets)
        sharded_sum = svc_full.summarize(sharded_acc)

        self.assertEqual(full_sum.porosity_sum_fp, single_sum.porosity_sum_fp)
        self.assertEqual(full_sum.porosity_sum_fp, shuf_sum.porosity_sum_fp)
        self.assertEqual(full_sum.porosity_sum_fp, sharded_sum.porosity_sum_fp)
        self.assertEqual(full_sum.summary_digest, single_sum.summary_digest)
        self.assertEqual(full_sum.summary_digest, shuf_sum.summary_digest)
        self.assertEqual(full_sum.summary_digest, sharded_sum.summary_digest)

    def test_late_die_retraction_is_exact_integer_inverse(self) -> None:
        batch_a = [_clean(1, "CAV-A", 4.15, 0), _clean(2, "CAV-B", 5.25, 1)]
        batch_b = [_clean(3, "CAV-C", 6.35, 2), _clean(4, "CAV-A", 4.85, 0)]

        ref = BorideShardSumService()
        ref_sum = ref.absorb_readings(batch_a)

        svc = BorideShardSumService()
        svc.absorb_readings(batch_a)
        svc.absorb_readings(batch_b)
        delta, after_sum = svc.apply_retraction(batch_b)

        self.assertEqual(delta.retracted_count, 2)
        self.assertLess(delta.porosity_delta_fp, 0)
        self.assertEqual(after_sum.porosity_sum_fp, ref_sum.porosity_sum_fp)
        self.assertEqual(after_sum.summary_digest, ref_sum.summary_digest)
        self.assertNotIn("CAV-C", after_sum.cavity_mean_porosity)

    def test_double_retraction_raises_key_error(self) -> None:
        row = _clean(1, "CAV-A", 4.5, 0)
        svc = BorideShardSumService()
        svc.absorb_readings([row])
        svc.apply_retraction([row])
        with self.assertRaises(KeyError):
            svc.apply_retraction([row])

    def test_overlapping_merge_keys_rejected(self) -> None:
        row = _clean(1, "CAV-A", 4.5, 0)
        svc = BorideShardSumService()
        acc1 = svc.reduce_readings([row])
        acc2 = svc.reduce_readings([row])
        with self.assertRaises(ValueError):
            merge_accumulators(acc1, acc2)

    def test_empty_accumulator_and_snapshot_restore(self) -> None:
        svc = BorideShardSumService()
        empty_sum = svc.summarize(svc.accumulator)
        self.assertEqual(empty_sum.count, 0)
        self.assertEqual(empty_sum.mean_porosity_pct, 0.0)

        svc.absorb_readings([_clean(1, "CAV-A", 4.2, 0)], next_epoch_id=1)
        ckpt = svc.export_state_dict()
        svc.absorb_readings([_clean(2, "CAV-B", 7.8, 1)], next_epoch_id=2)
        svc.restore_state_dict(ckpt)
        self.assertEqual(svc.epoch_id, 1)
        self.assertEqual(svc.accumulator.count, 1)
        self.assertEqual(svc.accumulator.porosity_sum_fp, to_fixed(4.2))


if __name__ == "__main__":
    unittest.main()
