"""Unit tests for hotpress_wal_store SQLite WAL concurrency, idempotency, and rollback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from zrb2_sinter_porosity.hotpress_wal_store import (
    BatchKeyConflictError,
    ConcurrencyConflictError,
    EpochNotFoundError,
    HotPressWalStore,
    WalStoreConfig,
)


class TestHotPressWalStore(unittest.TestCase):
    def test_wal_journal_mode_enabled_on_file_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = str(Path(tmp) / "hotpress.sqlite3")
            store = HotPressWalStore(WalStoreConfig(db_path=db_file))
            try:
                store.ensure_genesis_epoch({"stage": "genesis"})
                snap = store.snapshot()
                self.assertEqual(snap.journal_mode, "wal")
                self.assertEqual(snap.active_epoch_id, 0)
            finally:
                store.close()

    def test_idempotent_batch_key_replay_and_payload_conflict(self) -> None:
        store = HotPressWalStore()
        try:
            store.ensure_genesis_epoch({"k": 0})
            r1 = store.commit_batch_epoch(
                batch_key="b-101",
                payload_digest="sha-aaa",
                record_count=4,
                sum_digest="sum-1",
                payload_record={"rows": [1, 2, 3, 4]},
                epoch_state={"k": 1},
            )
            self.assertEqual(r1.status, "COMMITTED")

            r2 = store.commit_batch_epoch(
                batch_key="b-101",
                payload_digest="sha-aaa",
                record_count=4,
                sum_digest="sum-1",
                payload_record={"rows": [1, 2, 3, 4]},
                epoch_state={"k": 1},
            )
            self.assertEqual(r2.status, "IDEMPOTENT_REPLAY")
            self.assertEqual(store.snapshot().committed_batch_count, 1)

            with self.assertRaises(BatchKeyConflictError):
                store.commit_batch_epoch(
                    batch_key="b-101",
                    payload_digest="sha-bbb",
                    record_count=4,
                    sum_digest="sum-2",
                    payload_record={"rows": [9]},
                    epoch_state={"k": 2},
                )
        finally:
            store.close()

    def test_optimistic_generation_concurrency_conflict(self) -> None:
        store = HotPressWalStore()
        try:
            store.ensure_genesis_epoch({"v": 0})
            store.commit_batch_epoch(
                batch_key="b-1",
                payload_digest="p1",
                record_count=2,
                sum_digest="s1",
                payload_record={},
                epoch_state={"v": 1},
                expected_generation=0,
            )
            with self.assertRaises(ConcurrencyConflictError):
                store.commit_batch_epoch(
                    batch_key="b-2",
                    payload_digest="p2",
                    record_count=2,
                    sum_digest="s2",
                    payload_record={},
                    epoch_state={"v": 2},
                    expected_generation=0,
                )
        finally:
            store.close()

    def test_late_revocation_is_idempotent_per_reading_key(self) -> None:
        store = HotPressWalStore()
        try:
            store.ensure_genesis_epoch({"sum": 0})
            store.commit_batch_epoch(
                batch_key="b-rev",
                payload_digest="p-rev",
                record_count=3,
                sum_digest="s-rev",
                payload_record={"keys": ["k1", "k2"]},
                epoch_state={"sum": 100},
            )
            rev1 = store.record_revocation(
                batch_key="b-rev",
                reading_keys=["k1"],
                reason="crack",
                delta_payload={"delta": -40},
                updated_epoch_state={"sum": 60},
            )
            self.assertEqual(rev1.status, "REVOKED")
            self.assertEqual(rev1.newly_revoked_keys, ("k1",))

            rev2 = store.record_revocation(
                batch_key="b-rev",
                reading_keys=["k1"],
                reason="crack",
                delta_payload={"delta": -40},
                updated_epoch_state={"sum": 60},
            )
            self.assertEqual(rev2.status, "IDEMPOTENT_REVOCATION")
            self.assertEqual(store.snapshot().revoked_die_count, 1)
        finally:
            store.close()

    def test_rollback_marks_later_epochs_and_restores_checkpoint(self) -> None:
        store = HotPressWalStore()
        try:
            store.ensure_genesis_epoch({"tag": "ep0"})
            store.commit_batch_epoch(
                batch_key="b1",
                payload_digest="p1",
                record_count=2,
                sum_digest="s1",
                payload_record={},
                epoch_state={"tag": "ep1"},
            )
            store.commit_batch_epoch(
                batch_key="b2",
                payload_digest="p2",
                record_count=2,
                sum_digest="s2",
                payload_record={},
                epoch_state={"tag": "ep2"},
            )
            rb = store.rollback_to_epoch(target_epoch_id=1, reason="drift_halt")
            self.assertEqual(rb.target_epoch_id, 1)
            self.assertEqual(rb.rolled_back_epochs, (2,))
            self.assertEqual(rb.rolled_back_batches, ("b2",))
            self.assertEqual(rb.checkpoint.state, {"tag": "ep1"})
            snap = store.snapshot()
            self.assertEqual(snap.active_epoch_id, 1)
            self.assertEqual(snap.committed_batch_count, 1)
        finally:
            store.close()

    def test_rollback_to_missing_epoch_raises_not_found(self) -> None:
        store = HotPressWalStore()
        try:
            store.ensure_genesis_epoch({})
            with self.assertRaises(EpochNotFoundError):
                store.rollback_to_epoch(target_epoch_id=99)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
