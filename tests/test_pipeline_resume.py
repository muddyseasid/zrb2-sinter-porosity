"""Integration tests for pipeline-level resume reconciliation and HTTP resume routes."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from zrb2_sinter_porosity.die_press_intake import (
    PROCESS_MODE_HIGH_VACUUM_LEGACY,
    PROCESS_MODE_STANDARD,
    RawCavityReading,
)
from zrb2_sinter_porosity.http_api import SinterApiDispatcher
from zrb2_sinter_porosity.pipeline import SinterPorosityPipeline
from zrb2_sinter_porosity.resume_reconcile import ResourceBudget
from zrb2_sinter_porosity.sinter_parity_audit import generate_synthetic_readings


def _rows(n: int = 12, seed: int = 1511):
    return generate_synthetic_readings(n, seed=seed)


def _as_dict(rows, mode: str) -> list[dict]:
    return [{**asdict(r), "process_mode": mode} for r in rows]


class TestPipelineResume(unittest.TestCase):
    def test_out_of_order_resume_matches_uninterrupted_whole_furnace(self) -> None:
        rows = _rows()
        cutoff = rows[-1].event_ts_ms

        # Reference: an uninterrupted, in-order whole-furnace run.
        ref = SinterPorosityPipeline()
        try:
            for idx, chunk in enumerate([rows[:4], rows[4:8], rows[8:]], start=1):
                ref.submit_batch(f"ref-b{idx}", _as_dict(chunk, PROCESS_MODE_STANDARD), cutoff, batch_seq=idx)
            ref_state = ref.get_ledger_state()
        finally:
            ref.close()

        # Interrupted run: b1 committed before outage; b3 then b2 arrive out of order.
        pipe = SinterPorosityPipeline()
        try:
            pipe.submit_batch("run-b1", _as_dict(rows[:4], PROCESS_MODE_STANDARD), cutoff, batch_seq=1)
            receipt = pipe.resume_reconcile(
                new_batches=[
                    {"batch_key": "run-b3", "readings": _as_dict(rows[8:], PROCESS_MODE_STANDARD),
                     "cutoff_ts_ms": cutoff, "batch_seq": 3},
                    {"batch_key": "run-b2", "readings": _as_dict(rows[4:8], PROCESS_MODE_STANDARD),
                     "cutoff_ts_ms": cutoff, "batch_seq": 2},
                ]
            )
            state = pipe.get_ledger_state()
            self.assertEqual(state["porosity_sum_fp"], ref_state["porosity_sum_fp"])
            self.assertEqual(state["sum_digest"], ref_state["sum_digest"])
            self.assertEqual(state["active_record_count"], ref_state["active_record_count"])
            self.assertTrue(receipt["overlap_parity"]["match"])
            self.assertEqual(receipt["canonical_batch_count"], 3)

            # Epoch ids after the canonical rebuild must line up with batch_seq order.
            canonical = pipe._wal.list_canonical_batches()
            self.assertEqual(
                [(b["batch_key"], b["epoch_id"], b["batch_seq"]) for b in canonical],
                [("run-b1", 1, 1), ("run-b2", 2, 2), ("run-b3", 3, 3)],
            )
            self.assertEqual(state["active_epoch_id"], 3)
            # Rollback still works against the rebuilt chain.
            rb = pipe.rollback_version(target_epoch_id=1)
            self.assertEqual(rb["status"], "ROLLED_BACK")
            self.assertEqual(pipe.get_ledger_state()["active_epoch_id"], 1)
        finally:
            pipe.close()

    def test_empty_batch_does_not_advance_ledger_version(self) -> None:
        pipe = SinterPorosityPipeline()
        try:
            before = pipe.get_ledger_state()
            empty_row = RawCavityReading(
                "HP-DUMMY", "SPACER", 1, 1000, 1950.0, 30.0, 2.0, 45.0, 5.0, True
            )
            rcpt = pipe.submit_batch("empty-1", [empty_row], cutoff_ts_ms=2000, batch_seq=1)
            self.assertTrue(rcpt["empty_batch"])
            self.assertEqual(rcpt["status"], "EMPTY_BATCH_JOURNALED")
            after = pipe.get_ledger_state()
            self.assertEqual(after["active_epoch_id"], before["active_epoch_id"])
            self.assertEqual(after["active_version"], before["active_version"])
            self.assertEqual(after["generation"], before["generation"])
            self.assertEqual(after["empty_batch_count"], 1)
            self.assertEqual(after["committed_batch_count"], 0)

            # Replaying the same empty batch is idempotent and still advances nothing.
            replay = pipe.submit_batch("empty-1", [empty_row], cutoff_ts_ms=2000, batch_seq=1)
            self.assertEqual(replay["status"], "IDEMPOTENT_EMPTY_REPLAY")
            self.assertEqual(pipe.get_ledger_state()["generation"], before["generation"])

            # A real batch after the empty one still starts at epoch 1.
            rows = _rows(4)
            real = pipe.submit_batch("real-1", _as_dict(rows, PROCESS_MODE_STANDARD), rows[-1].event_ts_ms, batch_seq=2)
            self.assertEqual(real["epoch_id"], 1)
        finally:
            pipe.close()

    def test_legacy_vacuum_regime_kept_out_of_standard_weights(self) -> None:
        rows = _rows(8)
        cutoff = rows[-1].event_ts_ms
        pipe = SinterPorosityPipeline()
        try:
            standard_rows = _as_dict(rows[:4], PROCESS_MODE_STANDARD)
            pipe.submit_batch("std-b1", standard_rows, cutoff, batch_seq=1)
            std_weights_after_b1 = list(pipe.get_ledger_state()["regime_weights"][PROCESS_MODE_STANDARD])

            legacy_rows = [
                {**asdict(r), "reading_seq": r.reading_seq + 5000,
                 "process_mode": PROCESS_MODE_HIGH_VACUUM_LEGACY}
                for r in rows[4:]
            ]
            pipe.submit_batch("leg-b2", legacy_rows, cutoff, batch_seq=2)
            ledger = pipe.get_ledger_state()
            # Standard head unchanged by legacy batch; both heads are booked.
            self.assertEqual(ledger["regime_weights"][PROCESS_MODE_STANDARD], std_weights_after_b1)
            self.assertIn(PROCESS_MODE_HIGH_VACUUM_LEGACY, ledger["regime_weights"])
        finally:
            pipe.close()

    def test_budget_breach_can_reject_booking(self) -> None:
        rows = _rows(8)
        cutoff = rows[-1].event_ts_ms
        pipe = SinterPorosityPipeline()
        try:
            pipe.submit_batch("b1", _as_dict(rows[:4], PROCESS_MODE_STANDARD), cutoff, batch_seq=1)
            tiny_budget = ResourceBudget(1000, max_seconds=0.0, peak_memory_kib=0.0)
            receipt = pipe.resume_reconcile(
                new_batches=[
                    {"batch_key": "b2", "readings": _as_dict(rows[4:], PROCESS_MODE_STANDARD),
                     "cutoff_ts_ms": cutoff, "batch_seq": 2}
                ],
                resource_budget=tiny_budget,
                reject_on_budget_breach=True,
            )
            self.assertEqual(receipt["budget_status"], "BUDGET_EXCEEDED")
            self.assertEqual(receipt["status"], "REJECTED_BUDGET_BREACH")
        finally:
            pipe.close()

    def test_persistence_rehydrates_regime_heads_and_batch_seq(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "resume.sqlite3")
            rows = _rows(6)
            cutoff = rows[-1].event_ts_ms
            p1 = SinterPorosityPipeline(db_path=db)
            try:
                p1.submit_batch("p-b1", _as_dict(rows[:3], PROCESS_MODE_STANDARD), cutoff, batch_seq=1)
                p1.submit_batch(
                    "p-b2",
                    [{**asdict(r), "reading_seq": r.reading_seq + 7000,
                      "process_mode": PROCESS_MODE_HIGH_VACUUM_LEGACY} for r in rows[3:]],
                    cutoff, batch_seq=2,
                )
                expected = p1.get_ledger_state()
            finally:
                p1.close()

            p2 = SinterPorosityPipeline(db_path=db)
            try:
                rehydrated = p2.get_ledger_state()
                self.assertEqual(rehydrated["porosity_sum_fp"], expected["porosity_sum_fp"])
                self.assertEqual(rehydrated["regime_weights_fp"], expected["regime_weights_fp"])
                canonical = p2._wal.list_canonical_batches()
                self.assertEqual([b["batch_seq"] for b in canonical], [1, 2])
            finally:
                p2.close()


class TestResumeHttpRoutes(unittest.TestCase):
    def test_resume_and_budget_routes(self) -> None:
        pipe = SinterPorosityPipeline()
        try:
            disp = SinterApiDispatcher(pipe)
            rows = _rows(8)
            cutoff = rows[-1].event_ts_ms
            pipe.submit_batch("h-b1", _as_dict(rows[:4], PROCESS_MODE_STANDARD), cutoff, batch_seq=1)

            body = json.dumps({
                "new_batches": [
                    {"batch_key": "h-b2", "readings": _as_dict(rows[4:], PROCESS_MODE_STANDARD),
                     "cutoff_ts_ms": cutoff, "batch_seq": 2}
                ]
            }).encode("utf-8")
            status, res = disp.dispatch("POST", "/api/v1/sinter/resume", body)
            self.assertEqual(status, 200)
            self.assertEqual(res["canonical_batch_count"], 2)
            self.assertIn("plan", res)

            status_b, budget = disp.dispatch(
                "POST", "/api/v1/sinter/budget", json.dumps({"reference_items": 120, "batches": 3}).encode()
            )
            self.assertEqual(status_b, 200)
            self.assertEqual(budget["budget"]["reference_items"], 120)

            status_r, routes = disp.dispatch("GET", "/routes")
            self.assertEqual(status_r, 200)
            paths = {r["path"] for r in routes["routes"]}
            self.assertIn("/api/v1/sinter/resume", paths)
            self.assertIn("/api/v1/sinter/budget", paths)
        finally:
            pipe.close()


if __name__ == "__main__":
    unittest.main()
