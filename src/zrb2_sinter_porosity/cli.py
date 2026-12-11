"""Command-line interface for demo, benchmarking, fault replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from typing import Any

from zrb2_sinter_porosity.die_press_intake import RawCavityReading
from zrb2_sinter_porosity.http_api import SinterApiDispatcher, SinterHttpServer
from zrb2_sinter_porosity.pipeline import SinterPorosityPipeline
from zrb2_sinter_porosity.sinter_parity_audit import (
    SinterParityAuditService,
    generate_synthetic_readings,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="zrb2-sinter-porosity",
        description="ZrB2 ceramic hot-press apparent porosity batch-invariant ledger CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run end-to-end intake, retraction, and rollback demo")
    demo_p.add_argument("--db", default=":memory:", help="SQLite database path (default :memory:)")

    bench_p = sub.add_parser("bench", help="Run throughput, P95 latency, and tracemalloc benchmark")
    bench_p.add_argument("--items", type=int, default=400, help="Total telemetry readings")
    bench_p.add_argument("--batches", type=int, default=10, help="Number of micro-batches")

    sub.add_parser("fault-replay", help="Execute six-mode parity and rollback fault-replay suite")

    budget_p = sub.add_parser("budget", help="Calibrate the 1000-blank time/memory resource ceiling")
    budget_p.add_argument("--items", type=int, default=1000, help="Reference production batch size")
    budget_p.add_argument("--batches", type=int, default=10, help="Reference micro-batch count")

    resume_p = sub.add_parser("resume-demo", help="Simulate outage, out-of-order batches, and canonical resume reconciliation")
    resume_p.add_argument("--db", default=":memory:", help="SQLite database path (default :memory:)")

    serve_p = sub.add_parser("serve", help="Start standard-library threaded HTTP API server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host address")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind TCP port")
    serve_p.add_argument("--db", default=":memory:", help="SQLite WAL ledger path")
    return parser


def run_demo(db_path: str = ":memory:") -> dict[str, Any]:
    pipeline = SinterPorosityPipeline(db_path=db_path)
    try:
        readings = generate_synthetic_readings(12, seed=1511)
        cutoff_ts = readings[-1].event_ts_ms
        dummy_row = RawCavityReading(
            press_unit="HP-DUMMY",
            die_cavity="SPACER",
            reading_seq=7777,
            event_ts_ms=cutoff_ts,
            die_temp_c=1950.0,
            uniaxial_load_mpa=30.0,
            vacuum_pa=2.0,
            soak_min=45.0,
            apparent_porosity_pct=5.0,
            is_dummy_die=True,
        )
        batch1 = pipeline.submit_batch(
            batch_key="sinter-run-01",
            readings=readings[:6] + [dummy_row],
            cutoff_ts_ms=cutoff_ts,
        )
        batch2 = pipeline.submit_batch(
            batch_key="sinter-run-02",
            readings=readings[6:],
            cutoff_ts_ms=cutoff_ts,
        )
        replay = pipeline.submit_batch(
            batch_key="sinter-run-02",
            readings=readings[6:],
            cutoff_ts_ms=cutoff_ts,
        )
        retract = pipeline.retract_batch(
            batch_key="sinter-run-02",
            reading_keys=[f"{readings[6].press_unit}|{readings[6].die_cavity}|{readings[6].reading_seq}"],
            reason="post_sinter_microcrack_inspection",
        )
        rollback = pipeline.rollback_version(
            target_epoch_id=batch1["epoch_id"],
            reason="demo_restore_epoch_1",
        )
        ledger = pipeline.get_ledger_state()
        return {
            "command": "demo",
            "batch1": batch1,
            "batch2": batch2,
            "idempotent_replay_status": replay["status"],
            "retraction": retract,
            "rollback": rollback,
            "final_ledger": ledger,
        }
    finally:
        pipeline.close()


def run_bench(items: int, batches: int) -> dict[str, Any]:
    audit = SinterParityAuditService()
    report = audit.run_benchmark(items=items, batches=batches)
    return {"command": "bench", "benchmark": report.to_dict()}


def run_budget(items: int, batches: int) -> dict[str, Any]:
    pipeline = SinterPorosityPipeline()
    try:
        out = pipeline.calibrate_resource_budget(reference_items=items, batches=batches)
        return {"command": "budget", **out}
    finally:
        pipeline.close()


def _tag(rows, mode: str) -> list[dict[str, Any]]:
    return [{**asdict(r), "process_mode": mode} for r in rows]


def run_resume_demo(db_path: str = ":memory:") -> dict[str, Any]:
    """Demonstrates night-shift outage recovery with out-of-order and empty batches."""
    from zrb2_sinter_porosity.die_press_intake import (
        PROCESS_MODE_HIGH_VACUUM_LEGACY,
        PROCESS_MODE_STANDARD,
        RawCavityReading,
    )
    from zrb2_sinter_porosity.resume_reconcile import ResourceBudget

    pipeline = SinterPorosityPipeline(db_path=db_path)
    try:
        readings = generate_synthetic_readings(12, seed=1511)
        cutoff_ts = readings[-1].event_ts_ms
        # Batch 1 committed before the outage.
        first = pipeline.submit_batch(
            batch_key="night-b1",
            readings=_tag(readings[:4], PROCESS_MODE_STANDARD),
            cutoff_ts_ms=cutoff_ts,
            batch_seq=1,
        )
        # An empty mold-only batch arrives during the outage window.
        empty = pipeline.submit_batch(
            batch_key="night-empty",
            readings=[
                RawCavityReading("HP-DUMMY", "SPACER", 1, cutoff_ts, 1950.0, 30.0, 2.0, 45.0, 5.0, True)
            ],
            cutoff_ts_ms=cutoff_ts,
            batch_seq=2,
        )
        # After power restore, batches arrive out of order: b3 first, then b2,
        # including a legacy high-vacuum mold mixed into the same campaign.
        b3_rows = _tag(readings[8:], PROCESS_MODE_STANDARD)
        b2_standard = _tag(readings[4:6], PROCESS_MODE_STANDARD)
        b2_legacy = _tag(readings[6:8], PROCESS_MODE_HIGH_VACUUM_LEGACY)

        budget_out = pipeline.calibrate_resource_budget(reference_items=200, batches=4)
        budget = ResourceBudget(
            reference_items=budget_out["budget"]["reference_items"],
            max_seconds=budget_out["budget"]["max_seconds"],
            peak_memory_kib=budget_out["budget"]["peak_memory_kib"],
        )
        receipt = pipeline.resume_reconcile(
            new_batches=[
                {"batch_key": "night-b3", "readings": b3_rows, "cutoff_ts_ms": cutoff_ts, "batch_seq": 3},
                {
                    "batch_key": "night-b2",
                    "readings": b2_standard + b2_legacy,
                    "cutoff_ts_ms": cutoff_ts,
                    "batch_seq": 2,
                },
            ],
            resource_budget=budget,
        )
        return {
            "command": "resume-demo",
            "first_batch": first,
            "empty_batch": empty,
            "reconciliation": receipt,
        }
    finally:
        pipeline.close()


def run_fault_replay() -> dict[str, Any]:
    audit = SinterParityAuditService()
    report = audit.run_fault_replay()
    return {"command": "fault-replay", "fault_replay": report.to_dict()}


def run_serve(host: str, port: int, db_path: str) -> int:
    pipeline = SinterPorosityPipeline(db_path=db_path)
    dispatcher = SinterApiDispatcher(pipeline)
    server = SinterHttpServer(dispatcher, host=host, port=port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.close()
        pipeline.close()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        output = run_demo(db_path=args.db)
        print(json.dumps(output, indent=2, sort_keys=True))
        return 0

    if args.command == "bench":
        output = run_bench(items=args.items, batches=args.batches)
        print(json.dumps(output, indent=2, sort_keys=True))
        return 0

    if args.command == "budget":
        output = run_budget(items=args.items, batches=args.batches)
        print(json.dumps(output, indent=2, sort_keys=True))
        return 0

    if args.command == "resume-demo":
        output = run_resume_demo(db_path=args.db)
        print(json.dumps(output, indent=2, sort_keys=True))
        return 0

    if args.command == "fault-replay":
        output = run_fault_replay()
        print(json.dumps(output, indent=2, sort_keys=True))
        return 0 if output["fault_replay"]["all_passed"] else 1

    if args.command == "serve":
        return run_serve(host=args.host, port=args.port, db_path=args.db)

    parser.print_help(sys.stderr)
    return 2
