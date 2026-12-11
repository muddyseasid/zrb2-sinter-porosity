"""Unit tests for HTTP API dispatcher, ephemeral-port HTTP server, pipeline, and CLI."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

from zrb2_sinter_porosity.cli import main as cli_main
from zrb2_sinter_porosity.http_api import SinterApiDispatcher, SinterHttpServer
from zrb2_sinter_porosity.pipeline import SinterPorosityPipeline
from zrb2_sinter_porosity.sinter_parity_audit import generate_synthetic_readings


def _readings_json(count: int, seed: int = 1511) -> tuple[list[dict], int]:
    rows = generate_synthetic_readings(count, seed=seed)
    payload = [
        {
            "press_unit": r.press_unit,
            "die_cavity": r.die_cavity,
            "reading_seq": r.reading_seq,
            "event_ts_ms": r.event_ts_ms,
            "die_temp_c": r.die_temp_c,
            "uniaxial_load_mpa": r.uniaxial_load_mpa,
            "vacuum_pa": r.vacuum_pa,
            "soak_min": r.soak_min,
            "apparent_porosity_pct": r.apparent_porosity_pct,
            "is_dummy_die": r.is_dummy_die,
        }
        for r in rows
    ]
    return payload, rows[-1].event_ts_ms


class TestApiAndCli(unittest.TestCase):
    def test_dispatcher_health_routes_and_not_found(self) -> None:
        pipe = SinterPorosityPipeline()
        try:
            disp = SinterApiDispatcher(pipe)
            s_health, b_health = disp.dispatch("GET", "/healthz")
            self.assertEqual(s_health, 200)
            self.assertEqual(b_health["status"], "ok")

            s_routes, b_routes = disp.dispatch("GET", "/routes")
            self.assertEqual(s_routes, 200)
            self.assertGreaterEqual(len(b_routes["routes"]), 6)

            s_404, _ = disp.dispatch("GET", "/unknown")
            self.assertEqual(s_404, 404)
        finally:
            pipe.close()

    def test_dispatcher_submit_ledger_conflict_and_rollback(self) -> None:
        pipe = SinterPorosityPipeline()
        try:
            disp = SinterApiDispatcher(pipe)
            rows, cutoff = _readings_json(8)
            body1 = json.dumps(
                {"batch_key": "api-b1", "cutoff_ts_ms": cutoff, "readings": rows[:4]}
            ).encode("utf-8")
            st1, res1 = disp.dispatch("POST", "/api/v1/sinter/batches", body1)
            self.assertEqual(st1, 200)
            self.assertEqual(res1["status"], "COMMITTED")

            body_conflict = json.dumps(
                {"batch_key": "api-b1", "cutoff_ts_ms": cutoff, "readings": rows[4:]}
            ).encode("utf-8")
            st_conf, _ = disp.dispatch("POST", "/api/v1/sinter/batches", body_conflict)
            self.assertEqual(st_conf, 409)

            body2 = json.dumps(
                {"batch_key": "api-b2", "cutoff_ts_ms": cutoff, "readings": rows[4:]}
            ).encode("utf-8")
            st2, _ = disp.dispatch("POST", "/api/v1/sinter/batches", body2)
            self.assertEqual(st2, 200)

            rb_body = json.dumps({"target_epoch_id": res1["epoch_id"], "reason": "test"}).encode("utf-8")
            st_rb, res_rb = disp.dispatch("POST", "/api/v1/sinter/rollback", rb_body)
            self.assertEqual(st_rb, 200)
            self.assertEqual(res_rb["status"], "ROLLED_BACK")
            self.assertTrue(res_rb["staged_gradients_purged"])

            st_led, led = disp.dispatch("GET", "/api/v1/sinter/ledger")
            self.assertEqual(st_led, 200)
            self.assertEqual(led["active_epoch_id"], res1["epoch_id"])
            self.assertEqual(led["porosity_sum_fp"], res1["porosity_sum_fp"])
        finally:
            pipe.close()

    def test_dispatcher_parity_endpoint_and_bad_requests(self) -> None:
        pipe = SinterPorosityPipeline()
        try:
            disp = SinterApiDispatcher(pipe)
            st_p, res_p = disp.dispatch("POST", "/api/v1/sinter/parity", b"{}")
            self.assertEqual(st_p, 200)
            self.assertTrue(res_p["all_equal"])

            st_bad, _ = disp.dispatch("POST", "/api/v1/sinter/batches", b"not-json")
            self.assertEqual(st_bad, 400)
        finally:
            pipe.close()

    def test_ephemeral_port_http_server_smoke(self) -> None:
        pipe = SinterPorosityPipeline()
        disp = SinterApiDispatcher(pipe)
        server = SinterHttpServer(disp, host="127.0.0.1", port=0)
        server.start_background()
        try:
            url = f"http://127.0.0.1:{server.server_port}/healthz"
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["service"], "zrb2_sinter_porosity")
        finally:
            server.close()
            pipe.close()

    def test_pipeline_persistence_rehydration_across_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "sinter.sqlite3")
            rows, cutoff = _readings_json(6)
            p1 = SinterPorosityPipeline(db_path=db_path)
            try:
                rcpt = p1.submit_batch("persist-1", rows, cutoff_ts_ms=cutoff)
                expected_sum = rcpt["porosity_sum_fp"]
            finally:
                p1.close()

            p2 = SinterPorosityPipeline(db_path=db_path)
            try:
                state = p2.get_ledger_state()
                self.assertEqual(state["active_epoch_id"], 1)
                self.assertEqual(state["porosity_sum_fp"], expected_sum)
            finally:
                p2.close()

    def test_cli_demo_bench_and_fault_replay(self) -> None:
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo"])
        self.assertEqual(rc_demo, 0)
        demo_out = json.loads(buf_demo.getvalue())
        self.assertEqual(demo_out["idempotent_replay_status"], "IDEMPOTENT_REPLAY")
        self.assertEqual(demo_out["rollback"]["status"], "ROLLED_BACK")

        buf_bench = io.StringIO()
        with redirect_stdout(buf_bench):
            rc_bench = cli_main(["bench", "--items", "60", "--batches", "3"])
        self.assertEqual(rc_bench, 0)
        bench_out = json.loads(buf_bench.getvalue())
        self.assertEqual(bench_out["benchmark"]["items"], 60)

        buf_fr = io.StringIO()
        with redirect_stdout(buf_fr):
            rc_fr = cli_main(["fault-replay"])
        self.assertEqual(rc_fr, 0)
        fr_out = json.loads(buf_fr.getvalue())
        self.assertTrue(fr_out["fault_replay"]["all_passed"])


if __name__ == "__main__":
    unittest.main()
