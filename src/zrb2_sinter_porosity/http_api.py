"""Standard-library HTTP API dispatcher and threaded server for ZrB2 sintering ledger."""

from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from zrb2_sinter_porosity.densify_grad_sched import EpochFenceError
from zrb2_sinter_porosity.hotpress_wal_store import (
    BatchKeyConflictError,
    ConcurrencyConflictError,
    EpochNotFoundError,
)
from zrb2_sinter_porosity.microcrack_gate import VersionFenceError
from zrb2_sinter_porosity.pipeline import SinterPorosityPipeline

ROUTE_MANIFEST: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and active epoch check"},
    {"method": "GET", "path": "/routes", "summary": "API route manifest"},
    {"method": "POST", "path": "/api/v1/sinter/batches", "summary": "Submit hot-press telemetry batch"},
    {"method": "GET", "path": "/api/v1/sinter/ledger", "summary": "Inspect ledger and model checkpoint"},
    {"method": "POST", "path": "/api/v1/sinter/rollback", "summary": "Roll back to target epoch"},
    {"method": "POST", "path": "/api/v1/sinter/parity", "summary": "Run six-mode parity audit"},
    {"method": "POST", "path": "/api/v1/sinter/resume", "summary": "Resume interrupted run and reconcile canonical whole-furnace account"},
    {"method": "POST", "path": "/api/v1/sinter/budget", "summary": "Calibrate the 1000-blank time/memory resource ceiling"},
)


class SinterApiDispatcher:
    """In-process JSON HTTP request dispatcher testable without network sockets."""

    def __init__(self, pipeline: SinterPorosityPipeline) -> None:
        self._pipeline = pipeline

    @property
    def pipeline(self) -> SinterPorosityPipeline:
        return self._pipeline

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        verb = method.upper()
        path = urlparse(raw_path).path.rstrip("/") or "/"
        try:
            if verb == "GET" and path == "/healthz":
                state = self._pipeline.get_ledger_state()
                return HTTPStatus.OK.value, {
                    "status": "ok",
                    "service": "zrb2_sinter_porosity",
                    "active_epoch_id": state["active_epoch_id"],
                    "active_version": state["active_version"],
                }

            if verb == "GET" and path == "/routes":
                return HTTPStatus.OK.value, {"routes": list(ROUTE_MANIFEST)}

            if verb == "GET" and path == "/api/v1/sinter/ledger":
                return HTTPStatus.OK.value, self._pipeline.get_ledger_state()

            if verb == "POST" and path == "/api/v1/sinter/batches":
                payload = self._decode_json(body_bytes)
                batch_key = str(payload.get("batch_key", "")).strip()
                readings = payload.get("readings")
                if not batch_key or not isinstance(readings, list):
                    return HTTPStatus.BAD_REQUEST.value, {
                        "error": "batch_key (str) and readings (list) are required"
                    }
                if "cutoff_ts_ms" not in payload:
                    return HTTPStatus.BAD_REQUEST.value, {"error": "cutoff_ts_ms is required"}
                cutoff_ts_ms = int(payload["cutoff_ts_ms"])
                expected_gen = payload.get("expected_generation")
                commit_step = bool(payload.get("commit_step", True))
                batch_seq = payload.get("batch_seq")
                result = self._pipeline.submit_batch(
                    batch_key=batch_key,
                    readings=readings,
                    cutoff_ts_ms=cutoff_ts_ms,
                    expected_generation=int(expected_gen) if expected_gen is not None else None,
                    commit_step=commit_step,
                    batch_seq=int(batch_seq) if batch_seq is not None else None,
                )
                return HTTPStatus.OK.value, result

            if verb == "POST" and path == "/api/v1/sinter/rollback":
                payload = self._decode_json(body_bytes)
                if "target_epoch_id" not in payload:
                    return HTTPStatus.BAD_REQUEST.value, {"error": "target_epoch_id is required"}
                target_epoch = int(payload["target_epoch_id"])
                reason = str(payload.get("reason", "api_rollback"))
                expected_gen = payload.get("expected_generation")
                result = self._pipeline.rollback_version(
                    target_epoch_id=target_epoch,
                    reason=reason,
                    expected_generation=int(expected_gen) if expected_gen is not None else None,
                )
                return HTTPStatus.OK.value, result

            if verb == "POST" and path == "/api/v1/sinter/parity":
                payload = self._decode_json(body_bytes) if body_bytes.strip() else {}
                readings = payload.get("readings")
                cutoff = payload.get("cutoff_ts_ms")
                result = self._pipeline.run_parity_audit(
                    readings=readings,
                    cutoff_ts_ms=int(cutoff) if cutoff is not None else None,
                )
                return HTTPStatus.OK.value, result

            if verb == "POST" and path == "/api/v1/sinter/resume":
                payload = self._decode_json(body_bytes) if body_bytes.strip() else {}
                new_batches = payload.get("new_batches") or []
                if not isinstance(new_batches, list):
                    return HTTPStatus.BAD_REQUEST.value, {"error": "new_batches must be a list"}
                budget_payload = payload.get("resource_budget")
                resource_budget = None
                if isinstance(budget_payload, dict):
                    from zrb2_sinter_porosity.resume_reconcile import ResourceBudget
                    resource_budget = ResourceBudget(
                        reference_items=int(budget_payload.get("reference_items", 1000)),
                        max_seconds=float(budget_payload["max_seconds"]),
                        peak_memory_kib=float(budget_payload["peak_memory_kib"]),
                        safety_factor=float(budget_payload.get("safety_factor", 1.0)),
                    )
                result = self._pipeline.resume_reconcile(
                    new_batches=new_batches,
                    resource_budget=resource_budget,
                    reject_on_budget_breach=bool(payload.get("reject_on_budget_breach", False)),
                )
                return HTTPStatus.OK.value, result

            if verb == "POST" and path == "/api/v1/sinter/budget":
                payload = self._decode_json(body_bytes) if body_bytes.strip() else {}
                result = self._pipeline.calibrate_resource_budget(
                    reference_items=int(payload.get("reference_items", 1000)),
                    batches=int(payload.get("batches", 10)),
                )
                return HTTPStatus.OK.value, result

            return HTTPStatus.NOT_FOUND.value, {"error": f"route not found: {verb} {path}"}
        except (BatchKeyConflictError, ConcurrencyConflictError, EpochFenceError, VersionFenceError) as exc:
            return HTTPStatus.CONFLICT.value, {"error": str(exc)}
        except EpochNotFoundError as exc:
            return HTTPStatus.NOT_FOUND.value, {"error": str(exc)}
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
            return HTTPStatus.BAD_REQUEST.value, {"error": str(exc)}

    @staticmethod
    def _decode_json(body_bytes: bytes) -> dict[str, Any]:
        if not body_bytes.strip():
            raise ValueError("request body must be valid JSON object")
        parsed = json.loads(body_bytes.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON request body must be an object")
        return parsed


class SinterHttpServer:
    """Thin ThreadingHTTPServer wrapper serving SinterApiDispatcher over TCP."""

    def __init__(
        self,
        dispatcher: SinterApiDispatcher,
        host: str = "0.0.0.0",
        port: int = 8000,
    ) -> None:
        self._dispatcher = dispatcher
        handler_cls = self._build_handler(dispatcher)
        self._httpd = ThreadingHTTPServer((host, port), handler_cls)
        self._thread: threading.Thread | None = None

    @property
    def server_port(self) -> int:
        return int(self._httpd.server_address[1])

    def start_background(self) -> None:
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def serve_forever(self) -> None:
        self._httpd.serve_forever()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    @staticmethod
    def _build_handler(dispatcher: SinterApiDispatcher) -> type[BaseHTTPRequestHandler]:
        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                status, payload = dispatcher.dispatch("GET", self.path)
                self._send_json(status, payload)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length) if length > 0 else b""
                status, payload = dispatcher.dispatch("POST", self.path, body)
                self._send_json(status, payload)

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload, sort_keys=True).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format: str, *args: Any) -> None:
                return None

        return _Handler
