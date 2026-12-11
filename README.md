> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# ZrB2 Sinter Porosity

Pure Python 3.11 standard-library batch-invariant aggregation, apparent porosity regression, microcrack drift gating, and transactional SQLite WAL rollback engine for ultra-high-temperature ZrB2 ceramic hot-press sintering.

## Local Quickstart & Verification

No external packages or virtual environment installs are required. Run tests and CLI workflows directly with Python 3.11:

```bash
# Run full unit test suite (standard library unittest)
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# Optional: run via pytest if installed locally
PYTHONPATH=src pytest -q

# End-to-end sintering demo (intake, batch commit, retraction, rollback)
PYTHONPATH=src python3 -m zrb2_sinter_porosity demo

# Throughput, P95 latency, and tracemalloc peak memory benchmark
PYTHONPATH=src python3 -m zrb2_sinter_porosity bench --items 400 --batches 10

# Calibrate the production 1000-blank time/memory ceiling used by resume planning
PYTHONPATH=src python3 -m zrb2_sinter_porosity budget --items 1000 --batches 10

# Outage recovery demo: empty mold batch, out-of-order arrivals, legacy high-vacuum molds
PYTHONPATH=src python3 -m zrb2_sinter_porosity resume-demo

# Six-mode batch parity and rollback/revocation fault replay
PYTHONPATH=src python3 -m zrb2_sinter_porosity fault-replay

# Start local HTTP API server on port 8000
PYTHONPATH=src python3 -m zrb2_sinter_porosity serve --host 127.0.0.1 --port 8000
```

## Domain Overview & Architecture

Multi-cavity graphite dies inside ZrB2 hot-press furnaces operate near 1950 deg C under uniaxial load and vacuum. Telemetry arrives in variable micro-batches alongside graphite dummy spacer dies and occasional late quality-inspection retractions.

Eight isolated domain subpackages under `src/zrb2_sinter_porosity/` handle the full workflow:

- `die_press_intake`: Causal timestamp cutoff filtering, dummy-die masking, non-finite and physical-bounds rejection, sintering-regime (`process_mode`) validation, canonical `(press_unit, die_cavity, reading_seq)` sorting, and hash shard routing.
- `porosity_center_norm`: Two-pass sample-anchor dispersion scaling in high-precision decimal arithmetic with shift invariance and zero-variance/empty-cavity guards.
- `boride_shard_sum`: Fixed-point `10^10` scaled-integer associative reduction across shards and micro-batches, plus exact inverse retraction deltas.
- `densify_grad_sched`: Warm-restart coordinate-clipped fixed-point gradient accumulator for apparent porosity regression weights with epoch fencing and full staged-buffer purge on rollback.
- `microcrack_gate`: Cross-batch thermal-shock drift detector, overflow/underflow-safe cavity severity weighting, outlier die quarantine, and sintering-version fencing.
- `hotpress_wal_store`: SQLite WAL ledger (`hotpress_epochs`, `die_commits`, `revoked_dies`, `empty_batch_journals`) with `BEGIN IMMEDIATE` optimistic concurrency, idempotent batch-key replay, conflict rejection, revocation, atomic rollback, and canonical epoch rebuild.
- `sinter_parity_audit`: Six-mode parity verifier (`single`, `micro`, `full`, `shuffled`, `sharded`, `padded`), rollback/revocation fault-replay suite, and `tracemalloc` benchmark runner.
- `resume_reconcile`: Post-outage canonical whole-furnace replay, regime-isolated densification heads, deterministic merge/split planning with reason-coded decisions, fast-path parity cross-check, and 1000-blank time/memory budget enforcement.

Top-level orchestration lives in `pipeline.py`, `http_api.py`, and `cli.py`. Detailed contracts and Phase-2 extension hooks are documented in `docs/DESIGN.md` and `docs/SPEC.md`.

## HTTP API Endpoints

- `GET /healthz`: Service health, active epoch, and version metadata.
- `GET /routes`: Route discovery table.
- `POST /api/v1/sinter/batches`: Submit a telemetry batch with `batch_key`, `cutoff_ts_ms`, optional `batch_seq`, and per-reading `process_mode`.
- `GET /api/v1/sinter/ledger`: Inspect active epoch, generation, regression weights (global plus per-regime), fixed-point porosity aggregates, drift gate status, and empty-batch count.
- `POST /api/v1/sinter/rollback`: Roll back ledger and all stateful modules to `target_epoch_id`.
- `POST /api/v1/sinter/parity`: Execute six-mode parity audit over submitted or default sintering data.
- `POST /api/v1/sinter/resume`: Reconnect an interrupted run to already-collected batches, replay them canonically, and re-book the whole-furnace account; returns the merge/split plan with reason codes, fast-path parity result, and measured resource usage.
- `POST /api/v1/sinter/budget`: Calibrate the 1000-blank time/memory resource ceiling.

## Configuration & Phase-2 Roadmap

Runtime defaults live in `config/defaults.json` (shard count, physical telemetry bounds, variance floor, `10^10` fixed-point scale, warm-restart period, gradient clip bound, microcrack quarantine thresholds, and resume reconciliation merge tolerance / parity tolerances / resource safety factor).

Planned Phase-2 enhancements:
- Multi-zone die thermocouple spatial gradient features.
- Asynchronous WAL checkpoint replication for multi-furnace archival.
- Pluggable nonlinear sintering kinetics regression head.

## Optional Container Deployment

To run the HTTP API inside a minimal Python 3.11 container exposed on host port `18580`:

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18580/healthz
docker compose down
```
