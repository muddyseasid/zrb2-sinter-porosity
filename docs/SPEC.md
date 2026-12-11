# Functional & Interface Specification

## 1. Telemetry Input Schema

Each hot-press die reading submitted to `POST /api/v1/sinter/batches` or `SinterPorosityPipeline.submit_batch` has the following fields:

| Field | Type | Constraints |
|---|---|---|
| `press_unit` | `str` | Non-empty hot-press furnace identifier (e.g. `HP-01`) |
| `die_cavity` | `str` | Non-empty graphite cavity identifier (e.g. `CAV-A`) |
| `reading_seq` | `int` | Non-negative monotonic sequence number (`>= 0`) |
| `event_ts_ms` | `int` | Event timestamp in milliseconds; rejected if `> cutoff_ts_ms` |
| `die_temp_c` | `float` | Finite die temperature in deg C (`>= 20.0`) |
| `uniaxial_load_mpa` | `float` | Finite pressing stress in MPa (`0.0..500.0`) |
| `vacuum_pa` | `float` | Finite chamber vacuum pressure in Pa (`0.0..101325.0`) |
| `soak_min` | `float` | Finite isothermal soak hold time in minutes (`0.0..10080.0`) |
| `apparent_porosity_pct` | `float` | Finite measured porosity percentage (`0.0..100.0`) |
| `is_dummy_die` | `bool` | Optional (default `false`); `true` rows are masked out |

## 2. Invariant Contracts

1. **Mode Parity**: Executing the pipeline in `single`, `micro`, `full`, `shuffled`, `sharded`, and `padded` modes on the same active dataset must produce identical `10^10` scaled-integer porosity sums, normalized z-scores, staged gradient integer vectors, cavity weights, and summary digests.
2. **Shift Invariance**: Adding a uniform large offset (such as `+1e7` deg C) to `die_temp_c` across all readings must preserve feature variance, standard deviation, and standardized z-scores.
3. **Zero-Variance & Empty Guards**: Constant feature slices output standardized `0.0` without division errors; empty active windows return valid zero-count defaults.
4. **Extreme Severity Stability**: Cavity thermal-shock weighting must remain finite and sum to `1.0` even when raw cavity severity scores reach `+/-1200.0`.
5. **Idempotency & Concurrency**: Re-submitting the same `batch_key` with an identical canonical payload returns `IDEMPOTENT_REPLAY` without mutating totals. Re-submitting the same `batch_key` with a mutated payload returns a `409` conflict. Stale `expected_generation` commits are rejected inside `BEGIN IMMEDIATE`.
6. **Exact Revocation & Rollback Fencing**: Revoking previously committed die readings subtracts exact `10^10` integer contributions. Rolling back to `target_epoch_id` restores normalization moments, shard totals, regression weights, staged gradient buffers (purged), and microcrack drift version fences atomically.

## 3. HTTP API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/healthz` | Liveness check returning service name, active epoch, and version |
| `GET` | `/routes` | Returns machine-readable route manifest |
| `POST` | `/api/v1/sinter/batches` | Submits a sintering telemetry batch with `batch_key` and `cutoff_ts_ms` |
| `GET` | `/api/v1/sinter/ledger` | Returns active epoch, version, generation, weights, shard totals, and drift status |
| `POST` | `/api/v1/sinter/rollback` | Rolls back ledger and in-memory modules to `target_epoch_id` |
| `POST` | `/api/v1/sinter/parity` | Runs six-mode execution parity verification on provided or sample readings |

## 4. CLI Subcommands

- `python3 -m zrb2_sinter_porosity demo`: Executes end-to-end intake, batch commit, revocation, and rollback demonstration as JSON.
- `python3 -m zrb2_sinter_porosity bench --items 400 --batches 10`: Benchmarks throughput, P50/P95 batch latency, and `tracemalloc` peak KiB.
- `python3 -m zrb2_sinter_porosity fault-replay`: Runs six-mode parity plus shift, causal, extreme-score, revocation, and rollback fault checks.
- `python3 -m zrb2_sinter_porosity serve --host 0.0.0.0 --port 8000`: Starts the threaded standard-library HTTP API server.

## 5. Planned Phase-2 Scope

- Persistent multi-run calibration store linking furnace thermocouple drift profiles across maintenance cycles.
- Streaming webhook notifications when `microcrack_gate` transitions to `HALT` or quarantines more than 25% of active cavities.
- Exportable Parquet/Arrow adapter via an optional external plugin outside the zero-dependency core runtime.
