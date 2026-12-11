# Architecture Design: ZrB2 Hot-Press Apparent Porosity Engine

## 1. Domain Context

Zirconium diboride (ZrB2) ultra-high-temperature ceramic green bodies undergo uniaxial hot-press sintering near 1900-2050 deg C across multi-cavity graphite die assemblies. Apparent porosity determines thermal-shock survivability and structural density. In multi-press furnaces, die-cavity telemetry arrives asynchronously in uneven micro-batches, interleaved with graphite spacer dummy dies, occasional sensor faults, and late post-inspection retractions.

This service aggregates cavity telemetry, standardizes sintering features, estimates apparent porosity regression updates, evaluates thermal-shock microcrack drift, and commits versioned checkpoints to a transactional SQLite WAL store.

## 2. Package Boundaries and Directed Acyclic Flow

The package `zrb2_sinter_porosity` is divided into eight isolated domain subpackages plus top-level orchestration (`pipeline.py`, `http_api.py`, `cli.py`):

1. `die_press_intake`: Causal timestamp cutoff enforcement, dummy-die padding mask removal, non-finite and physical-bounds rejection, canonical `(press_unit, die_cavity, reading_seq)` sorting, and deterministic hash shard routing.
2. `porosity_center_norm`: Two-pass sample-anchor dispersion scaling in high-precision decimal arithmetic, resisting baseline offset cancellation while handling constant-feature and empty-cavity windows safely.
3. `boride_shard_sum`: Fixed-point `10^10` scaled-integer associative reduction across shards and micro-batches, plus exact inverse retraction deltas for late-revoked die cavities.
4. `densify_grad_sched`: Epoch-pinned fixed-point micro-batch gradient accumulation for apparent porosity linear regression with coordinate clipping, warm-restart step decay, epoch fencing, and complete staged-buffer purge on snapshot restore.
5. `microcrack_gate`: Cross-batch thermal-shock drift evaluation, numerically bounded cavity severity weighting, robust outlier die quarantine, and sintering-version fencing.
6. `hotpress_wal_store`: SQLite WAL persistence (`hotpress_epochs`, `die_commits`, `revoked_dies`) with `BEGIN IMMEDIATE` optimistic generation concurrency, idempotent batch-key replay, payload-conflict detection, revocation logging, and atomic rollback.
7. `sinter_parity_audit`: Six-mode execution parity checker (single, micro, full, shuffled, sharded, padded), fault-replay verifier for rollback/retraction/numerical edge cases, and `tracemalloc`-based linear memory benchmark runner.
8. `resume_reconcile`: Post-outage continuation engine. It performs a canonical whole-furnace replay of every collected batch in `batch_seq` order (the booked source of truth), maintains regime-isolated regression heads (`STANDARD` vs `HIGH_VACUUM_LEGACY`), runs a deterministic merge/split planner whose every decision carries an explicit reason code, executes a merge/split fast path and cross-checks it against the canonical replay, and enforces a 1000-blank-derived time/memory ceiling through an injectable resource-budget guard.

Cross-module dependencies strictly follow a DAG:
- Leaf modules: `die_press_intake`, `hotpress_wal_store`
- Feature & reduction layer: `porosity_center_norm` -> `die_press_intake`; `boride_shard_sum` -> `die_press_intake`, `porosity_center_norm`
- Optimization & gating layer: `densify_grad_sched` -> `boride_shard_sum`; `microcrack_gate` -> `porosity_center_norm`, `boride_shard_sum`
- Verification layer: `sinter_parity_audit` -> all six processing and storage subpackages
- Resume layer: `resume_reconcile` -> the four processing subpackages and `microcrack_gate`; it never opens the ledger directly (the pipeline owns all WAL writes)
- Application layer: `pipeline.py` -> all eight subpackages; `http_api.py` -> `pipeline.py`; `cli.py` -> `pipeline.py`, `http_api.py`

## 3. Numerical Consistency and Rollback Fencing

- **Batch and permutation invariance**: Telemetry is canonically ordered by `(press_unit, die_cavity, reading_seq)`. Dispersion moments re-anchor on minimum sample value in high-precision decimal arithmetic, while shard sums and micro-batch gradients accumulate in exact `10^10` scaled integers. Splitting, shuffling, sharding, or padding with dummy dies yields identical integer accumulators and outputs.
- **Causal window integrity**: Any reading with `event_ts_ms > cutoff_ts_ms` is excluded during intake before normalization or accumulation, preventing post-soak cooling data from leaking into an active sintering epoch.
- **Atomic multi-module rollback**: Rolling back to an earlier epoch in `hotpress_wal_store` returns the serialized checkpoint snapshot for that epoch. `SinterPorosityPipeline` atomically resets `porosity_center_norm`, `boride_shard_sum`, `densify_grad_sched` (including purging uncommitted staged gradients), and `microcrack_gate` (fencing stale versions and clearing post-rollback quarantine state).

## 3a. Post-Outage Resume and Canonical Re-booking

- **Canonical replay as truth**: `resume_reconcile` pulls every live batch from the WAL and replays it through fresh, isolated processing modules in ascending `(batch_seq, batch_key)` order. Because ordering is taken from durable sequence metadata rather than arrival order, batches committed out of order after a power loss produce exactly the same `10^10` porosity sums, summary digests, and regression weights as an uninterrupted whole-furnace run.
- **Merge/split fast path with a hard cross-check**: `MergePlanner` groups only contiguous, same-regime, drift-clean, porosity-homogeneous batches and otherwise emits a split with an explicit reason code (`SPLIT_REGIME_MISMATCH`, `SPLIT_QUARANTINE_OR_HALT`, `SPLIT_POROSITY_GAP`, `SPLIT_RESOURCE_BUDGET`, `SPLIT_SINGLE_BATCH`). The fast path is compared to the canonical replay; any digest or fixed-point/weight divergence discards the fast path and books the canonical replay (`FAST_PATH_FALLBACK_CANONICAL`). The porosity fixed-point total is associative and therefore always exact regardless of grouping.
- **Regime isolation**: Each reading carries a validated `process_mode`. `ReplayRunner` and the pipeline keep one `DensifyGradSchedService` head per regime; legacy high-vacuum molds stage only into their own head, so the standard-cavity densification estimate cannot be contaminated. Global weights remain available for backward compatibility.
- **Empty batches**: Zero-accepted batches are recorded in the separate `empty_batch_journals` table and never create an epoch or advance version/generation; replay and conflict rules mirror the committed path.
- **Canonical epoch rebuild**: After reconciliation the pipeline atomically deletes the prior non-genesis epoch/commit chain and rebuilds one epoch per canonical batch carrying the authoritative cumulative replay state, so epoch ids realign with `batch_seq` even after out-of-order arrival. Genesis and the empty-batch journal survive the rebuild.
- **Resource ceiling**: `ResourceBudgetGuard` measures elapsed time and `tracemalloc` peak (clock/tracer injectable for deterministic tests) against a `ResourceBudget` calibrated from the current-network 1000-blank benchmark. A breach surfaces as `BUDGET_EXCEEDED`; the resume endpoint can be told to reject the booking before any ledger mutation.

## 4. Phase-2 Evolution Hooks

The following extension points are intentionally reserved for a subsequent release without affecting current deterministic execution:

1. **Multi-zone thermal gradient tensor features**: Extend `CleanCavityReading` and `PorosityCenterNormService` to accept spatial thermocouple arrays per graphite die cavity.
2. **Distributed WAL replication shipping**: Add an asynchronous snapshot exporter attached to `HotPressWalStore.commit_epoch` for multi-furnace supervisory archives.
3. **Nonlinear sintering kinetics head**: Plug a spline or piecewise-polynomial porosity head behind the existing `DensifyGradSchedService` fixed-point gradient contract.
