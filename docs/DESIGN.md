# Architecture Design: ZrB2 Hot-Press Apparent Porosity Engine

## 1. Domain Context

Zirconium diboride (ZrB2) ultra-high-temperature ceramic green bodies undergo uniaxial hot-press sintering near 1900-2050 deg C across multi-cavity graphite die assemblies. Apparent porosity determines thermal-shock survivability and structural density. In multi-press furnaces, die-cavity telemetry arrives asynchronously in uneven micro-batches, interleaved with graphite spacer dummy dies, occasional sensor faults, and late post-inspection retractions.

This service aggregates cavity telemetry, standardizes sintering features, estimates apparent porosity regression updates, evaluates thermal-shock microcrack drift, and commits versioned checkpoints to a transactional SQLite WAL store.

## 2. Package Boundaries and Directed Acyclic Flow

The package `zrb2_sinter_porosity` is divided into seven isolated domain subpackages plus top-level orchestration (`pipeline.py`, `http_api.py`, `cli.py`):

1. `die_press_intake`: Causal timestamp cutoff enforcement, dummy-die padding mask removal, non-finite and physical-bounds rejection, canonical `(press_unit, die_cavity, reading_seq)` sorting, and deterministic hash shard routing.
2. `porosity_center_norm`: Two-pass sample-anchor dispersion scaling in high-precision decimal arithmetic, resisting baseline offset cancellation while handling constant-feature and empty-cavity windows safely.
3. `boride_shard_sum`: Fixed-point `10^10` scaled-integer associative reduction across shards and micro-batches, plus exact inverse retraction deltas for late-revoked die cavities.
4. `densify_grad_sched`: Epoch-pinned fixed-point micro-batch gradient accumulation for apparent porosity linear regression with coordinate clipping, warm-restart step decay, epoch fencing, and complete staged-buffer purge on snapshot restore.
5. `microcrack_gate`: Cross-batch thermal-shock drift evaluation, numerically bounded cavity severity weighting, robust outlier die quarantine, and sintering-version fencing.
6. `hotpress_wal_store`: SQLite WAL persistence (`hotpress_epochs`, `die_commits`, `revoked_dies`) with `BEGIN IMMEDIATE` optimistic generation concurrency, idempotent batch-key replay, payload-conflict detection, revocation logging, and atomic rollback.
7. `sinter_parity_audit`: Six-mode execution parity checker (single, micro, full, shuffled, sharded, padded), fault-replay verifier for rollback/retraction/numerical edge cases, and `tracemalloc`-based linear memory benchmark runner.

Cross-module dependencies strictly follow a DAG:
- Leaf modules: `die_press_intake`, `hotpress_wal_store`
- Feature & reduction layer: `porosity_center_norm` -> `die_press_intake`; `boride_shard_sum` -> `die_press_intake`, `porosity_center_norm`
- Optimization & gating layer: `densify_grad_sched` -> `boride_shard_sum`; `microcrack_gate` -> `porosity_center_norm`, `boride_shard_sum`
- Verification layer: `sinter_parity_audit` -> all six processing and storage subpackages
- Application layer: `pipeline.py` -> all seven subpackages; `http_api.py` -> `pipeline.py`; `cli.py` -> `pipeline.py`, `http_api.py`

## 3. Numerical Consistency and Rollback Fencing

- **Batch and permutation invariance**: Telemetry is canonically ordered by `(press_unit, die_cavity, reading_seq)`. Dispersion moments re-anchor on minimum sample value in high-precision decimal arithmetic, while shard sums and micro-batch gradients accumulate in exact `10^10` scaled integers. Splitting, shuffling, sharding, or padding with dummy dies yields identical integer accumulators and outputs.
- **Causal window integrity**: Any reading with `event_ts_ms > cutoff_ts_ms` is excluded during intake before normalization or accumulation, preventing post-soak cooling data from leaking into an active sintering epoch.
- **Atomic multi-module rollback**: Rolling back to an earlier epoch in `hotpress_wal_store` returns the serialized checkpoint snapshot for that epoch. `SinterPorosityPipeline` atomically resets `porosity_center_norm`, `boride_shard_sum`, `densify_grad_sched` (including purging uncommitted staged gradients), and `microcrack_gate` (fencing stale versions and clearing post-rollback quarantine state).

## 4. Phase-2 Evolution Hooks

The following extension points are intentionally reserved for a subsequent release without affecting current deterministic execution:

1. **Multi-zone thermal gradient tensor features**: Extend `CleanCavityReading` and `PorosityCenterNormService` to accept spatial thermocouple arrays per graphite die cavity.
2. **Distributed WAL replication shipping**: Add an asynchronous snapshot exporter attached to `HotPressWalStore.commit_epoch` for multi-furnace supervisory archives.
3. **Nonlinear sintering kinetics head**: Plug a spline or piecewise-polynomial porosity head behind the existing `DensifyGradSchedService` fixed-point gradient contract.
