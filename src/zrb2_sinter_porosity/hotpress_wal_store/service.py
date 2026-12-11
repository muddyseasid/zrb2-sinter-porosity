"""Transactional SQLite WAL store for hot-press epochs, die commits, and rollbacks."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from collections.abc import Sequence
from contextlib import contextmanager
from typing import Any, Iterator

from zrb2_sinter_porosity.hotpress_wal_store.contracts import (
    BatchKeyConflictError,
    CommitReceipt,
    ConcurrencyConflictError,
    EpochCheckpoint,
    EpochNotFoundError,
    LedgerSnapshot,
    RevocationReceipt,
    RollbackReceipt,
    WalStoreConfig,
)

_SCHEMA_STMTS: tuple[str, ...] = (
    "CREATE TABLE IF NOT EXISTS ledger_meta (meta_key TEXT PRIMARY KEY, meta_value TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS hotpress_epochs (epoch_id INTEGER PRIMARY KEY, version INTEGER NOT NULL, parent_epoch_id INTEGER, generation INTEGER NOT NULL, state_json TEXT NOT NULL, state_digest TEXT NOT NULL, status TEXT NOT NULL, created_ts_ms INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS die_commits (batch_key TEXT PRIMARY KEY, epoch_id INTEGER NOT NULL, payload_digest TEXT NOT NULL, record_count INTEGER NOT NULL, sum_digest TEXT NOT NULL, status TEXT NOT NULL, payload_json TEXT NOT NULL, committed_ts_ms INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS revoked_dies (revocation_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_key TEXT NOT NULL, reading_key TEXT NOT NULL, revoked_epoch_id INTEGER NOT NULL, reason TEXT NOT NULL, delta_json TEXT NOT NULL, revoked_ts_ms INTEGER NOT NULL, UNIQUE(batch_key, reading_key))",
    # Empty (dummy-only / fully rejected) batches are journaled separately and
    # must never advance the official ledger epoch/version/generation.
    "CREATE TABLE IF NOT EXISTS empty_batch_journals (batch_key TEXT PRIMARY KEY, payload_digest TEXT NOT NULL, raw_count INTEGER NOT NULL, dummy_masked_count INTEGER NOT NULL, future_blocked_count INTEGER NOT NULL, rejected_count INTEGER NOT NULL, reason TEXT NOT NULL, journaled_ts_ms INTEGER NOT NULL)",
)


def _canonical_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _digest_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class HotPressWalStore:
    """SQLite WAL ledger enforcing optimistic generation concurrency and rollback fencing."""

    def __init__(self, config: WalStoreConfig | None = None) -> None:
        self._config = config or WalStoreConfig()
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._config.db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._journal_mode = "memory"
        self._initialize_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def _immediate_tx(self) -> Iterator[None]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _initialize_schema(self) -> None:
        with self._lock:
            self._conn.execute(f"PRAGMA busy_timeout={self._config.busy_timeout_ms}")
            mode_row = self._conn.execute("PRAGMA journal_mode=WAL").fetchone()
            self._journal_mode = str(mode_row[0]).lower() if mode_row else "unknown"
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
        with self._immediate_tx():
            for stmt in _SCHEMA_STMTS:
                self._conn.execute(stmt)
            self._migrate_batch_seq_column()
            for key in ("active_epoch_id", "active_version", "generation"):
                self._conn.execute(
                    "INSERT OR IGNORE INTO ledger_meta(meta_key, meta_value) VALUES (?, '0')", (key,)
                )

    def _migrate_batch_seq_column(self) -> None:
        """Adds the canonical batch_seq ordering column for databases created pre-resume."""
        columns = {str(row["name"]) for row in self._conn.execute("PRAGMA table_info(die_commits)").fetchall()}
        if "batch_seq" not in columns:
            self._conn.execute("ALTER TABLE die_commits ADD COLUMN batch_seq INTEGER")
            # Legacy rows keep arrival order as their canonical sequence.
            self._conn.execute(
                "UPDATE die_commits SET batch_seq = (SELECT COALESCE(MAX(c2.epoch_id), 0) "
                "FROM die_commits c2 WHERE c2.batch_key = die_commits.batch_key)"
            )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_die_commits_batch_seq ON die_commits(batch_seq)"
        )

    def ensure_genesis_epoch(self, initial_state: dict[str, Any]) -> EpochCheckpoint:
        with self._immediate_tx():
            existing = self._fetch_epoch_unlocked(0)
            if existing is not None:
                return existing
            state_json = _canonical_json(initial_state)
            state_digest = _digest_str(state_json)
            now_ms = int(time.time() * 1000)
            self._conn.execute(
                "INSERT INTO hotpress_epochs VALUES (0, 0, NULL, 0, ?, ?, 'ACTIVE', ?)",
                (state_json, state_digest, now_ms),
            )
            return EpochCheckpoint(0, 0, None, 0, json.loads(state_json), state_digest, "ACTIVE", now_ms)

    def lookup_batch_commit(self, batch_key: str) -> CommitReceipt | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT c.batch_key, c.epoch_id, c.payload_digest, c.record_count, "
                "c.sum_digest, c.status, e.version, e.generation "
                "FROM die_commits c JOIN hotpress_epochs e ON e.epoch_id = c.epoch_id "
                "WHERE c.batch_key = ?",
                (batch_key,),
            ).fetchone()
            if row is None:
                return None
            return CommitReceipt(
                str(row["batch_key"]), int(row["epoch_id"]), int(row["version"]), int(row["generation"]),
                str(row["status"]), str(row["payload_digest"]), int(row["record_count"]), str(row["sum_digest"]),
            )

    def fetch_batch_payload(self, batch_key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json, status FROM die_commits WHERE batch_key = ?", (batch_key,)
            ).fetchone()
            return None if row is None else {"status": str(row["status"]), "payload": json.loads(str(row["payload_json"]))}

    def lookup_empty_batch(self, batch_key: str) -> dict[str, Any] | None:
        """Returns the empty-batch journal row (no ledger version is advanced by such batches)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT batch_key, payload_digest, raw_count, dummy_masked_count, future_blocked_count, "
                "rejected_count, reason FROM empty_batch_journals WHERE batch_key = ?",
                (batch_key,),
            ).fetchone()
            if row is None:
                return None
            return {
                "batch_key": str(row["batch_key"]),
                "payload_digest": str(row["payload_digest"]),
                "raw_count": int(row["raw_count"]),
                "dummy_masked_count": int(row["dummy_masked_count"]),
                "future_blocked_count": int(row["future_blocked_count"]),
                "rejected_count": int(row["rejected_count"]),
                "reason": str(row["reason"]),
            }

    def journal_empty_batch(
        self,
        batch_key: str,
        payload_digest: str,
        raw_count: int,
        dummy_masked_count: int,
        future_blocked_count: int,
        rejected_count: int,
        reason: str,
    ) -> dict[str, Any]:
        """Idempotently records an empty batch without touching epoch/version/generation."""
        with self._immediate_tx():
            existing = self._conn.execute(
                "SELECT payload_digest FROM empty_batch_journals WHERE batch_key = ?", (batch_key,)
            ).fetchone()
            if existing is not None:
                if str(existing["payload_digest"]) != payload_digest:
                    raise BatchKeyConflictError(
                        f"empty batch_key '{batch_key}' replayed with conflicting payload"
                    )
            else:
                self._conn.execute(
                    "INSERT INTO empty_batch_journals VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        batch_key, payload_digest, int(raw_count), int(dummy_masked_count),
                        int(future_blocked_count), int(rejected_count), reason, int(time.time() * 1000),
                    ),
                )
            meta = self._read_meta_unlocked()
            return {
                "status": "EMPTY_BATCH_JOURNALED",
                "batch_key": batch_key,
                "active_epoch_id": meta[0],
                "active_version": meta[1],
                "generation": meta[2],
            }

    def list_canonical_batches(self) -> list[dict[str, Any]]:
        """Returns all live (non-rolled-back) batches ordered by canonical batch_seq then batch_key."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT c.batch_key, c.epoch_id, c.batch_seq, c.payload_digest, c.record_count, "
                "c.sum_digest, c.status, c.payload_json "
                "FROM die_commits c WHERE c.status != 'ROLLED_BACK' "
                "ORDER BY c.batch_seq ASC, c.batch_key ASC"
            ).fetchall()
            return [
                {
                    "batch_key": str(r["batch_key"]),
                    "epoch_id": int(r["epoch_id"]),
                    "batch_seq": int(r["batch_seq"]) if r["batch_seq"] is not None else int(r["epoch_id"]) - 1,
                    "payload_digest": str(r["payload_digest"]),
                    "record_count": int(r["record_count"]),
                    "sum_digest": str(r["sum_digest"]),
                    "status": str(r["status"]),
                    "payload_record": json.loads(str(r["payload_json"])),
                }
                for r in rows
            ]

    def max_batch_seq(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COALESCE(MAX(batch_seq), 0) AS m FROM die_commits").fetchone()
            return int(row["m"]) if row is not None else 0

    def rebuild_canonical_epochs(
        self,
        ordered_entries: Sequence[dict[str, Any]],
    ) -> int:
        """Atomically rebuilds the epoch chain in canonical batch_seq order.

        Out-of-order arrivals after an outage leave epoch ids that do not match the
        canonical whole-furnace sequence. This method supersedes every prior epoch and
        die commit and re-creates one epoch per canonical batch, each carrying the
        authoritative replay state. Genesis (epoch 0) and the empty-batch journal are
        preserved. Returns the new active epoch id.
        """
        with self._immediate_tx():
            ordered = sorted(ordered_entries, key=lambda e: (e["batch_seq"], e["batch_key"]))
            # Remove the prior chain so canonical epochs can reclaim ids 1..N; genesis
            # (epoch 0) and the empty-batch journal are intentionally preserved.
            self._conn.execute("DELETE FROM hotpress_epochs WHERE epoch_id > 0")
            self._conn.execute("DELETE FROM die_commits")
            now_ms = int(time.time() * 1000)
            parent_epoch = 0
            generation = 0
            for idx, entry in enumerate(ordered, start=1):
                generation += 1
                state_json = _canonical_json(entry["epoch_state"])
                self._conn.execute(
                    "INSERT INTO hotpress_epochs VALUES (?, ?, ?, ?, ?, ?, 'ACTIVE', ?)",
                    (idx, idx, parent_epoch, generation, state_json, _digest_str(state_json), now_ms),
                )
                self._conn.execute(
                    "INSERT INTO die_commits VALUES (?, ?, ?, ?, ?, 'COMMITTED', ?, ?, ?)",
                    (
                        entry["batch_key"], idx, entry["payload_digest"], int(entry["record_count"]),
                        entry["sum_digest"], _canonical_json(entry["payload_record"]), now_ms,
                        int(entry["batch_seq"]),
                    ),
                )
                parent_epoch = idx
            self._write_meta_unlocked(len(ordered), len(ordered), generation)
            return len(ordered)

    def empty_batch_count(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM empty_batch_journals").fetchone()[0])

    def commit_batch_epoch(
        self, batch_key: str, payload_digest: str, record_count: int, sum_digest: str,
        payload_record: dict[str, Any], epoch_state: dict[str, Any], expected_generation: int | None = None,
        batch_seq: int | None = None,
    ) -> CommitReceipt:
        with self._immediate_tx():
            active_epoch, active_version, generation = self._read_meta_unlocked()
            existing = self._conn.execute(
                "SELECT epoch_id, payload_digest, record_count, sum_digest FROM die_commits WHERE batch_key = ?", (batch_key,)
            ).fetchone()
            if existing is not None:
                if str(existing["payload_digest"]) != payload_digest:
                    raise BatchKeyConflictError(f"batch_key '{batch_key}' committed with different payload digest")
                return CommitReceipt(
                    batch_key, int(existing["epoch_id"]), active_version, generation, "IDEMPOTENT_REPLAY",
                    str(existing["payload_digest"]), int(existing["record_count"]), str(existing["sum_digest"]),
                )
            self._check_generation(expected_generation, generation)
            max_row = self._conn.execute("SELECT COALESCE(MAX(epoch_id), 0) AS max_id FROM hotpress_epochs").fetchone()
            next_epoch = int(max_row["max_id"]) + 1 if max_row else 1
            next_ver, next_gen = active_version + 1, generation + 1
            state_json, now_ms = _canonical_json(epoch_state), int(time.time() * 1000)
            self._conn.execute(
                "INSERT INTO hotpress_epochs VALUES (?, ?, ?, ?, ?, ?, 'ACTIVE', ?)",
                (next_epoch, next_ver, active_epoch, next_gen, state_json, _digest_str(state_json), now_ms),
            )
            canonical_seq = int(batch_seq) if batch_seq is not None else (next_epoch - 1)
            self._conn.execute(
                "INSERT INTO die_commits VALUES (?, ?, ?, ?, ?, 'COMMITTED', ?, ?, ?)",
                (batch_key, next_epoch, payload_digest, int(record_count), sum_digest,
                 _canonical_json(payload_record), now_ms, canonical_seq),
            )
            self._write_meta_unlocked(next_epoch, next_ver, next_gen)
            return CommitReceipt(batch_key, next_epoch, next_ver, next_gen, "COMMITTED", payload_digest, int(record_count), sum_digest)

    def record_revocation(
        self, batch_key: str, reading_keys: Sequence[str], reason: str,
        delta_payload: dict[str, Any], updated_epoch_state: dict[str, Any], expected_generation: int | None = None,
    ) -> RevocationReceipt:
        with self._immediate_tx():
            active_epoch, active_version, generation = self._read_meta_unlocked()
            self._check_generation(expected_generation, generation)
            if self._conn.execute("SELECT 1 FROM die_commits WHERE batch_key = ?", (batch_key,)).fetchone() is None:
                raise EpochNotFoundError(f"unknown batch_key '{batch_key}' for revocation")
            existing_set = {str(r["reading_key"]) for r in self._conn.execute("SELECT reading_key FROM revoked_dies WHERE batch_key = ?", (batch_key,)).fetchall()}
            unique_keys = set(reading_keys)
            newly_revoked = tuple(sorted(k for k in unique_keys if k not in existing_set))
            already_revoked = tuple(sorted(k for k in unique_keys if k in existing_set))
            if not newly_revoked:
                return RevocationReceipt(batch_key, active_epoch, generation, (), already_revoked, "IDEMPOTENT_REVOCATION")

            next_gen, now_ms, delta_json = generation + 1, int(time.time() * 1000), _canonical_json(delta_payload)
            for key in newly_revoked:
                self._conn.execute(
                    "INSERT INTO revoked_dies(batch_key, reading_key, revoked_epoch_id, reason, delta_json, revoked_ts_ms) VALUES (?, ?, ?, ?, ?, ?)",
                    (batch_key, key, active_epoch, reason, delta_json, now_ms),
                )
            state_json = _canonical_json(updated_epoch_state)
            self._conn.execute(
                "UPDATE hotpress_epochs SET state_json = ?, state_digest = ?, generation = ? WHERE epoch_id = ?",
                (state_json, _digest_str(state_json), next_gen, active_epoch),
            )
            self._conn.execute("UPDATE die_commits SET status = 'PARTIAL_REVOKED' WHERE batch_key = ?", (batch_key,))
            self._write_meta_unlocked(active_epoch, active_version, next_gen)
            return RevocationReceipt(batch_key, active_epoch, next_gen, newly_revoked, already_revoked, "REVOKED")

    def rollback_to_epoch(
        self, target_epoch_id: int, reason: str = "operator_rollback", expected_generation: int | None = None
    ) -> RollbackReceipt:
        with self._immediate_tx():
            active_epoch, active_version, generation = self._read_meta_unlocked()
            self._check_generation(expected_generation, generation)
            target_ckpt = self._fetch_epoch_unlocked(target_epoch_id)
            if target_ckpt is None or target_epoch_id > active_epoch:
                raise EpochNotFoundError(f"target epoch {target_epoch_id} invalid for active epoch {active_epoch}")
            rolled_epochs = tuple(int(r["epoch_id"]) for r in self._conn.execute("SELECT epoch_id FROM hotpress_epochs WHERE epoch_id > ? AND status = 'ACTIVE' ORDER BY epoch_id ASC", (target_epoch_id,)).fetchall())
            rolled_batches = tuple(str(r["batch_key"]) for r in self._conn.execute("SELECT batch_key FROM die_commits WHERE epoch_id > ? AND status != 'ROLLED_BACK' ORDER BY epoch_id ASC, batch_key ASC", (target_epoch_id,)).fetchall())
            self._conn.execute("UPDATE hotpress_epochs SET status = 'ROLLED_BACK' WHERE epoch_id > ?", (target_epoch_id,))
            self._conn.execute("UPDATE die_commits SET status = 'ROLLED_BACK' WHERE epoch_id > ?", (target_epoch_id,))
            self._conn.execute("DELETE FROM revoked_dies WHERE revoked_epoch_id > ?", (target_epoch_id,))
            next_ver, next_gen = active_version + 1, generation + 1
            self._write_meta_unlocked(target_epoch_id, next_ver, next_gen)
            return RollbackReceipt(target_epoch_id, next_ver, next_gen, rolled_epochs, rolled_batches, target_ckpt, reason)

    def snapshot(self) -> LedgerSnapshot:
        with self._lock:
            active_epoch, active_version, generation = self._read_meta_unlocked()
            c_cnt = int(self._conn.execute("SELECT COUNT(*) FROM die_commits WHERE status != 'ROLLED_BACK'").fetchone()[0])
            r_cnt = int(self._conn.execute("SELECT COUNT(*) FROM revoked_dies").fetchone()[0])
            e_cnt = int(self._conn.execute("SELECT COUNT(*) FROM empty_batch_journals").fetchone()[0])
            return LedgerSnapshot(
                active_epoch, active_version, generation, c_cnt, r_cnt,
                self._journal_mode, self._fetch_epoch_unlocked(active_epoch), e_cnt,
            )

    @staticmethod
    def _check_generation(expected: int | None, actual: int) -> None:
        if expected is not None and expected != actual:
            raise ConcurrencyConflictError(f"expected generation {expected}, active generation is {actual}")

    def _read_meta_unlocked(self) -> tuple[int, int, int]:
        mapping = {str(r["meta_key"]): int(r["meta_value"]) for r in self._conn.execute("SELECT meta_key, meta_value FROM ledger_meta").fetchall()}
        return mapping.get("active_epoch_id", 0), mapping.get("active_version", 0), mapping.get("generation", 0)

    def _write_meta_unlocked(self, epoch_id: int, version: int, generation: int) -> None:
        for key, val in (("active_epoch_id", epoch_id), ("active_version", version), ("generation", generation)):
            self._conn.execute("UPDATE ledger_meta SET meta_value = ? WHERE meta_key = ?", (str(val), key))

    def _fetch_epoch_unlocked(self, epoch_id: int) -> EpochCheckpoint | None:
        row = self._conn.execute("SELECT * FROM hotpress_epochs WHERE epoch_id = ?", (epoch_id,)).fetchone()
        if row is None:
            return None
        return EpochCheckpoint(
            int(row["epoch_id"]), int(row["version"]),
            int(row["parent_epoch_id"]) if row["parent_epoch_id"] is not None else None,
            int(row["generation"]), json.loads(str(row["state_json"])),
            str(row["state_digest"]), str(row["status"]), int(row["created_ts_ms"]),
        )
