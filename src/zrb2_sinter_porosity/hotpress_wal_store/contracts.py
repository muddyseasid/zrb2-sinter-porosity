"""Contracts and exceptions for SQLite WAL hot-press epoch persistence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class WalStoreError(Exception):
    """Base error raised by the hot-press WAL ledger."""


class ConcurrencyConflictError(WalStoreError):
    """Raised when optimistic generation check fails inside BEGIN IMMEDIATE."""


class BatchKeyConflictError(WalStoreError):
    """Raised when an existing batch_key is resubmitted with a different payload digest."""


class EpochNotFoundError(WalStoreError):
    """Raised when rollback targets an unknown or invalid epoch_id."""


@dataclass(frozen=True)
class WalStoreConfig:
    db_path: str = ":memory:"
    busy_timeout_ms: int = 5000

    def __post_init__(self) -> None:
        if self.busy_timeout_ms < 0:
            raise ValueError("busy_timeout_ms must be >= 0")


@dataclass(frozen=True)
class EpochCheckpoint:
    epoch_id: int
    version: int
    parent_epoch_id: int | None
    generation: int
    state: dict[str, Any]
    state_digest: str
    status: str
    created_ts_ms: int


@dataclass(frozen=True)
class CommitReceipt:
    batch_key: str
    epoch_id: int
    version: int
    generation: int
    status: str
    payload_digest: str
    record_count: int
    sum_digest: str


@dataclass(frozen=True)
class RevocationReceipt:
    batch_key: str
    epoch_id: int
    generation: int
    newly_revoked_keys: tuple[str, ...]
    already_revoked_keys: tuple[str, ...]
    status: str


@dataclass(frozen=True)
class RollbackReceipt:
    target_epoch_id: int
    restored_version: int
    generation: int
    rolled_back_epochs: tuple[int, ...]
    rolled_back_batches: tuple[str, ...]
    checkpoint: EpochCheckpoint
    reason: str


@dataclass(frozen=True)
class LedgerSnapshot:
    active_epoch_id: int
    active_version: int
    generation: int
    committed_batch_count: int
    revoked_die_count: int
    journal_mode: str
    active_checkpoint: EpochCheckpoint | None
    empty_batch_count: int = 0
