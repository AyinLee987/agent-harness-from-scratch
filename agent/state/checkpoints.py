"""Durable discovery of unfinished runs and exclusive execution ownership.

A checkpoint outlives the request that created it. Its store also owns the
transition from suspended to executing: a process-local lock around a caller's
load/execute/delete sequence cannot prevent two servers resuming the same run.

Claims deliberately do not expire. A timed-out executor may still be running
a side-effecting tool; after a crash an operator must reconcile the outcome
and confirm the old executor is stopped before releasing its claim.
"""

from __future__ import annotations

import copy
import json
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Tuple


class RunStatus(str, Enum):
    RUNNING = "running"
    SUSPENDED = "suspended"
    INTERRUPTED = "interrupted"


@dataclass
class RunCheckpoint:
    """One unfinished run, with separate user and executor ownership."""

    run_id: str
    task: str
    checkpoint: Dict[str, Any]
    pending_job_ids: List[str] = field(default_factory=list)
    conversation_id: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    claim_owner: Optional[str] = None
    revision: int = 0
    user_id: Optional[str] = None
    status: RunStatus = RunStatus.SUSPENDED
    max_steps: Optional[int] = None
    user_message_recorded: bool = False

    def to_record(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "task": self.task,
            "checkpoint": self.checkpoint,
            "pending_job_ids": self.pending_job_ids,
            "conversation_id": self.conversation_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "claim_owner": self.claim_owner,
            "revision": self.revision,
            "user_id": self.user_id,
            "status": RunStatus(self.status).value,
            "max_steps": self.max_steps,
            "user_message_recorded": self.user_message_recorded,
        }

    @classmethod
    def from_record(cls, record: Dict[str, Any]) -> "RunCheckpoint":
        created_at = record.get("created_at")
        updated_at = record.get("updated_at")
        return cls(
            run_id=str(record["run_id"]),
            task=str(record.get("task") or ""),
            checkpoint=dict(record.get("checkpoint") or {}),
            pending_job_ids=list(record.get("pending_job_ids") or []),
            conversation_id=record.get("conversation_id"),
            created_at=float(created_at if created_at is not None else time.time()),
            updated_at=float(updated_at if updated_at is not None else time.time()),
            claim_owner=record.get("claim_owner"),
            revision=int(record.get("revision") or 0),
            user_id=record.get("user_id"),
            status=RunStatus(record.get("status") or RunStatus.SUSPENDED.value),
            max_steps=int(record["max_steps"]) if record.get("max_steps") is not None else None,
            user_message_recorded=bool(record.get("user_message_recorded", False)),
        )


class CheckpointStore(Protocol):
    def create_running(self, checkpoint: RunCheckpoint, owner_id: str) -> RunCheckpoint:
        """Insert a new running record already claimed by its executor."""
        ...

    def save(self, checkpoint: RunCheckpoint) -> None: ...

    def load(self, run_id: str) -> Optional[RunCheckpoint]: ...

    def delete(self, run_id: str) -> bool: ...

    def list_suspended(self) -> List[RunCheckpoint]: ...

    def list_for_user(
        self, user_id: Optional[str], limit: int = 20,
        before: Optional[Tuple[float, str]] = None,
    ) -> List[RunCheckpoint]:
        """Return newest unfinished runs; None selects only unowned records."""
        ...

    def assign_user(self, run_id: str, user_id: str) -> bool:
        """Bind an unowned record after the caller verifies authoritative ownership."""
        ...

    def claim(self, run_id: str, owner_id: str) -> Optional[RunCheckpoint]: ...

    def release_claim(
        self, run_id: str, owner_id: str, revision: int,
        checkpoint: Optional[RunCheckpoint] = None,
    ) -> bool: ...

    def complete_claim(self, run_id: str, owner_id: str, revision: int) -> bool: ...


def _validate_limit(limit: int) -> None:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 101:
        raise ValueError("Checkpoint discovery limit must be an integer between 1 and 101.")


def _replacement(checkpoint: RunCheckpoint, current: Optional[RunCheckpoint]) -> RunCheckpoint:
    stored = copy.deepcopy(checkpoint)
    stored.status = RunStatus(stored.status)
    if current is not None:
        if stored.user_id is not None and stored.user_id != current.user_id:
            raise ValueError(
                "Cannot change a checkpoint's user_id; use assign_user for unowned runs."
            )
        stored.user_id = current.user_id
        stored.created_at = current.created_at
        stored.revision = current.revision
    stored.updated_at = time.time()
    return stored


class InMemoryCheckpointStore:
    """Zero-dependency reference implementation, and what tests use."""

    def __init__(self) -> None:
        self._runs: Dict[str, RunCheckpoint] = {}
        self._lock = threading.RLock()

    def create_running(self, checkpoint: RunCheckpoint, owner_id: str) -> RunCheckpoint:
        if not owner_id:
            raise ValueError("A checkpoint claim requires an owner_id.")
        with self._lock:
            if checkpoint.run_id in self._runs:
                raise ValueError("A checkpoint with this run_id already exists.")
            stored = _replacement(checkpoint, None)
            stored.status = RunStatus.RUNNING
            stored.claim_owner = owner_id
            stored.revision = 1
            self._runs[stored.run_id] = stored
            return copy.deepcopy(stored)

    def save(self, checkpoint: RunCheckpoint) -> None:
        with self._lock:
            current = self._runs.get(checkpoint.run_id)
            if current is not None and current.claim_owner is not None:
                raise RuntimeError("Cannot overwrite a claimed checkpoint.")
            stored = _replacement(checkpoint, current)
            checkpoint.updated_at = stored.updated_at
            stored.claim_owner = None
            stored.revision = current.revision if current is not None else 0
            self._runs[checkpoint.run_id] = stored

    def load(self, run_id: str) -> Optional[RunCheckpoint]:
        with self._lock:
            item = self._runs.get(run_id)
            return copy.deepcopy(item) if item is not None else None

    def delete(self, run_id: str) -> bool:
        with self._lock:
            current = self._runs.get(run_id)
            if current is not None and current.claim_owner is not None:
                return False
            return self._runs.pop(run_id, None) is not None

    def list_suspended(self) -> List[RunCheckpoint]:
        with self._lock:
            return copy.deepcopy(
                sorted(
                    (item for item in self._runs.values()
                     if item.status == RunStatus.SUSPENDED and item.claim_owner is None),
                    key=lambda item: item.created_at,
                )
            )

    def list_for_user(
        self, user_id: Optional[str], limit: int = 20,
        before: Optional[Tuple[float, str]] = None,
    ) -> List[RunCheckpoint]:
        _validate_limit(limit)
        with self._lock:
            items = (
                item for item in self._runs.values()
                if item.user_id == user_id
                and (before is None or (item.created_at, item.run_id) < before)
            )
            return copy.deepcopy(sorted(
                items, key=lambda item: (item.created_at, item.run_id), reverse=True,
            )[:limit])

    def assign_user(self, run_id: str, user_id: str) -> bool:
        if not user_id:
            raise ValueError("Assigning a checkpoint requires a user_id.")
        with self._lock:
            current = self._runs.get(run_id)
            if current is None or current.user_id is not None:
                return False
            current.user_id = user_id
            return True

    def claim(self, run_id: str, owner_id: str) -> Optional[RunCheckpoint]:
        if not owner_id:
            raise ValueError("A checkpoint claim requires an owner_id.")
        with self._lock:
            current = self._runs.get(run_id)
            if (
                current is None or current.claim_owner is not None
                or current.status != RunStatus.SUSPENDED
            ):
                return None
            current.claim_owner = owner_id
            current.revision += 1
            current.updated_at = time.time()
            return copy.deepcopy(current)

    def release_claim(
        self, run_id: str, owner_id: str, revision: int,
        checkpoint: Optional[RunCheckpoint] = None,
    ) -> bool:
        if not owner_id:
            return False
        if checkpoint is not None and checkpoint.run_id != run_id:
            raise ValueError("A replacement checkpoint must keep its run_id.")
        with self._lock:
            current = self._runs.get(run_id)
            if (
                current is None
                or current.claim_owner != owner_id
                or current.revision != revision
            ):
                return False
            replacement = (
                _replacement(checkpoint, current) if checkpoint is not None else current
            )
            replacement.claim_owner = None
            replacement.revision = revision
            replacement.created_at = current.created_at
            replacement.updated_at = time.time()
            self._runs[run_id] = replacement
            return True

    def complete_claim(self, run_id: str, owner_id: str, revision: int) -> bool:
        if not owner_id:
            return False
        with self._lock:
            current = self._runs.get(run_id)
            if (
                current is None
                or current.claim_owner != owner_id
                or current.revision != revision
            ):
                return False
            del self._runs[run_id]
            return True


class SQLiteCheckpointStore:
    """SQLite source of truth with conditional, cross-process ownership."""

    def __init__(self, db_path: str) -> None:
        if db_path == ":memory:":
            self.db_path = db_path
        else:
            path = Path(db_path).expanduser().resolve()
            path.parent.mkdir(parents=True, exist_ok=True)
            self.db_path = str(path)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock, self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL")
            # Serialize migrations as well as claims across connections.
            self._conn.execute("BEGIN IMMEDIATE")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS run_checkpoints (
                    run_id TEXT PRIMARY KEY,
                    conversation_id TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    checkpoint_json TEXT NOT NULL,
                    claim_owner TEXT,
                    revision INTEGER NOT NULL DEFAULT 0,
                    user_id TEXT,
                    status TEXT NOT NULL DEFAULT 'suspended'
                )
                """
            )
            columns = {
                row["name"]
                for row in self._conn.execute("PRAGMA table_info(run_checkpoints)")
            }
            if "claim_owner" not in columns:
                self._conn.execute("ALTER TABLE run_checkpoints ADD COLUMN claim_owner TEXT")
            if "revision" not in columns:
                self._conn.execute(
                    "ALTER TABLE run_checkpoints ADD COLUMN revision INTEGER NOT NULL DEFAULT 0"
                )
            if "user_id" not in columns:
                self._conn.execute("ALTER TABLE run_checkpoints ADD COLUMN user_id TEXT")
            if "status" not in columns:
                self._conn.execute(
                    "ALTER TABLE run_checkpoints ADD COLUMN status TEXT NOT NULL DEFAULT 'suspended'"
                )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_checkpoints_created "
                "ON run_checkpoints(created_at)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_checkpoints_user_created_run "
                "ON run_checkpoints(user_id, created_at DESC, run_id DESC)"
            )

    def create_running(self, checkpoint: RunCheckpoint, owner_id: str) -> RunCheckpoint:
        if not owner_id:
            raise ValueError("A checkpoint claim requires an owner_id.")
        stored = _replacement(checkpoint, None)
        stored.status = RunStatus.RUNNING
        stored.claim_owner = owner_id
        stored.revision = 1
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "INSERT INTO run_checkpoints "
                "(run_id, conversation_id, created_at, updated_at, checkpoint_json, "
                "claim_owner, revision, user_id, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(run_id) DO NOTHING",
                (
                    stored.run_id, stored.conversation_id, stored.created_at,
                    stored.updated_at, json.dumps(stored.to_record(), ensure_ascii=False),
                    stored.claim_owner, stored.revision, stored.user_id, stored.status.value,
                ),
            )
            if cursor.rowcount == 0:
                raise ValueError("A checkpoint with this run_id already exists.")
        return stored

    def save(self, checkpoint: RunCheckpoint) -> None:
        with self._lock, self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            row = self._conn.execute(
                "SELECT * FROM run_checkpoints WHERE run_id = ?", (checkpoint.run_id,),
            ).fetchone()
            current = self._decode(row) if row else None
            if current is not None and current.claim_owner is not None:
                raise RuntimeError("Cannot overwrite a claimed checkpoint.")
            stored = _replacement(checkpoint, current)
            stored.claim_owner = None
            stored.revision = current.revision if current is not None else 0
            checkpoint.updated_at = stored.updated_at
            self._conn.execute(
                "INSERT INTO run_checkpoints "
                "(run_id, conversation_id, created_at, updated_at, checkpoint_json, user_id, status) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(run_id) DO UPDATE SET "
                "conversation_id=excluded.conversation_id, "
                "updated_at=excluded.updated_at, "
                "checkpoint_json=excluded.checkpoint_json, "
                "status=excluded.status "
                "WHERE run_checkpoints.claim_owner IS NULL",
                (
                    stored.run_id, stored.conversation_id, stored.created_at,
                    stored.updated_at, json.dumps(stored.to_record(), ensure_ascii=False),
                    stored.user_id, stored.status.value,
                ),
            )

    def load(self, run_id: str) -> Optional[RunCheckpoint]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM run_checkpoints WHERE run_id = ?", (run_id,)
            ).fetchone()
        return self._decode(row) if row else None

    def delete(self, run_id: str) -> bool:
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "DELETE FROM run_checkpoints WHERE run_id = ? AND claim_owner IS NULL",
                (run_id,),
            )
            return cursor.rowcount > 0

    def list_suspended(self) -> List[RunCheckpoint]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM run_checkpoints "
                "WHERE status = ? AND claim_owner IS NULL ORDER BY created_at",
                (RunStatus.SUSPENDED.value,),
            ).fetchall()
        return [self._decode(row) for row in rows]

    def list_for_user(
        self, user_id: Optional[str], limit: int = 20,
        before: Optional[Tuple[float, str]] = None,
    ) -> List[RunCheckpoint]:
        _validate_limit(limit)
        query = "SELECT * FROM run_checkpoints WHERE user_id IS ?"
        parameters: List[Any] = [user_id]
        if before is not None:
            query += " AND (created_at, run_id) < (?, ?)"
            parameters.extend(before)
        query += " ORDER BY created_at DESC, run_id DESC LIMIT ?"
        parameters.append(limit)
        with self._lock:
            rows = self._conn.execute(query, parameters).fetchall()
        return [self._decode(row) for row in rows]

    def assign_user(self, run_id: str, user_id: str) -> bool:
        if not user_id:
            raise ValueError("Assigning a checkpoint requires a user_id.")
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "UPDATE run_checkpoints SET user_id = ? WHERE run_id = ? AND user_id IS NULL",
                (user_id, run_id),
            )
            return cursor.rowcount > 0

    @staticmethod
    def _decode(row: sqlite3.Row) -> RunCheckpoint:
        checkpoint = RunCheckpoint.from_record(json.loads(row["checkpoint_json"]))
        checkpoint.claim_owner = row["claim_owner"]
        checkpoint.revision = row["revision"]
        checkpoint.user_id = row["user_id"]
        checkpoint.status = RunStatus(row["status"])
        checkpoint.created_at = row["created_at"]
        checkpoint.updated_at = row["updated_at"]
        return checkpoint

    def claim(self, run_id: str, owner_id: str) -> Optional[RunCheckpoint]:
        if not owner_id:
            raise ValueError("A checkpoint claim requires an owner_id.")
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "UPDATE run_checkpoints SET claim_owner = ?, revision = revision + 1, "
                "updated_at = ? WHERE run_id = ? AND claim_owner IS NULL AND status = ?",
                (owner_id, time.time(), run_id, RunStatus.SUSPENDED.value),
            )
            if cursor.rowcount == 0:
                return None
            row = self._conn.execute(
                "SELECT * FROM run_checkpoints WHERE run_id = ?", (run_id,)
            ).fetchone()
            return self._decode(row)

    def release_claim(
        self, run_id: str, owner_id: str, revision: int,
        checkpoint: Optional[RunCheckpoint] = None,
    ) -> bool:
        if not owner_id:
            return False
        if checkpoint is not None and checkpoint.run_id != run_id:
            raise ValueError("A replacement checkpoint must keep its run_id.")
        updated_at = time.time()
        with self._lock, self._conn:
            if checkpoint is None:
                cursor = self._conn.execute(
                    "UPDATE run_checkpoints SET claim_owner = NULL, updated_at = ? "
                    "WHERE run_id = ? AND claim_owner = ? AND revision = ?",
                    (updated_at, run_id, owner_id, revision),
                )
            else:
                self._conn.execute("BEGIN IMMEDIATE")
                row = self._conn.execute(
                    "SELECT * FROM run_checkpoints "
                    "WHERE run_id = ? AND claim_owner = ? AND revision = ?",
                    (run_id, owner_id, revision),
                ).fetchone()
                if row is None:
                    return False
                replacement = _replacement(checkpoint, self._decode(row))
                replacement.claim_owner = None
                replacement.updated_at = updated_at
                payload = json.dumps(replacement.to_record(), ensure_ascii=False)
                cursor = self._conn.execute(
                    "UPDATE run_checkpoints SET claim_owner = NULL, updated_at = ?, "
                    "conversation_id = ?, checkpoint_json = ?, status = ? "
                    "WHERE run_id = ? AND claim_owner = ? AND revision = ?",
                    (
                        updated_at, replacement.conversation_id, payload, replacement.status.value,
                        run_id, owner_id, revision,
                    ),
                )
            return cursor.rowcount > 0

    def complete_claim(self, run_id: str, owner_id: str, revision: int) -> bool:
        if not owner_id:
            return False
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "DELETE FROM run_checkpoints "
                "WHERE run_id = ? AND claim_owner = ? AND revision = ?",
                (run_id, owner_id, revision),
            )
            return cursor.rowcount > 0

    def close(self) -> None:
        with self._lock:
            self._conn.close()
