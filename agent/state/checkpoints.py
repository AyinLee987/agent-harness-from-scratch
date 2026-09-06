"""Durable storage for suspended runs and exclusive resume ownership.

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
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol


@dataclass
class RunCheckpoint:
    """One suspended or exclusively claimed run."""

    run_id: str
    task: str
    checkpoint: Dict[str, Any]
    pending_job_ids: List[str] = field(default_factory=list)
    conversation_id: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    claim_owner: Optional[str] = None
    revision: int = 0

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
        }

    @classmethod
    def from_record(cls, record: Dict[str, Any]) -> "RunCheckpoint":
        return cls(
            run_id=str(record["run_id"]),
            task=str(record.get("task") or ""),
            checkpoint=dict(record.get("checkpoint") or {}),
            pending_job_ids=list(record.get("pending_job_ids") or []),
            conversation_id=record.get("conversation_id"),
            created_at=float(record.get("created_at") or time.time()),
            updated_at=float(record.get("updated_at") or time.time()),
            claim_owner=record.get("claim_owner"),
            revision=int(record.get("revision") or 0),
        )


class CheckpointStore(Protocol):
    def save(self, checkpoint: RunCheckpoint) -> None: ...

    def load(self, run_id: str) -> Optional[RunCheckpoint]: ...

    def delete(self, run_id: str) -> bool: ...

    def list_suspended(self) -> List[RunCheckpoint]: ...

    def claim(self, run_id: str, owner_id: str) -> Optional[RunCheckpoint]: ...

    def release_claim(
        self, run_id: str, owner_id: str, revision: int,
        checkpoint: Optional[RunCheckpoint] = None,
    ) -> bool: ...

    def complete_claim(self, run_id: str, owner_id: str, revision: int) -> bool: ...


class InMemoryCheckpointStore:
    """Zero-dependency reference implementation, and what tests use."""

    def __init__(self) -> None:
        self._runs: Dict[str, RunCheckpoint] = {}
        self._lock = threading.RLock()

    def save(self, checkpoint: RunCheckpoint) -> None:
        with self._lock:
            current = self._runs.get(checkpoint.run_id)
            if current is not None and current.claim_owner is not None:
                raise RuntimeError("Cannot overwrite a claimed checkpoint.")
            checkpoint.updated_at = time.time()
            stored = copy.deepcopy(checkpoint)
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
                    (item for item in self._runs.values() if item.claim_owner is None),
                    key=lambda item: item.created_at,
                )
            )

    def claim(self, run_id: str, owner_id: str) -> Optional[RunCheckpoint]:
        if not owner_id:
            raise ValueError("A checkpoint claim requires an owner_id.")
        with self._lock:
            current = self._runs.get(run_id)
            if current is None or current.claim_owner is not None:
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
            replacement = copy.deepcopy(checkpoint) if checkpoint is not None else current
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
                    revision INTEGER NOT NULL DEFAULT 0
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
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_checkpoints_created "
                "ON run_checkpoints(created_at)"
            )

    def save(self, checkpoint: RunCheckpoint) -> None:
        checkpoint.updated_at = time.time()
        payload = json.dumps(checkpoint.to_record(), ensure_ascii=False)
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "INSERT INTO run_checkpoints "
                "(run_id, conversation_id, created_at, updated_at, checkpoint_json) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(run_id) DO UPDATE SET "
                "conversation_id=excluded.conversation_id, "
                "updated_at=excluded.updated_at, "
                "checkpoint_json=excluded.checkpoint_json "
                "WHERE run_checkpoints.claim_owner IS NULL",
                (
                    checkpoint.run_id,
                    checkpoint.conversation_id,
                    checkpoint.created_at,
                    checkpoint.updated_at,
                    payload,
                ),
            )
            if cursor.rowcount == 0:
                raise RuntimeError("Cannot overwrite a claimed checkpoint.")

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
                "SELECT * FROM run_checkpoints WHERE claim_owner IS NULL ORDER BY created_at"
            ).fetchall()
        return [self._decode(row) for row in rows]

    @staticmethod
    def _decode(row: sqlite3.Row) -> RunCheckpoint:
        checkpoint = RunCheckpoint.from_record(json.loads(row["checkpoint_json"]))
        checkpoint.claim_owner = row["claim_owner"]
        checkpoint.revision = row["revision"]
        checkpoint.created_at = row["created_at"]
        checkpoint.updated_at = row["updated_at"]
        return checkpoint

    def claim(self, run_id: str, owner_id: str) -> Optional[RunCheckpoint]:
        if not owner_id:
            raise ValueError("A checkpoint claim requires an owner_id.")
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "UPDATE run_checkpoints SET claim_owner = ?, revision = revision + 1, "
                "updated_at = ? WHERE run_id = ? AND claim_owner IS NULL",
                (owner_id, time.time(), run_id),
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
                payload = json.dumps(checkpoint.to_record(), ensure_ascii=False)
                cursor = self._conn.execute(
                    "UPDATE run_checkpoints SET claim_owner = NULL, updated_at = ?, "
                    "conversation_id = ?, checkpoint_json = ? "
                    "WHERE run_id = ? AND claim_owner = ? AND revision = ?",
                    (
                        updated_at, checkpoint.conversation_id, payload,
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
