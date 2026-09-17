"""Reserve tenant sandboxes atomically before contacting a remote provider.

A stopping or uncertain creation still occupies capacity. Only confirmed remote
deletion releases it; elapsed lease time alone is never evidence of termination.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Tuple

from ..errors import RecoverableToolError


class SandboxState(str, Enum):
    CREATING = "creating"
    RUNNING = "running"
    IDLE = "idle"
    STOPPING = "stopping"


@dataclass
class SandboxRecord:
    sandbox_id: str
    user_id: str
    lease_id: str
    state: SandboxState
    expires_at: float
    remote: Dict[str, Any] = field(default_factory=dict, repr=False)
    session_id: str = "default"

    def public(self) -> Dict[str, Any]:
        return {"sandbox_id": self.sandbox_id, "state": self.state.value,
                "expires_at": self.expires_at, "session_id": self.session_id}


class SandboxStore(Protocol):
    def reserve(self, user_id: str, capacity: int, duration: float, *,
                session_id: str = "default") -> SandboxRecord: ...
    def get(self, user_id: str, *, session_id: str = "default") -> Optional[SandboxRecord]: ...
    def attach(self, record: SandboxRecord, remote: Dict[str, Any]) -> bool: ...
    def idle(self, record: SandboxRecord, duration: float) -> bool: ...
    def stop(self, record: SandboxRecord) -> bool: ...
    def remove(self, record: SandboxRecord) -> bool: ...
    def expired(self) -> List[SandboxRecord]: ...
    def close(self) -> None: ...


def _reserve(existing: Optional[SandboxRecord], user_id: str, capacity: int,
             count: int, duration: float, session_id: str = "default") -> SandboxRecord:
    if existing is not None and existing.state != SandboxState.IDLE:
        raise RecoverableToolError("Your sandbox is busy or awaiting cleanup. Try again later.")
    if existing is None and count >= capacity:
        raise RecoverableToolError("Sandbox capacity is full. Try again later.")
    return SandboxRecord(
        sandbox_id=existing.sandbox_id if existing else uuid.uuid4().hex[:12],
        user_id=user_id, session_id=session_id, lease_id=uuid.uuid4().hex[:12],
        state=SandboxState.RUNNING if existing else SandboxState.CREATING,
        expires_at=time.time() + duration,
        remote=dict(existing.remote) if existing else {},
    )


class InMemorySandboxStore:
    def __init__(self) -> None:
        self._records: Dict[Tuple[str, str], SandboxRecord] = {}
        self._lock = threading.RLock()

    def get(self, user_id: str, *, session_id: str = "default") -> Optional[SandboxRecord]:
        with self._lock:
            item = self._records.get((user_id, session_id))
            return replace(item, remote=dict(item.remote)) if item else None

    def reserve(self, user_id: str, capacity: int, duration: float, *,
                session_id: str = "default") -> SandboxRecord:
        with self._lock:
            item = _reserve(self._records.get((user_id, session_id)), user_id, capacity, len(self._records), duration, session_id)
            self._records[(user_id, session_id)] = item
            return replace(item, remote=dict(item.remote))

    def _change(self, record: SandboxRecord, action: str, remote: Optional[Dict[str, Any]] = None,
                duration: float = 0) -> bool:
        with self._lock:
            item = self._records.get((record.user_id, record.session_id))
            if item is None or (item.sandbox_id, item.lease_id) != (record.sandbox_id, record.lease_id):
                return False
            if action == "attach":
                item.remote = dict(remote or {})
                if item.state != SandboxState.STOPPING:
                    item.state = SandboxState.RUNNING
            elif action == "idle":
                if item.state == SandboxState.STOPPING:
                    return False
                item.state = SandboxState.IDLE
                item.expires_at = time.time() + duration
            elif action == "stop":
                item.state = SandboxState.STOPPING
            elif action == "remove":
                del self._records[(record.user_id, record.session_id)]
            return True

    def attach(self, record: SandboxRecord, remote: Dict[str, Any]) -> bool:
        return self._change(record, "attach", remote)

    def idle(self, record: SandboxRecord, duration: float) -> bool:
        return self._change(record, "idle", duration=duration)

    def stop(self, record: SandboxRecord) -> bool:
        return self._change(record, "stop")

    def remove(self, record: SandboxRecord) -> bool:
        return self._change(record, "remove")

    def expired(self) -> List[SandboxRecord]:
        with self._lock:
            return [replace(item, remote=dict(item.remote)) for item in self._records.values()
                    if item.state == SandboxState.STOPPING or item.expires_at <= time.time()]

    def close(self) -> None:
        pass


class SQLiteSandboxStore(InMemorySandboxStore):
    """One SQLite file coordinates quota and operation leases across processes."""

    def __init__(self, path: str) -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(path, timeout=5, check_same_thread=False)
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("BEGIN IMMEDIATE")
            columns = [row[1] for row in self._conn.execute("PRAGMA table_info(tenant_sandboxes)")]
            if columns and "session_id" not in columns:
                self._conn.execute("ALTER TABLE tenant_sandboxes RENAME TO tenant_sandboxes_legacy")
            self._conn.execute("""CREATE TABLE IF NOT EXISTS tenant_sandboxes (
                user_id TEXT NOT NULL, session_id TEXT NOT NULL, payload TEXT NOT NULL,
                PRIMARY KEY (user_id, session_id))""")
            if columns and "session_id" not in columns:
                self._conn.execute("""INSERT INTO tenant_sandboxes (user_id, session_id, payload)
                    SELECT user_id, 'default', payload FROM tenant_sandboxes_legacy""")
                self._conn.execute("DROP TABLE tenant_sandboxes_legacy")

    @staticmethod
    def _decode(payload: str) -> SandboxRecord:
        value = json.loads(payload)
        value["state"] = SandboxState(value["state"])
        return SandboxRecord(**value)

    def get(self, user_id: str, *, session_id: str = "default") -> Optional[SandboxRecord]:
        with self._lock:
            row = self._conn.execute("SELECT payload FROM tenant_sandboxes WHERE user_id=? AND session_id=?",
                                     (user_id, session_id)).fetchone()
            return self._decode(row[0]) if row else None

    def reserve(self, user_id: str, capacity: int, duration: float, *,
                session_id: str = "default") -> SandboxRecord:
        with self._lock, self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            count = self._conn.execute("SELECT count(*) FROM tenant_sandboxes").fetchone()[0]
            item = _reserve(self.get(user_id, session_id=session_id), user_id, capacity, count, duration, session_id)
            self._conn.execute("INSERT OR REPLACE INTO tenant_sandboxes VALUES (?, ?, ?)",
                               (user_id, session_id, json.dumps(asdict(item))))
            return item

    def _change(self, record: SandboxRecord, action: str, remote: Optional[Dict[str, Any]] = None,
                duration: float = 0) -> bool:
        with self._lock, self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            item = self.get(record.user_id, session_id=record.session_id)
            # Apply the same transition rules under a database write reservation.
            self._records = {(record.user_id, record.session_id): item} if item else {}
            changed = super()._change(record, action, remote, duration)
            if changed:
                if action == "remove":
                    self._conn.execute("DELETE FROM tenant_sandboxes WHERE user_id=? AND session_id=?",
                                       (record.user_id, record.session_id))
                else:
                    self._conn.execute("UPDATE tenant_sandboxes SET payload=? WHERE user_id=? AND session_id=?",
                                       (json.dumps(asdict(self._records[(record.user_id, record.session_id)])),
                                        record.user_id, record.session_id))
            self._records = {}
            return changed

    def expired(self) -> List[SandboxRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT payload FROM tenant_sandboxes").fetchall()
            items = [self._decode(row[0]) for row in rows]
            return [item for item in items if item.state == SandboxState.STOPPING or item.expires_at <= time.time()]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
