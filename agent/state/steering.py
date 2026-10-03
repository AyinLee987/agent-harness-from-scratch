"""Keep accepted user additions durable and serialize acceptance with completion.

The queue owns delivery status, while the run context owns its replay cursor.
Reading an addition never consumes it: a saved checkpoint may predate delivery
even when the queue already records that a model has seen the addition.
"""

from __future__ import annotations

import copy
import json
import sqlite3
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Protocol


MAX_STEERING_TEXT_CHARS = 16_000
MAX_STEERING_ITEMS = 256


class SteeringStatus(str, Enum):
    QUEUED = "queued"
    SUBMITTED = "submitted"
    UNPROCESSED = "unprocessed"


class SteeringRunStatus(str, Enum):
    RUNNING = "running"
    FINISHED = "finished"
    CLOSED = "closed"


class SteeringNotFoundError(KeyError):
    """The request id has no registered queue."""


class SteeringOwnershipError(PermissionError):
    """The queue belongs to another user."""


class SteeringClosedError(RuntimeError):
    """The run has already committed its terminal outcome."""


class SteeringStore(Protocol):
    def register(self, request_run_id: str, user_id: Optional[str] = None) -> None: ...

    def enqueue(
        self, request_run_id: str, submission_id: str, text: str,
        user_id: Optional[str] = None,
    ) -> Dict[str, Any]: ...

    def pending(self, request_run_id: str, after: int) -> List[Dict[str, Any]]: ...

    def mark_submitted(self, request_run_id: str, through: int) -> None: ...

    def try_finish(self, request_run_id: str, through: int) -> bool: ...

    def close(self, request_run_id: Optional[str] = None, reason: str = "closed") -> None: ...

    def snapshot(
        self, request_run_id: str, user_id: Optional[str] = None,
    ) -> Dict[str, Any]: ...


def _validate_id(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip() or len(value) > 128:
        raise ValueError(f"{name} must be a non-empty string of at most 128 characters.")


def _validate_cursor(value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("Steering cursor must be a non-negative integer.")


def _new_run(request_run_id: str, user_id: Optional[str]) -> Dict[str, Any]:
    _validate_id(request_run_id, "request_run_id")
    return {
        "request_run_id": request_run_id, "user_id": user_id,
        "status": SteeringRunStatus.RUNNING.value, "reason": None,
        "instruction_version": 0, "items": [],
    }


def _check_owner(run: Dict[str, Any], user_id: Optional[str]) -> None:
    if run.get("user_id") != user_id:
        raise SteeringOwnershipError("This run belongs to another user.")


def _enqueue(
    run: Dict[str, Any], submission_id: str, text: str, user_id: Optional[str],
) -> Dict[str, Any]:
    _check_owner(run, user_id)
    _validate_id(submission_id, "submission_id")
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_STEERING_TEXT_CHARS:
        raise ValueError(
            f"Steering text must be non-empty and at most {MAX_STEERING_TEXT_CHARS} characters."
        )
    for item in run["items"]:
        if item["submission_id"] == submission_id:
            if item["text"] != text:
                raise ValueError("submission_id was already used for different steering text.")
            return copy.deepcopy(item)
    if run["status"] != SteeringRunStatus.RUNNING.value:
        raise SteeringClosedError("This run has ended and cannot accept steering.")
    if len(run["items"]) >= MAX_STEERING_ITEMS:
        raise ValueError(f"A run accepts at most {MAX_STEERING_ITEMS} steering additions.")
    sequence = len(run["items"]) + 1
    item = {
        "request_run_id": run["request_run_id"], "submission_id": submission_id,
        "sequence": sequence, "text": text, "status": SteeringStatus.QUEUED.value,
        "instruction_version": sequence,
    }
    run["items"].append(item)
    return copy.deepcopy(item)


def _mark_submitted(run: Dict[str, Any], through: int) -> None:
    _validate_cursor(through)
    if through > len(run["items"]):
        raise ValueError("Steering cursor is ahead of the accepted queue.")
    if run["status"] != SteeringRunStatus.RUNNING.value:
        return
    for item in run["items"]:
        if item["sequence"] <= through:
            item["status"] = SteeringStatus.SUBMITTED.value
    run["instruction_version"] = max(run["instruction_version"], through)


def _close_run(run: Dict[str, Any], reason: str, status: SteeringRunStatus) -> None:
    if run["status"] != SteeringRunStatus.RUNNING.value:
        return
    run["status"] = status.value
    run["reason"] = reason
    for item in run["items"]:
        if item["status"] == SteeringStatus.QUEUED.value:
            item["status"] = SteeringStatus.UNPROCESSED.value
            item["reason"] = reason


def _try_finish(run: Dict[str, Any], through: int) -> bool:
    _validate_cursor(through)
    if run["status"] != SteeringRunStatus.RUNNING.value:
        return run["status"] == SteeringRunStatus.FINISHED.value
    if len(run["items"]) > through:
        return False
    _close_run(run, "finished", SteeringRunStatus.FINISHED)
    return True


def _snapshot(run: Dict[str, Any], user_id: Optional[str]) -> Dict[str, Any]:
    _check_owner(run, user_id)
    return {key: copy.deepcopy(value) for key, value in run.items() if key != "user_id"}


class InMemorySteeringStore:
    """A lock protects the same atomic transitions as the durable store."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._runs: Dict[str, Dict[str, Any]] = {}

    def _run(self, request_run_id: str) -> Dict[str, Any]:
        if request_run_id not in self._runs:
            raise SteeringNotFoundError(request_run_id)
        return self._runs[request_run_id]

    def register(self, request_run_id: str, user_id: Optional[str] = None) -> None:
        with self._lock:
            if request_run_id in self._runs:
                _check_owner(self._runs[request_run_id], user_id)
            else:
                self._runs[request_run_id] = _new_run(request_run_id, user_id)

    def enqueue(
        self, request_run_id: str, submission_id: str, text: str,
        user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            return _enqueue(self._run(request_run_id), submission_id, text, user_id)

    def pending(self, request_run_id: str, after: int) -> List[Dict[str, Any]]:
        _validate_cursor(after)
        with self._lock:
            return copy.deepcopy([
                item for item in self._run(request_run_id)["items"] if item["sequence"] > after
            ])

    def mark_submitted(self, request_run_id: str, through: int) -> None:
        with self._lock:
            _mark_submitted(self._run(request_run_id), through)

    def try_finish(self, request_run_id: str, through: int) -> bool:
        with self._lock:
            return _try_finish(self._run(request_run_id), through)

    def close(self, request_run_id: Optional[str] = None, reason: str = "closed") -> None:
        if request_run_id is not None:
            with self._lock:
                _close_run(self._run(request_run_id), reason, SteeringRunStatus.CLOSED)

    def snapshot(
        self, request_run_id: str, user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            return _snapshot(self._run(request_run_id), user_id)


class SQLiteSteeringStore:
    """Serialize queue writes across connections before acknowledging acceptance."""

    def __init__(self, path: str) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False, timeout=30)
        with self._lock, self._conn:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS steering_runs ("
                "request_run_id TEXT PRIMARY KEY, user_id TEXT, status TEXT NOT NULL, "
                "payload TEXT NOT NULL)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS steering_runs_owner ON steering_runs(user_id, status)"
            )

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise

    def _run(self, request_run_id: str) -> Dict[str, Any]:
        row = self._conn.execute(
            "SELECT payload FROM steering_runs WHERE request_run_id = ?", (request_run_id,),
        ).fetchone()
        if row is None:
            raise SteeringNotFoundError(request_run_id)
        run = json.loads(row[0])
        run.setdefault("instruction_version", 0)
        run.setdefault("reason", None)
        return run

    def _save(self, run: Dict[str, Any]) -> None:
        self._conn.execute(
            "INSERT INTO steering_runs(request_run_id, user_id, status, payload) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(request_run_id) DO UPDATE SET status=excluded.status, payload=excluded.payload",
            (run["request_run_id"], run["user_id"], run["status"], json.dumps(run, ensure_ascii=False)),
        )

    def register(self, request_run_id: str, user_id: Optional[str] = None) -> None:
        _validate_id(request_run_id, "request_run_id")
        with self._transaction():
            try:
                run = self._run(request_run_id)
            except SteeringNotFoundError:
                self._save(_new_run(request_run_id, user_id))
            else:
                _check_owner(run, user_id)

    def enqueue(
        self, request_run_id: str, submission_id: str, text: str,
        user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._transaction():
            run = self._run(request_run_id)
            receipt = _enqueue(run, submission_id, text, user_id)
            self._save(run)
            return receipt

    def pending(self, request_run_id: str, after: int) -> List[Dict[str, Any]]:
        _validate_cursor(after)
        with self._lock:
            return [item for item in self._run(request_run_id)["items"] if item["sequence"] > after]

    def mark_submitted(self, request_run_id: str, through: int) -> None:
        with self._transaction():
            run = self._run(request_run_id)
            _mark_submitted(run, through)
            self._save(run)

    def try_finish(self, request_run_id: str, through: int) -> bool:
        with self._transaction():
            run = self._run(request_run_id)
            finished = _try_finish(run, through)
            if finished:
                self._save(run)
            return finished

    def close(self, request_run_id: Optional[str] = None, reason: str = "closed") -> None:
        if request_run_id is None:
            with self._lock:
                self._conn.close()
            return
        with self._transaction():
            run = self._run(request_run_id)
            _close_run(run, reason, SteeringRunStatus.CLOSED)
            self._save(run)

    def snapshot(
        self, request_run_id: str, user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            return _snapshot(self._run(request_run_id), user_id)


@dataclass(frozen=True)
class Steering:
    store: SteeringStore
    request_run_id: str


_steering: ContextVar[Optional[Steering]] = ContextVar("steering", default=None)


def get_steering() -> Optional[Steering]:
    return _steering.get()


@contextmanager
def use_steering(binding: Optional[Steering]) -> Iterator[Optional[Steering]]:
    token = _steering.set(binding)
    try:
        yield binding
    finally:
        _steering.reset(token)
