"""Memory recall keeps shared state without hiding worker cancellation."""

from __future__ import annotations

import threading
import time

import pytest

from agent.execution_control import (
    DeadlineExceeded, ExecutionCancelled, ExecutionControl, use_execution_control,
)
from agent.memory.index import InMemoryVectorIndex, VectorHit
from agent.memory.manager import MemoryManager
from agent.memory.models import MemoryKind, utc_now
from agent.memory.repository import InMemoryMemoryRepository, SQLiteMemoryRepository


class TinyEmbeddingProvider:
    model_id = "test:memory-control"
    dimension = 1

    def __init__(self, cancel_event=None):
        self.cancel_event = cancel_event
        self.calls = 0

    def embed_query(self, text):
        self.calls += 1
        if self.cancel_event is not None:
            self.cancel_event.set()
        return [1.0]


class TrackingIndex:
    def __init__(self, cancel_event=None):
        self.cancel_event = cancel_event
        self.calls = 0

    def search(self, vector, **kwargs):
        self.calls += 1
        if self.cancel_event is not None:
            self.cancel_event.set()
        return [VectorHit("first", 1.0), VectorHit("second", 0.5)]


class TrackingRepository:
    def __init__(self, cancel_event=None):
        self.cancel_event = cancel_event
        self.calls = []

    def touch_if_active(self, record_id, **kwargs):
        self.calls.append(record_id)
        if self.cancel_event is not None:
            self.cancel_event.set()
        return None


@pytest.mark.parametrize("stage", ["before", "embedding", "index", "repository"])
def test_recall_stops_before_starting_the_next_stage_after_cancellation(stage):
    cancellation = threading.Event()
    embedding = TinyEmbeddingProvider(cancellation if stage == "embedding" else None)
    index = TrackingIndex(cancellation if stage == "index" else None)
    repository = TrackingRepository(cancellation if stage == "repository" else None)
    manager = MemoryManager(embedding, vector_index=index, repository=repository)
    if stage == "before":
        cancellation.set()
    control = ExecutionControl(time.monotonic() + 10, cancellation)
    with use_execution_control(control), pytest.raises(ExecutionCancelled):
        manager.recall("stored preference")
    assert embedding.calls == (0 if stage == "before" else 1)
    assert index.calls == (1 if stage in {"index", "repository"} else 0)
    assert repository.calls == (["first"] if stage == "repository" else [])


class ObservedLock:
    def __init__(self):
        self.lock = threading.RLock()
        self.attempted = threading.Event()

    def acquire(self, *args, **kwargs):
        self.attempted.set()
        return self.lock.acquire(*args, **kwargs)

    def release(self):
        self.lock.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *args):
        self.release()


@pytest.mark.parametrize("kind", ["index", "memory", "sqlite"])
@pytest.mark.parametrize("expired", [False, True])
def test_recall_lock_wait_exits_on_cancel_or_deadline_without_releasing_owner_lock(kind, expired):
    target = (InMemoryVectorIndex() if kind == "index" else
              SQLiteMemoryRepository(":memory:") if kind == "sqlite" else
              InMemoryMemoryRepository())
    lock = ObservedLock()
    target._lock = lock
    cancellation = threading.Event()
    control = ExecutionControl(time.monotonic() + (0.2 if expired else 10), cancellation)
    errors = []

    def recall_part():
        try:
            with use_execution_control(control):
                if kind == "index":
                    target.search([1.0], limit=5)
                else:
                    target.touch_if_active("missing", accessed_at=utc_now())
        except BaseException as exc:
            errors.append(exc)

    lock.lock.acquire()
    thread = threading.Thread(target=recall_part)
    try:
        thread.start()
        assert lock.attempted.wait(1), "Recall did not use an interruptible lock acquisition."
        if not expired:
            cancellation.set()
        thread.join(1)
        assert not thread.is_alive(), "Recall remained stuck behind the shared lock."
        assert len(errors) == 1
        assert isinstance(errors[0], DeadlineExceeded if expired else ExecutionCancelled)
    finally:
        lock.lock.release()
        thread.join(1)
        if kind == "sqlite":
            target.close()


def test_vector_scan_stops_before_scoring_another_record_after_cancel(monkeypatch):
    from agent.memory import index as memory_index

    index = InMemoryVectorIndex()
    for record_id in ("first", "second"):
        index.upsert(record_id, [1.0], namespace="default", subject_id="user", kind=MemoryKind.USER_FACT)
    cancellation = threading.Event()
    calls = []

    def cancelling_cosine(left, right):
        calls.append(True)
        cancellation.set()
        return 1.0

    monkeypatch.setattr(memory_index, "_cosine", cancelling_cosine)
    with use_execution_control(ExecutionControl(time.monotonic() + 10, cancellation)):
        with pytest.raises(ExecutionCancelled):
            index.search([1.0], limit=5)
    assert len(calls) == 1