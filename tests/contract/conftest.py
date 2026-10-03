"""Backend registry for the store contract suites in this directory.

Each suite states what an ``AuthStore``, ``JobStore``, ``CheckpointStore`` or
``SandboxStore`` must guarantee, independent of implementation. A new backend
joins every suite by adding one entry to ``BACKENDS`` below; nothing else in
this directory names a concrete store class.

Fixtures hand tests an *opener*, not a store. Calling it returns a handle onto
one shared storage location. For SQLite every call opens a new connection to
the same file, which is how a second server process sees the data, so the
cross-handle tests below exercise the locking that ``BEGIN IMMEDIATE`` provides
today and that a server database must provide through row locks or
serializable transactions. The in-memory stores have no second handle to
offer, so their opener returns the one shared instance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List

import pytest

from agent.auth import InMemoryAuthStore, SQLiteAuthStore
from agent.jobs.store import InMemoryJobStore, SQLiteJobStore
from agent.sandbox.store import InMemorySandboxStore, SQLiteSandboxStore
from agent.state.checkpoints import InMemoryCheckpointStore, SQLiteCheckpointStore
from app.storage import close_store

Factory = Callable[[Path], Callable[[], Any]]


def _shared(instance: Any) -> Callable[[], Any]:
    return lambda: instance


def _file(cls: type) -> Factory:
    return lambda path: (lambda: cls(str(path)))


BACKENDS: Dict[str, Dict[str, Factory]] = {
    "memory": {
        "auth": lambda _path: _shared(InMemoryAuthStore()),
        "jobs": lambda _path: _shared(InMemoryJobStore()),
        "checkpoints": lambda _path: _shared(InMemoryCheckpointStore()),
        "sandbox": lambda _path: _shared(InMemorySandboxStore()),
    },
    "sqlite": {
        "auth": _file(SQLiteAuthStore),
        "jobs": _file(SQLiteJobStore),
        "checkpoints": _file(SQLiteCheckpointStore),
        "sandbox": _file(SQLiteSandboxStore),
    },
}


class Opener:
    """Opens handles onto one storage location and closes them all at teardown."""

    def __init__(self, backend: str, factory: Callable[[], Any]) -> None:
        self.backend = backend
        self._factory = factory
        self._handles: List[Any] = []

    def __call__(self) -> Any:
        handle = self._factory()
        self._handles.append(handle)
        return handle

    def close(self) -> None:
        for handle in {id(item): item for item in self._handles}.values():
            close_store(handle)


def _opener_fixture(kind: str):
    @pytest.fixture(params=sorted(BACKENDS))
    def fixture(request, tmp_path):
        opener = Opener(request.param, BACKENDS[request.param][kind](tmp_path / f"{kind}.sqlite"))
        yield opener
        opener.close()

    return fixture


open_auth = _opener_fixture("auth")
open_jobs = _opener_fixture("jobs")
open_checkpoints = _opener_fixture("checkpoints")
open_sandbox = _opener_fixture("sandbox")
