"""Storage configuration changes must preserve recoverable tenant workspaces."""

from __future__ import annotations

import threading

import pytest

from agent.errors import RecoverableToolError
from agent.sandbox import InMemorySandboxProvider, InMemorySandboxStore, SandboxManager
from agent.sandbox.store import SandboxState, SQLiteSandboxStore


@pytest.mark.parametrize("sqlite", [False, True])
def test_storage_change_restores_idle_lease_without_running_or_deleting_existing_files(tmp_path, monkeypatch, sqlite):
    class ChangingStorage(InMemorySandboxProvider):
        changed = False
        killed = False

        def validate_workspace(self, record):
            if self.changed:
                raise RecoverableToolError("Storage configuration changed.")

        def kill(self, remote):
            self.killed = True
            super().kill(remote)

    backend = ChangingStorage()
    store = SQLiteSandboxStore(str(tmp_path / "sandbox.sqlite")) if sqlite else InMemorySandboxStore()
    manager = SandboxManager(store, backend, execution_seconds=2, request_timeout=0.02, start_reaper=False)
    try:
        manager.execute("alice", "write_file", {"path": "saved.txt", "content": "must survive"})
        original = store.get("alice")
        backend.changed = True

        def unexpected(self):
            raise AssertionError("Changed storage must be rejected before starting execution.")

        with monkeypatch.context() as patch:
            patch.setattr(threading.Thread, "start", unexpected)
            with pytest.raises(RecoverableToolError, match="configuration changed"):
                manager.execute("alice", "python", {"code": "pass"})
        saved = store.get("alice")
        assert saved.state == SandboxState.IDLE
        assert saved.sandbox_id == original.sandbox_id
        assert saved.remote == original.remote
        assert not backend.killed
        backend.changed = False
        assert manager.execute("alice", "read_file", {"path": "saved.txt"})["stdout"] == "must survive"
    finally:
        manager.close()


def test_workspace_validation_failure_releases_a_new_unprovisioned_slot():
    class InvalidStorage(InMemorySandboxProvider):
        def validate_workspace(self, record):
            raise RecoverableToolError("Storage unavailable.")

    backend = InvalidStorage()
    store = InMemorySandboxStore()
    manager = SandboxManager(store, backend, max_active=1, start_reaper=False)
    try:
        with pytest.raises(RecoverableToolError, match="Storage unavailable"):
            manager.execute("alice", "python", {"code": "pass"})
        assert store.get("alice") is None
        assert not backend.sandboxes
        assert store.reserve("bob", 1, 1)
    finally:
        manager.close()
