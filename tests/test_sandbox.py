"""Tenant execution reservations outlive callers until remote cleanup is known."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from agent.errors import RecoverableToolError
from agent.execution_control import DeadlineExceeded, ExecutionCancelled, ExecutionControl
from agent.sandbox.manager import SandboxManager, create_sandbox_tools
from agent.sandbox.provider import InMemorySandboxProvider, SandboxCreationRejected
from agent.sandbox.store import InMemorySandboxStore, SandboxState, SQLiteSandboxStore


def _manager(provider=None, store=None, **values):
    options = dict(max_active=2, execution_seconds=2, request_timeout=0.02, start_reaper=False)
    options.update(values)
    return SandboxManager(store or InMemorySandboxStore(), provider or InMemorySandboxProvider(), **options)


def _wait_until(predicate, timeout=2):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "Expected state transition did not finish."
        time.sleep(0.005)


@pytest.mark.parametrize("sqlite", [False, True])
def test_stale_operation_lease_cannot_overwrite_or_remove_new_owner_state(tmp_path, sqlite):
    store = SQLiteSandboxStore(str(tmp_path / "sandboxes.sqlite")) if sqlite else InMemorySandboxStore()
    try:
        old = store.reserve("alice", 2, 1)
        assert store.attach(old, {"sandboxID": "old"})
        assert store.idle(old, 1)
        current = store.reserve("alice", 2, 1)
        assert current.lease_id != old.lease_id
        assert current.sandbox_id == old.sandbox_id
        assert not store.idle(old, 999)
        assert not store.stop(old)
        assert not store.remove(old)
        assert store.stop(current)
        assert not store.idle(current, 999)
        assert store.remove(current)
        replacement = store.reserve("alice", 2, 1)
        assert replacement.sandbox_id != current.sandbox_id
        assert not store.attach(current, {"sandboxID": "stale"})
    finally:
        store.close()


@pytest.mark.parametrize("same_user", [False, True])
def test_two_sqlite_connections_reserve_user_and_global_capacity_atomically(tmp_path, same_user):
    path = str(tmp_path / "sandboxes.sqlite")
    stores = [SQLiteSandboxStore(path), SQLiteSandboxStore(path)]
    gate = threading.Barrier(2)

    def reserve(index):
        gate.wait(timeout=2)
        try:
            return stores[index].reserve("alice" if same_user else str(index), 1, 1)
        except RecoverableToolError:
            return None

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(reserve, [0, 1]))
        assert sum(item is not None for item in results) == 1
    finally:
        for store in stores:
            store.close()


def test_users_have_distinct_remote_files_and_reuse_only_their_own_workspace():
    manager = _manager()
    try:
        alice = manager.execute("alice", "write_file", {"path": "result.txt", "content": "alice"})
        bob = manager.execute("bob", "write_file", {"path": "result.txt", "content": "bob"})
        assert alice["sandbox_id"] != bob["sandbox_id"]
        assert manager.execute("alice", "read_file", {"path": "result.txt"})["stdout"] == "alice"
        assert manager.execute("bob", "read_file", {"path": "result.txt"})["stdout"] == "bob"
        assert len(manager.provider.sandboxes) == 2
        assert manager.status("unknown") is None
    finally:
        manager.close()


def test_different_users_execute_in_parallel_while_same_user_is_rejected():
    started = threading.Event()
    release = threading.Event()
    observed = set()
    observed_lock = threading.Lock()

    class BlockingProvider(InMemorySandboxProvider):
        def execute(self, remote, operation, payload, timeout):
            with observed_lock:
                observed.add(remote["metadata"]["harness_owner"])
                if len(observed) == 2:
                    started.set()
            assert release.wait(2)
            return super().execute(remote, operation, payload, timeout)

    manager = _manager(BlockingProvider())
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            alice = executor.submit(manager.execute, "alice", "python", {"code": "pass"})
            bob = executor.submit(manager.execute, "bob", "python", {"code": "pass"})
            assert started.wait(2)
            with pytest.raises(RecoverableToolError):
                manager.execute("alice", "python", {"code": "pass"})
            release.set()
            assert alice.result(timeout=2)
            assert bob.result(timeout=2)
        assert observed == {"alice", "bob"}
    finally:
        release.set()
        manager.close()


@pytest.mark.parametrize("cancel", [False, True])
def test_deadline_or_parent_cancellation_kills_remote_before_releasing_capacity(cancel):
    started = threading.Event()
    killed = threading.Event()

    class BlockUntilKilled(InMemorySandboxProvider):
        def execute(self, remote, operation, payload, timeout):
            started.set()
            assert killed.wait(2)
            return {"stdout": "late", "stderr": "", "text": "", "error": None}

        def kill(self, remote):
            super().kill(remote)
            killed.set()

    provider = BlockUntilKilled()
    manager = _manager(provider, max_active=1, execution_seconds=1 if cancel else 0.08)
    control = ExecutionControl(None if cancel else time.monotonic() + 2, threading.Event())
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(manager.execute, "alice", "python", {"code": "loop"}, control)
            assert started.wait(2)
            if cancel:
                control.cancel_event.set()
            with pytest.raises(ExecutionCancelled if cancel else DeadlineExceeded):
                future.result(timeout=2)
        _wait_until(lambda: manager.store.get("alice") is None)
        assert killed.is_set()
        assert not provider.sandboxes
        manager.store.reserve("bob", 1, 1)
    finally:
        killed.set()
        manager.close()


def test_failed_kill_retains_capacity_until_reaper_confirms_cleanup():
    class FailedCleanup(InMemorySandboxProvider):
        fail_kill = True

        def execute(self, remote, operation, payload, timeout):
            raise RuntimeError("Guest unavailable")

        def kill(self, remote):
            if self.fail_kill:
                raise TimeoutError("Delete not confirmed")
            super().kill(remote)

    provider = FailedCleanup()
    manager = _manager(provider, max_active=1)
    try:
        with pytest.raises(RecoverableToolError):
            manager.execute("alice", "python", {"code": "pass"})
        assert manager.store.get("alice").state == SandboxState.STOPPING
        with pytest.raises(RecoverableToolError):
            manager.execute("bob", "python", {"code": "pass"})
        provider.fail_kill = False
        manager.reap()
        assert manager.store.get("alice") is None
        assert not provider.sandboxes
    finally:
        manager.close()


def test_late_create_after_timeout_is_attached_and_killed_without_leaking_remote():
    started = threading.Event()
    release = threading.Event()

    class SlowCreate(InMemorySandboxProvider):
        def create(self, record):
            started.set()
            assert release.wait(2)
            return super().create(record)

    provider = SlowCreate()
    manager = _manager(provider, max_active=1, execution_seconds=0.08)
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(manager.execute, "alice", "python", {"code": "pass"})
            assert started.wait(2)
            with pytest.raises(DeadlineExceeded):
                future.result(timeout=2)
            assert manager.store.get("alice").state == SandboxState.STOPPING
            with pytest.raises(RecoverableToolError):
                manager.store.reserve("bob", 1, 1)
            release.set()
        _wait_until(lambda: manager.store.get("alice") is None)
        assert not provider.sandboxes
    finally:
        release.set()
        manager.close()


def test_confirmed_creation_rejection_releases_capacity_without_unsafe_timeout_assumption():
    class RejectedCreate(InMemorySandboxProvider):
        def create(self, record):
            raise SandboxCreationRejected("Template not found")

    manager = _manager(RejectedCreate(), max_active=1)
    try:
        with pytest.raises(RecoverableToolError):
            manager.execute("alice", "python", {"code": "pass"})
        assert manager.store.get("alice") is None
        manager.store.reserve("bob", 1, 1)
    finally:
        manager.close()


@pytest.mark.parametrize("existing", [False, True])
def test_thread_start_failure_restores_existing_idle_lease_or_releases_new_slot(monkeypatch, existing):
    manager = _manager()
    try:
        if existing:
            manager.execute("alice", "write_file", {"path": "saved.txt", "content": "saved"})

        def fail_start(self):
            raise RuntimeError("Cannot start thread")

        monkeypatch.setattr(threading.Thread, "start", fail_start)
        with pytest.raises(RuntimeError, match="Cannot start thread"):
            manager.execute("alice", "python", {"code": "pass"})
        record = manager.store.get("alice")
        assert (record is not None and record.state == SandboxState.IDLE) if existing else record is None
    finally:
        manager.close()


def test_cancellation_during_reservation_does_not_create_a_remote_after_budget_is_gone():
    cancel = threading.Event()

    class CancelDuringReserve(InMemorySandboxStore):
        def reserve(self, user_id, capacity, duration, *, session_id="default"):
            record = super().reserve(user_id, capacity, duration, session_id=session_id)
            cancel.set()
            return record

    manager = _manager(store=CancelDuringReserve())
    control = ExecutionControl(time.monotonic() + 2, cancel)
    try:
        with pytest.raises(ExecutionCancelled):
            manager.execute("alice", "python", {"code": "pass"}, control)
        _wait_until(lambda: manager.store.get("alice") is None)
        assert not manager.provider.sandboxes
    finally:
        manager.close()


def test_reference_backend_never_evaluates_user_code_on_host(tmp_path):
    marker = tmp_path / "must-not-exist.txt"
    manager = _manager()
    try:
        code = f"__import__('pathlib').Path({str(marker)!r}).write_text('unsafe')"
        result = manager.execute("alice", "python", {"code": code})
        assert "execution is disabled" in result["stdout"]
        assert not marker.exists()
    finally:
        manager.close()


@pytest.mark.parametrize("path", ["../secret", "/etc/passwd", "a/../../secret", "C:\\secret", "x\x00y", ""])
def test_invalid_paths_do_not_provision_any_sandbox(path):
    manager = _manager()
    try:
        with pytest.raises(RecoverableToolError):
            manager.execute("alice", "read_file", {"path": path})
        assert not manager.provider.sandboxes
        assert manager.store.get("alice") is None
    finally:
        manager.close()


def test_input_and_output_limits_are_enforced_and_failed_output_is_cleaned_up():
    manager = _manager(max_input_bytes=64, max_output_bytes=30)
    try:
        with pytest.raises(RecoverableToolError, match="input is too large"):
            manager.execute("alice", "python", {"code": "x" * 100})
        assert manager.store.get("alice") is None
        with pytest.raises(RecoverableToolError):
            manager.execute("alice", "python", {"code": "pass"})
        assert manager.store.get("alice") is None
        assert not manager.provider.sandboxes
    finally:
        manager.close()


def test_expired_idle_workspaces_are_removed_by_reaper():
    manager = _manager()
    try:
        manager.execute("alice", "python", {"code": "pass"})
        assert manager.store.get("alice").state == SandboxState.IDLE
        with manager.store._lock:
            manager.store._records[("alice", "default")].expires_at = time.time() - 1
        manager.reap()
        assert manager.store.get("alice") is None
        assert not manager.provider.sandboxes
    finally:
        manager.close()


def test_tools_capture_identity_without_accepting_user_id_as_a_tool_argument():
    manager = _manager()
    try:
        tools = create_sandbox_tools(manager, "alice")
        assert {item.name for item in tools} == {
            "sandbox_python", "sandbox_shell", "sandbox_read_file", "sandbox_write_file",
        }
        for item in tools:
            assert "user_id" not in item.to_schema()["function"]["parameters"]["properties"]
        write = next(item for item in tools if item.name == "sandbox_write_file")
        write.run(path="captured.txt", content="alice")
        assert manager.store.get("alice") is not None
        assert manager.store.get("bob") is None
    finally:
        manager.close()
