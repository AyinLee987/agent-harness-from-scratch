"""Conversation storage must stay isolated across reuse, concurrent leases, and uploads."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import pytest

from agent.errors import RecoverableToolError
from agent.sandbox.files import SandboxFiles
from agent.sandbox.manager import SandboxManager, create_sandbox_tools
from agent.sandbox.provider import InMemorySandboxProvider, _guest_code
from agent.sandbox.store import InMemorySandboxStore, SandboxRecord, SandboxState, SQLiteSandboxStore


@pytest.mark.parametrize("sqlite", [False, True])
def test_session_files_are_isolated_and_deletion_affects_only_the_selected_session(tmp_path, sqlite):
    store = SQLiteSandboxStore(str(tmp_path / "sessions.sqlite")) if sqlite else InMemorySandboxStore()
    manager = SandboxManager(store, InMemorySandboxProvider(), max_active=2, start_reaper=False)
    try:
        first = manager.execute("alice", "write_file", {"path": "same.txt", "content": "first"}, session_id="first")
        second = manager.execute("alice", "write_file", {"path": "same.txt", "content": "second"}, session_id="second")
        assert first["sandbox_id"] != second["sandbox_id"]
        for session in ("first", "second"):
            assert manager.execute("alice", "read_file", {"path": "workspace/same.txt"}, session_id=session)["stdout"] == session
        assert manager.status("alice") is None
        with pytest.raises(RecoverableToolError, match="capacity"):
            manager.execute("alice", "python", {"code": "pass"}, session_id="third")
        assert manager.delete("alice", session_id="first")
        assert manager.status("alice", session_id="first") is None
        assert manager.status("alice", session_id="second")["sandbox_id"] == second["sandbox_id"]
    finally:
        manager.close()


def test_sqlite_schema_upgrade_preserves_existing_leases_without_resurrecting_deleted_rows(tmp_path):
    path = str(tmp_path / "old.sqlite")
    legacy = SandboxRecord("old-slot", "alice", "old-lease", SandboxState.IDLE, time.time() + 60,
                           remote={"sandboxID": "remote-with-files"})
    payload = asdict(legacy)
    payload.pop("session_id")
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE tenant_sandboxes (user_id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        connection.execute("INSERT INTO tenant_sandboxes VALUES (?, ?)", ("alice", json.dumps(payload)))
    store = SQLiteSandboxStore(path)
    try:
        migrated = store.get("alice")
        assert migrated == legacy
        assert store.get("alice", session_id="another") is None
        another = store.reserve("alice", 2, 60, session_id="another")
        assert another.sandbox_id != legacy.sandbox_id
        assert store.remove(migrated)
    finally:
        store.close()
    reopened = SQLiteSandboxStore(path)
    try:
        assert reopened.get("alice") is None
        assert reopened.get("alice", session_id="another").sandbox_id == another.sandbox_id
    finally:
        reopened.close()


def test_two_sqlite_connections_share_capacity_across_different_sessions_of_one_user(tmp_path):
    stores = [SQLiteSandboxStore(str(tmp_path / "shared.sqlite")) for _ in range(2)]
    barrier = threading.Barrier(2)

    def reserve(index):
        barrier.wait(timeout=2)
        try:
            return stores[index].reserve("alice", 1, 60, session_id=str(index))
        except RecoverableToolError:
            return None

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            assert sum(item is not None for item in executor.map(reserve, range(2))) == 1
    finally:
        for store in stores:
            store.close()


def test_different_sessions_of_one_account_can_execute_concurrently():
    arrived = threading.Barrier(2)

    class ParallelProvider(InMemorySandboxProvider):
        def execute(self, remote, operation, payload, timeout):
            arrived.wait(timeout=2)
            return super().execute(remote, operation, payload, timeout)

    manager = SandboxManager(InMemorySandboxStore(), ParallelProvider(), max_active=2, start_reaper=False)
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            jobs = [executor.submit(manager.execute, "alice", "write_file", {"path": "same.txt", "content": session},
                                    session_id=session) for session in ("one", "two")]
            assert len({job.result(timeout=3)["sandbox_id"] for job in jobs}) == 2
    finally:
        manager.close()


@pytest.mark.parametrize("session_id", ["", "../alice", "one/two", "one\\two", "x:y", "NUL", "con", "COM1", "LPT9", "x" * 129])
def test_invalid_session_ids_do_not_reserve_slots_or_create_host_directories(tmp_path, session_id):
    manager = SandboxManager(InMemorySandboxStore(), InMemorySandboxProvider(), start_reaper=False)
    files = SandboxFiles("local", str(tmp_path / "files"))
    try:
        with pytest.raises(RecoverableToolError, match="session ID"):
            manager.execute("alice", "python", {"code": "pass"}, session_id=session_id)
        with pytest.raises(ValueError, match="session ID"):
            files.prepare("alice", session_id)
        assert not manager.provider.sandboxes
        assert not (tmp_path / "files").exists()
    finally:
        manager.close()


def test_local_storage_has_exact_session_layout_and_preserves_legacy_files(tmp_path):
    root = tmp_path / "files"
    legacy = root / "user-alice"
    legacy.mkdir(parents=True)
    (legacy / "important.txt").write_text("keep")
    files = SandboxFiles("local", str(root), "/data/harness")
    first = files.prepare("alice", "first")
    second = files.prepare("alice", "second")
    assert first["host_path"] == "/data/harness/alice/first"
    assert first["key"] != second["key"]
    for session in ("first", "second"):
        assert {entry.name for entry in (root / "alice" / session).iterdir() if entry.is_dir()} == {"output", "workspace", "upload"}
    assert (legacy / "important.txt").read_text() == "keep"


@pytest.mark.skipif(os.name != "nt", reason="Windows case-insensitive paths")
def test_session_case_alias_cannot_reuse_an_existing_session_directory(tmp_path):
    files = SandboxFiles("local", str(tmp_path / "files"))
    files.prepare("alice", "SessionA")
    with pytest.raises(ValueError, match="aliases another owner or session"):
        files.prepare("alice", "sessiona")


@pytest.mark.parametrize("sqlite", [False, True])
def test_binary_upload_uses_private_operation_and_captured_session_tools(tmp_path, sqlite):
    store = SQLiteSandboxStore(str(tmp_path / "uploads.sqlite")) if sqlite else InMemorySandboxStore()
    manager = SandboxManager(store, InMemorySandboxProvider(), start_reaper=False)
    name = "a" * 12 + ".pdf"
    data = b"%PDF-1.4\n\x00\xff"
    try:
        saved = manager.write_upload("alice", "one", name, data)
        assert saved["path"] == "upload/" + name
        assert saved["size"] == len(data)
        record = manager.store.get("alice", session_id="one")
        assert manager.provider.sandboxes[record.remote["sandboxID"]]["files"][saved["path"]] == data
        assert manager.store.get("alice") is None
        tools = create_sandbox_tools(manager, "alice", "two")
        for item in tools:
            fields = item.to_schema()["function"]["parameters"]["properties"]
            assert not {"user_id", "session_id", "data"} & set(fields)
        next(item for item in tools if item.name == "sandbox_write_file").run(path="output/result.txt", content="done")
        assert manager.store.get("alice", session_id="two") is not None
        with pytest.raises(RecoverableToolError, match="Invalid sandbox operation"):
            manager.execute("alice", "upload_file", {"path": name, "data": "encoded"}, session_id="one")
    finally:
        manager.close()


@pytest.mark.parametrize("name,data", [("../secret.pdf", b"data"), ("report.pdf", b"data"),
                                      ("a" * 12 + ".exe", b"data"), ("a" * 12 + ".png", b""),
                                      ("a" * 12 + ".png", b"x" * (20 * 1024 * 1024 + 1))], ids=["traversal", "original-name", "extension", "empty", "oversized"])
def test_invalid_uploads_do_not_provision_a_sandbox(name, data):
    manager = SandboxManager(InMemorySandboxStore(), InMemorySandboxProvider(), start_reaper=False)
    try:
        with pytest.raises(RecoverableToolError):
            manager.write_upload("alice", "one", name, data)
        assert not manager.provider.sandboxes
    finally:
        manager.close()


def test_guest_operation_sources_are_valid_python_without_executing_them_on_host():
    for operation, payload in (("python", {"code": "pass"}), ("shell", {"command": "pwd"}),
                               ("read_file", {"path": "upload/a.pdf"}),
                               ("write_file", {"path": "output/a.txt", "content": "done"}),
                               ("prepare_upload", {}),
                               ("publish_upload", {"path": "upload/a.pdf", "temporary": "/tmp/a", "size": 1})):
        source = _guest_code(operation, payload, 1024, "a" * 32)
        compile(source, "<guest-verification-only>", "exec")
        assert "_ho.chdir(_hw)" in source
        assert "('/session')" in source


def test_failed_upload_publication_never_returns_a_success_receipt():
    class FailedPublication(InMemorySandboxProvider):
        def execute(self, remote, operation, payload, timeout):
            return {"stdout": "", "stderr": "", "text": "", "error": {"name": "OSError", "value": "disk full"}}

    provider = FailedPublication()
    manager = SandboxManager(InMemorySandboxStore(), provider, start_reaper=False)
    try:
        with pytest.raises(RecoverableToolError, match="execution failed"):
            manager.write_upload("alice", "one", "a" * 12 + ".pdf", b"%PDF-1.4")
        assert manager.status("alice", session_id="one") is None
        assert not provider.sandboxes
    finally:
        manager.close()
