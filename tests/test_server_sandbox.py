"""Check account-bound sandbox APIs and captured Worker tools through real ASGI."""

from __future__ import annotations

import asyncio
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from agent.auth import AuthService, InMemoryAuthStore, PasswordHasher, current_user
from agent.sandbox import InMemorySandboxProvider, InMemorySandboxStore, SandboxManager
from app import server
from app.config import AgentConfig, AuthConfig, SandboxConfig


class _Hasher(PasswordHasher):
    def hash(self, password: str) -> str:
        return hashlib.sha256(password.encode()).hexdigest()

    def verify(self, password: str, encoded: str) -> bool:
        return self.hash(password) == encoded


@pytest.fixture
def sandbox_service(monkeypatch):
    auth = AuthService(InMemoryAuthStore(), hasher=_Hasher())
    for name in ("alice", "bob"):
        auth.provision(name, "sandbox-test-password")
    manager = SandboxManager(InMemorySandboxStore(), InMemorySandboxProvider(), start_reaper=False)
    monkeypatch.setattr(server, "SANDBOX_MANAGER", manager)
    monkeypatch.setattr(server.app.state, "auth_service", auth)
    monkeypatch.setattr(server.app.state, "auth_config", AuthConfig())
    monkeypatch.setattr(server, "RAG_PIPELINE", None)
    monkeypatch.setattr(server, "MEMORY_MANAGER", None)
    monkeypatch.setattr(server, "SKILL_REPOSITORY", None)
    monkeypatch.setattr(server, "JOB_RUNNER", None)
    yield manager, auth
    manager.close()


def test_http_sandbox_uses_only_session_owner_and_preserves_private_files(sandbox_service):
    async def scenario():
        headers = {"X-Requested-With": "AgentPlayground"}
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test", headers=headers) as alice, \
                   httpx.AsyncClient(transport=transport, base_url="http://test", headers=headers) as bob:
            assert (await alice.get("/api/sandbox")).status_code == 401
            for client, username in ((alice, "alice"), (bob, "bob")):
                assert (await client.post("/api/auth/login", json={"username": username, "password": "sandbox-test-password"})).status_code == 200
            async def write(client, text):
                return await client.post("/api/sandbox/execute", json={"operation": "write_file", "arguments": {"path": "same.txt", "content": text}})
            a, b = await asyncio.gather(write(alice, "Alice private"), write(bob, "Bob private"))
            assert a.status_code == b.status_code == 200
            assert a.json()["sandbox_id"] != b.json()["sandbox_id"]
            for client, expected in ((alice, "Alice private"), (bob, "Bob private")):
                result = await client.post("/api/sandbox/execute", json={"operation": "read_file", "arguments": {"path": "same.txt"}})
                assert result.json()["stdout"] == expected
                assert "remote" not in (await client.get("/api/sandbox")).text
            spoof = await bob.post("/api/sandbox/execute", json={"user_id": "alice", "operation": "python", "arguments": {"code": "print(1)"}})
            assert spoof.status_code == 400
            forbidden_path = await alice.post("/api/sandbox/execute", json={"operation": "read_file", "arguments": {"path": "../secret"}})
            assert forbidden_path.status_code == 400
            assert (await alice.delete("/api/sandbox")).json()["deleted"]
            assert (await alice.get("/api/sandbox")).json()["sandbox"] is None
            assert (await bob.get("/api/sandbox")).json()["sandbox"] is not None
    asyncio.run(scenario())


def test_sandbox_mutation_requires_csrf_header(sandbox_service):
    async def scenario():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://test") as client:
            await client.post("/api/auth/login", headers={"X-Requested-With": "AgentPlayground"},
                              json={"username": "alice", "password": "sandbox-test-password"})
            assert (await client.delete("/api/sandbox")).status_code == 403
    asyncio.run(scenario())


def test_worker_sandbox_tools_capture_user_before_thread_dispatch(sandbox_service):
    manager, auth = sandbox_service
    user = auth.store.find_user("alice")
    marker = current_user.set(user)
    try:
        runtime, leader = server._build_leader_runtime(attach_rag=False)
    finally:
        current_user.reset(marker)
    try:
        for role in ("analyst", "generalist"):
            worker = runtime.registry.create(role)
            execution = getattr(worker.tool_execution, "delegate", worker.tool_execution)
            execution.validate_registry(worker.tools)
            with ThreadPoolExecutor(max_workers=1) as pool:
                result = pool.submit(worker.tools.dispatch, "sandbox_write_file", {"path": role + ".txt", "content": "private"}).result()
            assert json.loads(result)["sandbox_id"] == manager.status(user.user_id)["sandbox_id"]
            assert "sandbox_python" in leader.tools.names()
        assert manager.status(auth.store.find_user("bob").user_id) is None
    finally:
        runtime.close()


@pytest.mark.parametrize("field,value", [("max_active", 0), ("execution_seconds", float("nan")),
                                        ("max_output_bytes", True), ("allow_internet_access", "false")])
def test_sandbox_configuration_rejects_unbounded_or_invalid_limits(field, value):
    with pytest.raises(ValueError):
        SandboxConfig(**{field: value})


def test_sandbox_cannot_start_without_accounts(monkeypatch):
    monkeypatch.setenv("ENABLE_SANDBOX", "1")
    monkeypatch.setattr(server, "CONFIG", replace(AgentConfig(), auth=AuthConfig(enabled=False)))
    with pytest.raises(ValueError, match="authentication"):
        server._start_sandbox()


@pytest.mark.parametrize("configured", [False, True])
def test_provider_builder_loads_file_storage_environment(monkeypatch, tmp_path, configured):
    captured = {}

    def build(**settings):
        captured.update(settings)
        return object()

    monkeypatch.setattr(server, "CubeSandboxProvider", build)
    names = ("SANDBOX_FILE_PLATFORM", "SANDBOX_FILE_ROOT", "CUBE_HOST_FILE_ROOT")
    for name in names:
        monkeypatch.delenv(name, raising=False)
    if configured:
        monkeypatch.setenv("SANDBOX_FILE_PLATFORM", "local")
        monkeypatch.setenv("SANDBOX_FILE_ROOT", str(tmp_path))
        monkeypatch.setenv("CUBE_HOST_FILE_ROOT", "/data/shared/harness")
    server._build_sandbox_provider()
    assert captured["file_platform"] == ("local" if configured else "sandbox")
    assert Path(captured["file_root"]) == (tmp_path if configured else Path(server.__file__).resolve().parent.parent / "data/sandbox_files")
    assert captured["host_file_root"] == ("/data/shared/harness" if configured else None)

def test_sandbox_http_routes_scope_status_execution_and_delete_to_conversation(sandbox_service):
    async def scenario():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://test",
                                     headers={"X-Requested-With": "AgentPlayground"}) as client:
            assert (await client.post("/api/auth/login", json={"username": "alice", "password": "sandbox-test-password"})).status_code == 200
            sandbox_ids = []
            for session_id in ("first", "second"):
                result = await client.post("/api/sandbox/execute", json={
                    "session_id": session_id, "operation": "write_file",
                    "arguments": {"path": "output/result.txt", "content": session_id},
                })
                assert result.status_code == 200
                sandbox_ids.append(result.json()["sandbox_id"])
                status = await client.get("/api/sandbox", params={"session_id": session_id})
                assert status.json()["sandbox"]["session_id"] == session_id
            assert sandbox_ids[0] != sandbox_ids[1]
            assert (await client.get("/api/sandbox")).json()["sandbox"] is None
            assert (await client.delete("/api/sandbox", params={"session_id": "first"})).json()["deleted"]
            remaining = await client.post("/api/sandbox/execute", json={
                "session_id": "second", "operation": "read_file", "arguments": {"path": "output/result.txt"},
            })
            assert remaining.json()["stdout"] == "second"
            assert (await client.get("/api/sandbox", params={"session_id": "../other"})).status_code == 400
            assert (await client.delete("/api/sandbox", params={"session_id": "CON"})).status_code == 400
    asyncio.run(scenario())
