"""Exercise actual ASGI authentication, identity propagation, and tenant boundaries."""

from __future__ import annotations

import asyncio
import hashlib
import threading
import time
from dataclasses import replace
from typing import Any, Dict

import httpx
import pytest
from fastapi import FastAPI
from starlette.responses import StreamingResponse

from agent.auth import AuthService, InMemoryAuthStore, PasswordHasher, User, current_user
from agent.memory.session import InMemorySessionStore
from app import server
from app.auth import COOKIE, _hash_work, install_auth
from app.config import AuthConfig
from app.tenancy import conversation_key, memory_subject


class FastHasher(PasswordHasher):
    def hash(self, password: str) -> str:
        return "test-only:" + hashlib.sha256(password.encode()).hexdigest()

    def verify(self, password: str, encoded: str) -> bool:
        return self.hash(password) == encoded


HEADERS = {"X-Requested-With": "AgentPlayground"}
PASSWORD = "test-only-password"


@pytest.fixture
def auth(monkeypatch: pytest.MonkeyPatch):
    service = AuthService(InMemoryAuthStore(), hasher=FastHasher())
    monkeypatch.setattr(server.app.state, "auth_service", service)
    monkeypatch.setattr(server.app.state, "auth_config", AuthConfig(allow_registration=True))
    monkeypatch.setattr(server, "SESSION_STORE", InMemorySessionStore())
    return service


async def account(client: httpx.AsyncClient, username: str) -> Dict[str, Any]:
    body = {"username": username, "password": PASSWORD}
    assert (await client.post("/api/auth/register", json=body, headers=HEADERS)).status_code == 201
    response = await client.post("/api/auth/login", json=body, headers=HEADERS)
    assert response.status_code == 200
    assert "httponly" in response.headers["set-cookie"].lower()
    assert "samesite=strict" in response.headers["set-cookie"].lower()
    return response.json()["user"]


def test_login_required_logout_revokes_and_invalid_payloads_never_echo_password(auth) -> None:
    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://test") as client:
            for path in ("/api/memory", "/api/tools", "/api/conversations/guessed", "/api/jobs/guessed", "/openapi.json"):
                assert (await client.get(path)).status_code == 401
            assert (await client.get("/api/auth/config")).status_code == 200
            bad = await client.post("/api/auth/login", json={"username": "alice", "password": PASSWORD, "user_id": "spoof"}, headers=HEADERS)
            assert bad.status_code == 422 and PASSWORD not in bad.text
            user = await account(client, "alice")
            assert (await client.get("/api/auth/me")).json()["user"] == user
            assert (await client.get("/openapi.json")).status_code == 200
            token = client.cookies.get(COOKIE)
            assert token and auth.authenticate(token)
            assert (await client.post("/api/auth/logout", headers=HEADERS)).status_code == 200
            assert auth.authenticate(token) is None
            assert (await client.get("/api/auth/me")).status_code == 401
    asyncio.run(scenario())


def test_two_accounts_cannot_read_conversations_memory_or_resume_each_others_runs(auth, monkeypatch: pytest.MonkeyPatch) -> None:
    from agent.memory import MemoryManager, InMemoryMemoryRepository, MemoryCandidate, LLMEmbeddingProvider
    from agent import MockLLM
    from agent.memory.models import MemoryKind, MemoryRecord
    manager = MemoryManager(LLMEmbeddingProvider(MockLLM(), model_id="test:hash"), repository=InMemoryMemoryRepository())
    monkeypatch.setattr(server, "MEMORY_MANAGER", manager)
    async def scenario() -> None:
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as alice, httpx.AsyncClient(transport=transport, base_url="http://test") as bob:
            first, second = await account(alice, "alice"), await account(bob, "bob")
            marker = current_user.set(auth.store.find_user("alice"))
            try:
                internal = conversation_key("same-id")
                server.SESSION_STORE.append_message(internal, {"role": "user", "content": "Alice private note"})
                subject = memory_subject("web-ui")
                manager.repository.insert(MemoryRecord.from_candidate(MemoryCandidate(content="Alice private memory", namespace=server.MEMORY_NAMESPACE, subject_id=subject, kind=MemoryKind.USER_FACT)))
            finally:
                current_user.reset(marker)
            auth.store.own_resource("run", "private-run", first["user_id"])
            a, b = await asyncio.gather(alice.get("/api/conversations/same-id"), bob.get("/api/conversations/same-id"))
            assert "Alice private note" in a.text and "Alice private note" not in b.text
            a, b = await asyncio.gather(alice.get("/api/memory"), bob.get("/api/memory"))
            assert "Alice private memory" in a.text and "Alice private memory" not in b.text
            assert (await bob.get("/api/runs/private-run")).status_code == 404
            assert (await bob.post("/api/runs/private-run/resume", headers=HEADERS)).status_code == 404
            assert (await bob.get("/api/auth/me", headers={"X-Account-ID": first["user_id"]})).status_code == 401
            assert current_user.get() is None
    asyncio.run(scenario())


def test_csrf_registration_policy_and_shared_corpus_write_boundary(auth, monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://test") as client:
            body = {"username": "alice", "password": PASSWORD}
            assert (await client.post("/api/auth/login", json=body)).status_code == 403
            assert (await client.post("/api/auth/login", json=body, headers={**HEADERS, "Origin": "https://evil.example"})).status_code == 403
            await account(client, "alice")
            assert (await client.get("/api/stream?task=test")).status_code == 403
            assert (await client.post("/api/rag/documents", json={}, headers=HEADERS)).status_code == 403
            monkeypatch.setattr(server.app.state, "auth_config", AuthConfig(allow_registration=False))
            assert (await client.post("/api/auth/register", json=body, headers=HEADERS)).status_code == 403
            oversized = await client.post("/api/auth/login", content=b"x" * 4097, headers={**HEADERS, "Content-Type": "application/json"})
            assert oversized.status_code == 413
    asyncio.run(scenario())


def test_identity_survives_sse_and_thread_offload_without_cross_request_leakage() -> None:
    app = FastAPI()
    install_auth(app, AuthConfig(allow_registration=True))
    service = AuthService(InMemoryAuthStore(), hasher=FastHasher())
    app.state.auth_service = service
    @app.get("/api/check")
    async def check() -> StreamingResponse:
        async def stream():
            for _ in range(3):
                value = await asyncio.to_thread(lambda: current_user.get().username)
                await asyncio.sleep(0)
                yield value + "\n"
        return StreamingResponse(stream())
    async def scenario() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as alice, httpx.AsyncClient(transport=transport, base_url="http://test") as bob:
            await account(alice, "alice")
            await account(bob, "bob")
            a, b = await asyncio.gather(alice.get("/api/check"), bob.get("/api/check"))
            assert a.text == "alice\nalice\nalice\n"
            assert b.text == "bob\nbob\nbob\n"
            assert current_user.get() is None
    asyncio.run(scenario())


def test_hash_capacity_is_held_after_client_cancellation(auth) -> None:
    from fastapi import HTTPException
    auth.slots = threading.BoundedSemaphore(1)
    entered, release = threading.Event(), threading.Event()
    def slow() -> None:
        entered.set()
        assert release.wait(5)
    async def scenario() -> None:
        task = asyncio.create_task(_hash_work(auth, slow))
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            with pytest.raises(HTTPException) as error:
                await _hash_work(auth, lambda: None)
            assert error.value.status_code == 429
        finally:
            release.set()
    asyncio.run(scenario())
    assert auth.slots.acquire(blocking=False)
    auth.slots.release()


def test_job_ownership_applies_to_http_and_model_tools(auth, monkeypatch: pytest.MonkeyPatch) -> None:
    from agent.jobs import JobRunner
    from agent.jobs.tools import create_job_tools
    from app.tenancy import UserJobRunner
    from agent.errors import RecoverableToolError
    runner = JobRunner()
    monkeypatch.setattr(server, "JOB_RUNNER", runner)
    async def scenario() -> None:
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as alice, httpx.AsyncClient(transport=transport, base_url="http://test") as bob:
            await account(alice, "alice")
            await account(bob, "bob")
            first = UserJobRunner(runner, auth.store.find_user("alice"))
            second = UserJobRunner(runner, auth.store.find_user("bob"))
            job = first.submit(server.calculator, {"expression": "2+2"}, run_id="same")
            other = second.submit(server.calculator, {"expression": "2+2"}, run_id="same")
            assert job.job_id != other.job_id
            assert (await alice.get("/api/jobs/" + job.job_id)).status_code == 200
            assert (await bob.get("/api/jobs/" + job.job_id)).status_code == 404
            assert (await bob.delete("/api/jobs/" + job.job_id, headers=HEADERS)).status_code == 404
            tools = {tool.name: tool for tool in create_job_tools(second)}
            with pytest.raises(RecoverableToolError):
                tools["job_status"].run(job_id=job.job_id)
            assert first.get(job.job_id) is not None
    try:
        asyncio.run(scenario())
    finally:
        runner.close()


def test_worker_factory_captures_user_and_excludes_shared_host_tools(auth, monkeypatch: pytest.MonkeyPatch) -> None:
    from agent import ToolRegistry, tool, MockLLM
    @tool
    def host_secret() -> str:
        """Read host-only data."""
        raise AssertionError("Host tool must not be reachable")
    captures = []
    class Memory:
        def as_search_tool(self, *, namespace: str, subject_id: str):
            captures.append(subject_id)
            @tool("memory_search")
            def search(query: str) -> str:
                """Search scoped memory."""
                return subject_id
            return search
        def as_details_tool(self, *, namespace: str, subject_id: str):
            result = self.as_search_tool(namespace=namespace, subject_id=subject_id)
            result.name = "memory_details"
            return result
    monkeypatch.setattr(server, "REGISTRY", ToolRegistry([server.calculator, server.datetime_now, host_secret]))
    monkeypatch.setattr(server, "MEMORY_MANAGER", Memory())
    monkeypatch.setattr(server, "RAG_PIPELINE", None)
    monkeypatch.setattr(server, "SKILL_REPOSITORY", None)
    monkeypatch.setattr(server, "JOB_RUNNER", None)
    monkeypatch.setattr(server, "_build_worker_llm", MockLLM)
    user = auth.register("alice", PASSWORD, "local")
    token = current_user.set(user)
    try:
        runtime, leader = server._build_leader_runtime()
    finally:
        current_user.reset(token)
    try:
        worker = runtime.registry.create("generalist")
        assert "host_secret" not in leader.tools.names() and "host_secret" not in worker.tools.names()
        assert leader.memory_subject_id == "user:" + user.user_id
        assert captures and set(captures) == {"user:" + user.user_id}
    finally:
        runtime.close()


def test_actual_concurrent_runs_store_turns_under_the_authenticated_account(auth, monkeypatch) -> None:
    from agent import MockLLM, ToolRegistry
    monkeypatch.setattr(server, "CONFIG", replace(server.CONFIG, router=replace(server.CONFIG.router, enabled=False)))
    for name in ("_build_llm", "_build_fast_llm", "_build_worker_llm"):
        monkeypatch.setattr(server, name, MockLLM)
    for name in ("RAG_PIPELINE", "MEMORY_MANAGER", "SKILL_REPOSITORY", "JOB_RUNNER"):
        monkeypatch.setattr(server, name, None)
    monkeypatch.setattr(server, "REGISTRY", ToolRegistry([server.calculator, server.datetime_now]))
    async def scenario() -> None:
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as alice, httpx.AsyncClient(transport=transport, base_url="http://test") as bob:
            await account(alice, "alice")
            await account(bob, "bob")
            a, b = await asyncio.gather(
                alice.post("/api/run", json={"task": "Alice private question", "conversation_id": "same"}, headers=HEADERS),
                bob.post("/api/run", json={"task": "Bob private question", "conversation_id": "same"}, headers=HEADERS),
            )
            assert a.status_code == b.status_code == 200
            a, b = await asyncio.gather(alice.get("/api/conversations/same"), bob.get("/api/conversations/same"))
            assert "Alice private question" in a.text and "Bob private question" not in a.text
            assert "Bob private question" in b.text and "Alice private question" not in b.text
            assert server.SESSION_STORE.load_messages("same") == []
    asyncio.run(scenario())


def test_login_rate_limit_expired_session_and_busy_storage_fail_closed(auth, monkeypatch) -> None:
    import sqlite3
    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://test") as client:
            await account(client, "alice")
            token = client.cookies.get(COOKIE)
            user = auth.store.find_user("alice")
            auth.store.save_session(auth.token_hash(token), user.user_id, time.time() - 1, time.time() - 2)
            assert (await client.get("/api/auth/me")).status_code == 401
            for _ in range(9):
                response = await client.post("/api/auth/login", json={"username": "alice", "password": "incorrect-password"}, headers=HEADERS)
                assert response.status_code == 401
            response = await client.post("/api/auth/login", json={"username": "alice", "password": PASSWORD}, headers=HEADERS)
            assert response.status_code == 429
            def busy(*args):
                raise sqlite3.OperationalError("database is locked")
            monkeypatch.setattr(auth.store, "resolve_session", busy)
            response = await client.get("/api/auth/me")
            assert response.status_code == 503 and "database is locked" not in response.text
    asyncio.run(scenario())
