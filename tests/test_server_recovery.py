"""Authenticated refresh discovers durable work without starting or leaking execution."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import threading
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Callable

import httpx
import pytest

from agent import AgentGateway, LLMResponse, MockLLM, ToolCall, ToolRegistry, Usage, tool
from agent.auth import AuthService, InMemoryAuthStore, PasswordHasher
from agent.async_utils import run_in_thread
from agent.execution_control import get_execution_control
from agent.jobs.models import Job, JobStatus
from agent.memory.session import InMemorySessionStore
from agent.state.checkpoints import RunCheckpoint, RunStatus, SQLiteCheckpointStore
from agent.token_budget import TokenBudget
from app import server
from app.auth import COOKIE
from app.config import AuthConfig


HEADERS = {"X-Requested-With": "AgentPlayground"}


class _FastHasher(PasswordHasher):
    def hash(self, password: str) -> str:
        return "test-only:" + hashlib.sha256(password.encode()).hexdigest()

    def verify(self, password: str, encoded: str) -> bool:
        return self.hash(password) == encoded


@pytest.fixture
def recovery_service(monkeypatch, tmp_path):
    real_build_runtime = server._build_leader_runtime
    auth = AuthService(InMemoryAuthStore(), hasher=_FastHasher())
    users, tokens = {}, {}
    for name in ("alice", "bob"):
        users[name] = auth.register(name, "test-only-password", name)
        _, tokens[name] = auth.login(name, "test-only-password", name)
    path = str(tmp_path / "checkpoints.sqlite")
    stores = [SQLiteCheckpointStore(path)]
    monkeypatch.setattr(server.app.state, "auth_service", auth)
    monkeypatch.setattr(server.app.state, "auth_config", AuthConfig())
    monkeypatch.setattr(server, "CONFIG", replace(server.CONFIG, auth=AuthConfig()))
    monkeypatch.setattr(server, "CHECKPOINT_STORE", stores[0])
    monkeypatch.setattr(server, "SESSION_STORE", InMemorySessionStore())
    monkeypatch.setattr(server, "GATEWAY", None)
    for name in ("JOB_RUNNER", "RAG_PIPELINE", "MEMORY_MANAGER", "SKILL_REPOSITORY", "SANDBOX_MANAGER"):
        monkeypatch.setattr(server, name, None)

    def forbidden(*args, **kwargs):
        raise AssertionError("Recovery discovery must not start provider or agent work.")

    for name in ("_build_llm", "_build_fast_llm", "_plan_run", "_build_leader_runtime"):
        monkeypatch.setattr(server, name, forbidden)

    def client(name="alice"):
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(app=server.app), base_url="http://test",
            cookies={COOKIE: tokens[name]} if name else {}, headers=HEADERS,
        )

    def reopen():
        stores[-1].close()
        stores.append(SQLiteCheckpointStore(path))
        monkeypatch.setattr(server, "CHECKPOINT_STORE", stores[-1])

    service = SimpleNamespace(
        auth=auth, users=users, tokens=tokens, client=client, reopen=reopen,
        real_build_runtime=real_build_runtime,
    )
    try:
        yield service
    finally:
        for store in stores:
            store.close()


_LEDGER = TokenBudget(5000).snapshot()


def _seed(service, run_id="run", *, user="alice", status=RunStatus.SUSPENDED,
          claimed=False, task="Original task", created_at=10, pending_job_ids=None):
    user_id = service.users[user].user_id if user else None
    checkpoint = RunCheckpoint(
        run_id, task, {"private_checkpoint": "must not leave the store",
                      server.ROOT_BUDGET_CHECKPOINT_KEY: _LEDGER},
        conversation_id="same-conversation", user_id=user_id, status=status,
        created_at=created_at, pending_job_ids=pending_job_ids or [], max_steps=7,
    )
    if user_id:
        service.auth.store.own_resource("run", run_id, user_id)
    if status is RunStatus.RUNNING:
        return server.CHECKPOINT_STORE.create_running(checkpoint, "private-executor-token")
    server.CHECKPOINT_STORE.save(checkpoint)
    if claimed:
        return server.CHECKPOINT_STORE.claim(run_id, "private-executor-token")
    return server.CHECKPOINT_STORE.load(run_id)


def _result(stop_reason="finished"):
    return server.MultiAgentRunResult(
        root_run_id="root", answer="Finished answer", success=stop_reason == "finished",
        steps=1, tokens=2, stop_reason=stop_reason, trajectory=[], subagents=[],
        checkpoint={"cursor": 2} if stop_reason == server.SUSPENDED_STOP_REASON else None,
        pending_job_ids=[],
    )


def _fake_runtime(monkeypatch, work, *, cleanup_pending=False):
    runtime = SimpleNamespace(
        run_leader=work, leader_scope=lambda: nullcontext("root"),
        usage_complete=lambda *args: True, result_payloads_for_run=lambda *args, **kwargs: [],
        token_budget_for_run=lambda *args: None,
        attach_root_budget=lambda root_run_id, checkpoint: (
            None if checkpoint is None else {**checkpoint, server.ROOT_BUDGET_CHECKPOINT_KEY: _LEDGER}),
    )
    leader = SimpleNamespace(tools=ToolRegistry([]), max_steps=7)
    monkeypatch.setattr(server, "_build_leader_runtime", lambda *args, **kwargs: (runtime, leader))
    monkeypatch.setattr(server, "_plan_run", lambda task: server.RunPlan(server.Route.REACT, task, task, False))
    monkeypatch.setattr(server, "_worker_result_snapshot", lambda runtime, result: (
        replace(result, checkpoint=runtime.attach_root_budget(result.root_run_id, result.checkpoint)), []))
    monkeypatch.setattr(server, "close_worker_runtime", lambda *args, **kwargs: cleanup_pending)
    monkeypatch.setattr(server, "_build_fast_llm", MockLLM)


def test_discovery_requires_authentication(recovery_service):
    async def scenario():
        async with recovery_service.client(None) as client:
            assert (await client.get("/api/runs")).status_code == 401
    asyncio.run(scenario())


def test_discovery_isolates_users_with_colliding_conversation_ids(recovery_service):
    _seed(recovery_service, "alice-run", task="Alice private task")
    _seed(recovery_service, "bob-run", user="bob", task="Bob private task")
    _seed(recovery_service, "legacy-run", user=None, task="Unassigned task")

    async def scenario():
        async with recovery_service.client("alice") as alice, recovery_service.client("bob") as bob:
            first, second = await asyncio.gather(alice.get("/api/runs"), bob.get("/api/runs"))
            assert first.status_code == second.status_code == 200
            assert [row["run_id"] for row in first.json()["runs"]] == ["alice-run"]
            assert [row["run_id"] for row in second.json()["runs"]] == ["bob-run"]
            assert first.json()["runs"][0]["conversation_id"] == second.json()["runs"][0]["conversation_id"]
            assert "Alice private task" not in second.text
            assert "Unassigned task" not in first.text + second.text
            assert "no-store" in first.headers["cache-control"]
            for method, path in [("GET", "/api/runs/alice-run"), ("POST", "/api/runs/alice-run/resume"), ("DELETE", "/api/runs/alice-run")]:
                assert (await bob.request(method, path)).status_code == 404
    asyncio.run(scenario())


def test_discovery_paginates_ties_and_cursor_never_changes_owner_scope(recovery_service):
    for run_id in ["a", "c", "b"]:
        _seed(recovery_service, run_id)
    _seed(recovery_service, "bob-newer", user="bob", created_at=20)
    _seed(recovery_service, "bob-older", user="bob", created_at=9)

    async def scenario():
        async with recovery_service.client() as alice, recovery_service.client("bob") as bob:
            first = (await alice.get("/api/runs", params={"limit": 2})).json()
            assert [row["run_id"] for row in first["runs"]] == ["c", "b"]
            assert first["next_cursor"]
            second = (await alice.get("/api/runs", params={"limit": 2, "cursor": first["next_cursor"]})).json()
            assert [row["run_id"] for row in second["runs"]] == ["a"]
            assert second["next_cursor"] is None
            other = (await bob.get("/api/runs", params={"cursor": first["next_cursor"]})).json()
            assert [row["run_id"] for row in other["runs"]] == ["bob-older"]
    asyncio.run(scenario())


def _cursor(value):
    return base64.urlsafe_b64encode(json.dumps(value).encode()).decode()


@pytest.mark.parametrize("params", [
    {"limit": "0"}, {"limit": "101"}, {"limit": "abc"}, {"limit": "1.5"},
    {"cursor": "not-base64!"}, {"cursor": "a" * 257},
    {"cursor": _cursor([True, "run"])}, {"cursor": _cursor([float("inf"), "run"])},
    {"cursor": _cursor([1, ""])}, {"cursor": _cursor({"created_at": 1, "run_id": "run"})},
])
def test_discovery_rejects_malformed_pagination(recovery_service, params):
    async def scenario():
        async with recovery_service.client() as client:
            assert (await client.get("/api/runs", params=params)).status_code == 422
    asyncio.run(scenario())


def test_ready_status_is_read_only_and_payload_omits_execution_private_data(recovery_service, monkeypatch):
    user_id = recovery_service.users["alice"].user_id
    own = Job("own-job", "prepare", "private-fingerprint", run_id=f"user:{user_id}:root",
              status=JobStatus.SUCCEEDED, progress="p" * 1500, result="private job result")
    foreign = Job("foreign-job", "prepare", "other", run_id="user:other:root", status=JobStatus.SUCCEEDED)
    jobs = {own.job_id: own, foreign.job_id: foreign}
    monkeypatch.setattr(server, "JOB_RUNNER", SimpleNamespace(get=jobs.get))
    _seed(recovery_service, "ready", pending_job_ids=[own.job_id])
    _seed(recovery_service, "unavailable", pending_job_ids=[foreign.job_id])

    async def scenario():
        async with recovery_service.client() as client:
            for _ in range(3):
                response = await client.get("/api/runs")
                rows = {row["run_id"]: row for row in response.json()["runs"]}
                assert rows["ready"]["ready"] and rows["ready"]["resume_available"]
                assert not rows["unavailable"]["ready"]
                assert rows["unavailable"]["pending_jobs"] == []
                assert len(rows["ready"]["pending_jobs"][0]["progress"]) == 1000
                for row in rows.values():
                    assert not {"checkpoint", "user_id", "claim_owner", "revision"} & row.keys()
                assert "private job result" not in response.text
                assert "private_checkpoint" not in response.text
                assert "private-executor-token" not in response.text
            assert (await client.get("/api/runs/ready")).json() == rows["ready"]
        assert server.CHECKPOINT_STORE.load("ready").claim_owner is None
    asyncio.run(scenario())


def test_refresh_discovers_suspended_sqlite_record_after_reopen(recovery_service):
    saved = _seed(recovery_service, "durable")
    recovery_service.reopen()

    async def scenario():
        for _ in range(3):
            async with recovery_service.client() as client:
                response = await client.get("/api/runs")
                row = response.json()["runs"][0]
                assert row["run_id"] == "durable"
                assert row["status"] == "suspended" and row["ready"]
                assert row["resume_available"] and not row["restart_available"]
        assert server.CHECKPOINT_STORE.load("durable") == saved
    asyncio.run(scenario())


def test_startup_migrates_only_authoritatively_owned_legacy_records(recovery_service):
    _seed(recovery_service, "owned", user=None, claimed=True)
    _seed(recovery_service, "unowned", user=None)
    before = server.CHECKPOINT_STORE.load("owned")
    recovery_service.auth.store.own_resource("run", "owned", recovery_service.users["alice"].user_id)
    server._migrate_checkpoint_users()
    after = server.CHECKPOINT_STORE.load("owned")
    assert after.user_id == recovery_service.users["alice"].user_id
    assert after.checkpoint == before.checkpoint and after.claim_owner == before.claim_owner
    assert after.revision == before.revision
    assert server.CHECKPOINT_STORE.load("unowned").user_id is None

    async def scenario():
        async with recovery_service.client() as client:
            rows = (await client.get("/api/runs")).json()["runs"]
            assert [row["run_id"] for row in rows] == ["owned"]
            assert rows[0]["status"] == "claimed" and not rows[0]["resume_available"]
    asyncio.run(scenario())


def test_jobs_disabled_still_starts_durable_checkpoint_storage(recovery_service, monkeypatch, tmp_path):
    monkeypatch.setattr(server, "CONFIG", replace(server.CONFIG, jobs=replace(server.CONFIG.jobs, enabled=False)))
    monkeypatch.setenv("CHECKPOINT_DB_PATH", str(tmp_path / "jobs-disabled.sqlite"))
    runner, store = server._start_jobs()
    try:
        assert runner is None
        assert isinstance(store, SQLiteCheckpointStore)
        store.save(RunCheckpoint("run", "task", {}, status=RunStatus.INTERRUPTED))
    finally:
        store.close()
    _, reopened = server._start_jobs()
    try:
        assert reopened.load("run").status is RunStatus.INTERRUPTED
    finally:
        reopened.close()


def test_interrupted_request_requires_restart_and_cannot_resume(recovery_service):
    _seed(recovery_service, "interrupted", status=RunStatus.INTERRUPTED)

    async def scenario():
        async with recovery_service.client() as client:
            row = (await client.get("/api/runs/interrupted")).json()
            assert row["restart_available"] and not row["resume_available"] and not row["ready"]
            assert (await client.post("/api/runs/interrupted/resume")).status_code == 409
    asyncio.run(scenario())


@pytest.mark.parametrize("status", [RunStatus.SUSPENDED, RunStatus.RUNNING])
def test_claimed_work_cannot_be_dismissed_or_resumed(recovery_service, status):
    _seed(recovery_service, status=status, claimed=True)

    async def scenario():
        async with recovery_service.client() as client:
            row = (await client.get("/api/runs/run")).json()
            assert not row["resume_available"] and not row["restart_available"]
            assert (await client.delete("/api/runs/run")).status_code == 409
            assert (await client.post("/api/runs/run/resume")).status_code == 409
        assert server.CHECKPOINT_STORE.load("run").claim_owner
    asyncio.run(scenario())


def test_dismissal_removes_record_and_repeated_access_is_not_found(recovery_service):
    _seed(recovery_service, status=RunStatus.INTERRUPTED)

    async def scenario():
        async with recovery_service.client() as client:
            assert (await client.delete("/api/runs/run")).json() == {"dismissed": True}
            for method, path in [("GET", "/api/runs/run"), ("DELETE", "/api/runs/run"), ("POST", "/api/runs/run/resume")]:
                assert (await client.request(method, path)).status_code == 404
            assert (await client.get("/api/runs")).json()["runs"] == []
    asyncio.run(scenario())


def test_normal_completion_removes_running_record_created_before_execution(recovery_service, monkeypatch):
    observed = []

    def work(*args, **kwargs):
        rows = server.CHECKPOINT_STORE.list_for_user(recovery_service.users["alice"].user_id)
        assert len(rows) == 1 and rows[0].status is RunStatus.RUNNING and rows[0].claim_owner
        assert recovery_service.auth.store.resource_owner("run", rows[0].run_id) == rows[0].user_id
        observed.append(rows[0])
        return _result()

    _fake_runtime(monkeypatch, work)

    async def scenario():
        async with recovery_service.client() as client:
            response = await client.post("/api/run", json={"task": "Complete work", "max_steps": 7})
            assert response.status_code == 200 and response.json()["stop_reason"] == "finished"
            assert observed[0].max_steps == 7
            assert (await client.get("/api/runs")).json()["runs"] == []
            assert (await client.get("/api/runs/" + observed[0].run_id)).status_code == 404
    asyncio.run(scenario())


def test_actual_suspension_survives_refresh_until_manual_resume(recovery_service, monkeypatch):
    calls = []

    def work(*args, **kwargs):
        calls.append(kwargs)
        return _result(server.SUSPENDED_STOP_REASON if len(calls) == 1 else "finished")

    _fake_runtime(monkeypatch, work)

    async def scenario():
        async with recovery_service.client() as client:
            response = await client.post("/api/run", json={"task": "Suspend work", "conversation_id": "same-conversation"})
            assert response.status_code == 200
            run_id = response.json()["run_id"]
            assert response.json()["resume_available"]
            recovery_service.reopen()
            for _ in range(3):
                rows = (await client.get("/api/runs")).json()["runs"]
                assert rows[0]["run_id"] == run_id and rows[0]["ready"]
            assert len(calls) == 1
            resumed = await client.post(f"/api/runs/{run_id}/resume")
            assert resumed.status_code == 200 and resumed.json()["success"]
            assert calls[1]["resume_from"] == {"cursor": 2, server.ROOT_BUDGET_CHECKPOINT_KEY: _LEDGER}
            assert (await client.get("/api/runs")).json()["runs"] == []
    asyncio.run(scenario())


class _Connection:
    def __init__(self, token: str, path="/api/run"):
        method = "GET" if path == "/api/stream" else "POST"
        body = json.dumps({"task": "Blocked task"}).encode()
        self.scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1", "method": method, "scheme": "http", "path": path,
            "raw_path": path.encode(), "query_string": b"task=Blocked%20task", "root_path": "",
            "headers": [(b"content-type", b"application/json"),
                        (b"cookie", f"{COOKIE}={token}".encode()),
                        (b"x-requested-with", b"AgentPlayground")],
            "server": ("test", 80), "client": ("test", 1234),
        }
        self.incoming = asyncio.Queue()
        self.incoming.put_nowait({"type": "http.request", "body": body, "more_body": False})
        self.sent = []

    async def receive(self):
        return await self.incoming.get()

    async def send(self, message):
        self.sent.append(dict(message))

    def start(self):
        return asyncio.create_task(server.app(self.scope, self.receive, self.send))

    def disconnect(self):
        self.incoming.put_nowait({"type": "http.disconnect"})


async def _wait_until(predicate: Callable[[], bool], timeout=5):
    async def wait():
        while not predicate():
            await asyncio.sleep(0.005)
    await asyncio.wait_for(wait(), timeout)


@pytest.mark.parametrize("path", ["/api/run", "/api/stream"])
def test_real_http_disconnect_keeps_running_claim_until_tool_cleanup_then_preserves_restart(recovery_service, monkeypatch, path):
    entered, cancelled, release = threading.Event(), threading.Event(), threading.Event()
    calls = []
    # The fixture blocks provider construction; restore only the real runtime
    # builder and supply a local model and cooperative test tool below.
    original_build = recovery_service.real_build_runtime

    @tool
    def calculator() -> str:
        """Wait for a caller disconnect and explicit test cleanup release."""
        control = get_execution_control()
        assert control is not None
        entered.set()
        assert control.cancel_event.wait(5)
        cancelled.set()
        assert release.wait(5)
        control.check()
        return "unreachable"

    class ToolLLM(MockLLM):
        def chat(self, messages: Any, tools: Any = None) -> LLMResponse:
            calls.append("chat")
            return LLMResponse(tool_calls=[ToolCall("blocked", calculator.name, {})], usage=Usage(1, 1))

    monkeypatch.setattr(server, "_build_leader_runtime", original_build)
    monkeypatch.setattr(server, "_build_llm", ToolLLM)
    monkeypatch.setattr(server, "_tool_selector", lambda: None)
    monkeypatch.setattr(server, "_plan_run", lambda task: server.RunPlan(server.Route.REACT, task, task, False))
    monkeypatch.setattr(server, "REGISTRY", ToolRegistry([calculator]))
    monkeypatch.setattr(server, "_WORKER_PROCESS_SAFE_TOOLS", ())
    gateway = AgentGateway(max_concurrency=1)
    monkeypatch.setattr(server, "GATEWAY", gateway)

    async def scenario():
        connection = _Connection(recovery_service.tokens["alice"], path)
        request = connection.start()
        try:
            await _wait_until(entered.is_set)
            async with recovery_service.client() as client:
                rows = (await client.get("/api/runs")).json()["runs"]
                assert len(rows) == 1 and rows[0]["status"] == "running"
                run_id = rows[0]["run_id"]
                assert not rows[0]["restart_available"] and not rows[0]["resume_available"]
                assert server.CHECKPOINT_STORE.load(run_id).claim_owner
                connection.disconnect()
                await _wait_until(cancelled.is_set)
                assert not request.done() and gateway.concurrency_guard.available == 0
                assert (await client.delete(f"/api/runs/{run_id}")).status_code == 409
                release.set()
                await asyncio.wait_for(request, 5)
                assert gateway.concurrency_guard.available == 1
                recovery_service.reopen()
                row = (await client.get(f"/api/runs/{run_id}")).json()
                assert row["status"] == "interrupted" and row["restart_available"]
                assert not row["resume_available"]
                assert server.CHECKPOINT_STORE.load(run_id).checkpoint == {}
                assert server.CHECKPOINT_STORE.load(run_id).claim_owner is None
                assert len(calls) == 1
        finally:
            release.set()
            connection.disconnect()
            await asyncio.gather(request, return_exceptions=True)
    asyncio.run(scenario())


def test_disconnect_with_pending_runtime_cleanup_keeps_claim_blocked(recovery_service, monkeypatch):
    entered = threading.Event()

    def work(*args, **kwargs):
        control = get_execution_control()
        entered.set()
        assert control.cancel_event.wait(5)
        control.check()

    _fake_runtime(monkeypatch, work, cleanup_pending=True)

    async def scenario():
        connection = _Connection(recovery_service.tokens["alice"])
        request = connection.start()
        try:
            await _wait_until(entered.is_set)
            connection.disconnect()
            await asyncio.wait_for(request, 5)
            recovery_service.reopen()
            async with recovery_service.client() as client:
                rows = (await client.get("/api/runs")).json()["runs"]
                assert len(rows) == 1 and rows[0]["status"] == "running"
                assert not rows[0]["restart_available"] and not rows[0]["resume_available"]
                assert (await client.delete("/api/runs/" + rows[0]["run_id"])).status_code == 409
                assert server.CHECKPOINT_STORE.load(rows[0]["run_id"]).claim_owner
        finally:
            connection.disconnect()
            await asyncio.gather(request, return_exceptions=True)
    asyncio.run(scenario())


@pytest.mark.parametrize("path", ["/api/run", "/api/runs/run/resume"])
def test_pending_cleanup_cannot_publish_suspension_or_release_claim(recovery_service, monkeypatch, path):
    if path.endswith("resume"):
        original = _seed(recovery_service)
    _fake_runtime(monkeypatch, lambda *args, **kwargs: _result(server.SUSPENDED_STOP_REASON), cleanup_pending=True)

    async def scenario():
        async with recovery_service.client() as client:
            response = await client.post(path, json={"task": "Unfinished cleanup"})
            assert response.status_code == 503
            rows = (await client.get("/api/runs")).json()["runs"]
            assert len(rows) == 1 and not rows[0]["resume_available"] and not rows[0]["restart_available"]
            stored = server.CHECKPOINT_STORE.load(rows[0]["run_id"])
            assert stored.claim_owner
            if path.endswith("resume"):
                assert stored.checkpoint == original.checkpoint
                assert rows[0]["status"] == "claimed"
            else:
                assert rows[0]["status"] == "running"
    asyncio.run(scenario())


@pytest.mark.parametrize("path,cleanup_error", [
    ("/api/run", True), ("/api/stream", True),
    ("/api/runs/run/resume", True), ("/api/runs/run/resume", False),
])
def test_cancelled_execution_requires_successful_cleanup_before_restart(recovery_service, monkeypatch, path, cleanup_error):
    if path.endswith("resume"):
        _seed(recovery_service)
    entered = threading.Event()

    def work(*args, **kwargs):
        control = get_execution_control()
        entered.set()
        assert control.cancel_event.wait(5)
        control.check()

    _fake_runtime(monkeypatch, work)
    if cleanup_error:
        def close(*args, **kwargs):
            raise RuntimeError("Test cleanup could not confirm worker exit.")
        monkeypatch.setattr(server, "close_worker_runtime", close)

    async def steps(**kwargs):
        await run_in_thread(work)
        yield "answer", {"text": "unreachable"}

    monkeypatch.setattr(server, "_stream_leader_steps", steps)

    async def scenario():
        connection = _Connection(recovery_service.tokens["alice"], path)
        request = connection.start()
        try:
            await _wait_until(entered.is_set)
            connection.disconnect()
            await asyncio.wait_for(asyncio.gather(request, return_exceptions=True), 5)
            recovery_service.reopen()
            async with recovery_service.client() as client:
                rows = (await client.get("/api/runs")).json()["runs"]
                assert len(rows) == 1
                row = rows[0]
                stored = server.CHECKPOINT_STORE.load(row["run_id"])
                if cleanup_error:
                    assert stored.claim_owner and not row["restart_available"]
                    assert row["status"] == ("claimed" if path.endswith("resume") else "running")
                    assert (await client.delete("/api/runs/" + row["run_id"])).status_code == 409
                else:
                    assert stored.claim_owner is None and stored.checkpoint == {}
                    assert row["status"] == "interrupted" and row["restart_available"]
                assert not row["resume_available"]
        finally:
            connection.disconnect()
            await asyncio.gather(request, return_exceptions=True)
    asyncio.run(scenario())


def test_stream_cannot_publish_resumable_checkpoint_until_runtime_cleanup_finishes(recovery_service, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    closes = []
    result = _result(server.SUSPENDED_STOP_REASON)
    _fake_runtime(monkeypatch, lambda *args, **kwargs: result)

    async def steps(**kwargs):
        yield "__stop__", {"stop_reason": server.SUSPENDED_STOP_REASON, "steps": 1, "tokens": 2, "result": result}

    def close(*args, **kwargs):
        closes.append("close")
        entered.set()
        assert release.wait(5)
        return False

    monkeypatch.setattr(server, "_stream_leader_steps", steps)
    monkeypatch.setattr(server, "close_worker_runtime", close)

    async def scenario():
        connection = _Connection(recovery_service.tokens["alice"], "/api/stream")
        request = connection.start()
        try:
            await _wait_until(entered.is_set)
            assert not request.done()
            body = b"".join(message.get("body", b"") for message in connection.sent)
            assert b"event: suspended" not in body and b"event: done" not in body
            async with recovery_service.client() as client:
                rows = (await client.get("/api/runs")).json()["runs"]
                assert len(rows) == 1 and rows[0]["status"] == "running"
                run_id = rows[0]["run_id"]
                assert not rows[0]["resume_available"]
                assert (await client.post(f"/api/runs/{run_id}/resume")).status_code == 409
                release.set()
                await asyncio.wait_for(request, 5)
                row = (await client.get(f"/api/runs/{run_id}")).json()
                assert row["status"] == "suspended" and row["resume_available"]
                assert server.CHECKPOINT_STORE.load(run_id).checkpoint["cursor"] == 2
                body = b"".join(message.get("body", b"") for message in connection.sent)
                assert b"event: suspended" in body and b"event: done" in body
                assert closes == ["close"]
        finally:
            release.set()
            connection.disconnect()
            await asyncio.gather(request, return_exceptions=True)
    asyncio.run(scenario())


def test_suspended_stream_resume_does_not_append_the_user_message_twice(recovery_service, monkeypatch):
    task = "Original streamed question"
    result = _result(server.SUSPENDED_STOP_REASON)
    _fake_runtime(monkeypatch, lambda *args, **kwargs: _result())

    async def steps(**kwargs):
        yield "__stop__", {"stop_reason": server.SUSPENDED_STOP_REASON, "steps": 1, "tokens": 2, "result": result}

    monkeypatch.setattr(server, "_stream_leader_steps", steps)

    async def scenario():
        async with recovery_service.client() as client:
            response = await client.get("/api/stream", params={
                "task": task, "conversation_id": "same-conversation",
            })
            assert response.status_code == 200 and "event: suspended" in response.text
            rows = (await client.get("/api/runs")).json()["runs"]
            assert len(rows) == 1
            run_id = rows[0]["run_id"]
            assert server.CHECKPOINT_STORE.load(run_id).user_message_recorded
            before = (await client.get("/api/conversations/same-conversation")).json()["messages"]
            assert [(item["role"], item["content"]) for item in before] == [("user", task)]
            recovery_service.reopen()
            resumed = await client.post(f"/api/runs/{run_id}/resume")
            assert resumed.status_code == 200 and resumed.json()["success"]
            after = (await client.get("/api/conversations/same-conversation")).json()["messages"]
            assert [(item["role"], item["content"]) for item in after] == [
                ("user", task), ("assistant", "Finished answer"),
            ]
            assert (await client.get("/api/runs")).json()["runs"] == []
    asyncio.run(scenario())
