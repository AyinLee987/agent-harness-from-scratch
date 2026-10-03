"""A disconnected caller must not leave foreground work or admission behind."""

from __future__ import annotations

import asyncio
import ctypes
import json
import multiprocessing
import os
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

import pytest
from fastapi import FastAPI
from starlette.requests import ClientDisconnect

from agent import AgentGateway, InMemoryCheckpointStore, LLMResponse, MockLLM, ToolCall, ToolRegistry, Usage, tool
from agent.async_utils import run_in_thread
from agent.execution_control import get_execution_control
from agent.state.checkpoints import RunCheckpoint
from agent.state.context import ExecutionContext
from agent.tool_execution import ProcessToolExecution, TOOL_EXECUTION_EVENTS_KEY
from agent.trigger.dispatch import ToolDispatcher
from app import server
from app.request_lifetime import RequestCancellationMiddleware
from agent.token_budget import TokenBudget

def _resumable(checkpoint):
    """Add the root ledger the server stores with every resumable checkpoint."""
    return {**checkpoint, server.ROOT_BUDGET_CHECKPOINT_KEY: TokenBudget(100_000).snapshot()}


@pytest.mark.parametrize("stage", ["checkpoint", "session"])
def test_disconnect_during_finalization_waits_for_the_write(monkeypatch: Any, stage: str) -> None:
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    controls = []

    def write(*args: Any, **kwargs: Any) -> str:
        controls.append(get_execution_control())
        entered.set()
        assert release.wait(5)
        finished.set()
        return "saved-checkpoint"

    result = server.MultiAgentRunResult(
        root_run_id="root", answer="done", success=stage == "session", steps=1,
        tokens=1, stop_reason="finished" if stage == "session" else server.SUSPENDED_STOP_REASON,
        trajectory=[], subagents=[],
    )
    _fake_runtime(monkeypatch, lambda *args: result, threading.Event())
    monkeypatch.setattr(server, "GATEWAY", None)
    monkeypatch.setattr(server, "_worker_result_snapshot", lambda runtime, value: (value, []))
    monkeypatch.setattr(server, "_save_checkpoint", write)
    monkeypatch.setattr(server, "SessionContextProvider", lambda *args, **kwargs: SimpleNamespace(record_turn=write))

    async def exercise() -> None:
        connection = _Connection(payload={"task": "work", "conversation_id": "conversation"})
        request = connection.start(_routes())
        try:
            await _wait_until(entered.is_set)
            connection.disconnect()
            await _wait_until(lambda: controls[0].cancel_event.is_set())
            assert not request.done()
            assert not finished.is_set()
        finally:
            release.set()
            await asyncio.wait_for(request, 5)
        assert finished.is_set()
        assert not connection.sent

    asyncio.run(exercise())


class _Connection:
    def __init__(self, path: str = "/api/run", *, spec: str = "2.4",
                 payload: Optional[Dict[str, Any]] = None,
                 fail_send: Optional[Callable[[Dict[str, Any]], bool]] = None) -> None:
        body = json.dumps(payload or {"task": "work"}).encode()
        method = "GET" if path == "/api/stream" else "POST"
        self.scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": spec},
            "http_version": "1.1", "method": method, "scheme": "http", "path": path,
            "raw_path": path.encode(), "query_string": b"task=work", "root_path": "",
            "headers": [(b"content-type", b"application/json")],
            "server": ("test", 80), "client": ("test", 1234),
        }
        self.incoming: asyncio.Queue = asyncio.Queue()
        self.incoming.put_nowait({"type": "http.request", "body": body, "more_body": False})
        self.sent: List[Dict[str, Any]] = []
        self.fail_send = fail_send

    async def receive(self) -> Dict[str, Any]:
        return await self.incoming.get()

    async def send(self, message: Dict[str, Any]) -> None:
        if self.fail_send is not None and self.fail_send(message):
            raise OSError("The test client disconnected while sending.")
        self.sent.append(dict(message))

    def disconnect(self) -> None:
        self.incoming.put_nowait({"type": "http.disconnect"})

    def start(self, app: Any) -> asyncio.Task:
        return asyncio.create_task(app(self.scope, self.receive, self.send))


async def _wait_until(predicate: Callable[[], bool], timeout: float = 4.0) -> None:
    async def wait() -> None:
        while not predicate():
            await asyncio.sleep(0.005)
    await asyncio.wait_for(wait(), timeout)


class _BlockedWork:
    def __init__(self) -> None:
        self.entered = threading.Event()
        self.cancel_observed = threading.Event()
        self.release_cleanup = threading.Event()
        self.exited = threading.Event()
        self.control = None

    def __call__(self, *_: Any, **__: Any) -> Any:
        self.control = get_execution_control()
        assert self.control is not None
        assert self.control.deadline is None
        self.entered.set()
        try:
            assert self.control.cancel_event.wait(5), "Disconnect never reached the blocking call."
            self.cancel_observed.set()
            assert self.release_cleanup.wait(5), "Test did not release worker cleanup."
            self.control.check()
            raise AssertionError("Cancelled work resumed.")
        finally:
            self.exited.set()


def _routes() -> Any:
    app = FastAPI()
    app.add_api_route("/api/run", server.run, methods=["POST"])
    app.add_api_route("/api/stream", server.stream, methods=["GET"])
    app.add_api_route("/api/runs/{run_id}/resume", server.resume_run, methods=["POST"])
    return RequestCancellationMiddleware(app)


def _fake_runtime(monkeypatch: Any, work: Callable[..., Any], closed: threading.Event) -> None:
    orchestrator = SimpleNamespace(run_leader=work, leader_scope=lambda: nullcontext("root"))
    leader = SimpleNamespace(tools=ToolRegistry([]), max_steps=2)
    monkeypatch.setattr(server, "_build_leader_runtime", lambda *args, **kwargs: (orchestrator, leader))
    monkeypatch.setattr(server, "close_worker_runtime", lambda value, **kwargs: closed.set())
    monkeypatch.setattr(server, "_plan_run", lambda task: server.RunPlan(server.Route.REACT, task, task, False))


@pytest.mark.parametrize("path", ["/api/run", "/api/stream"])
def test_disconnect_during_routing_waits_for_owned_thread_cleanup(monkeypatch: Any, path: str) -> None:
    work = _BlockedWork()
    gateway = AgentGateway(max_concurrency=1)
    monkeypatch.setattr(server, "GATEWAY", gateway)
    monkeypatch.setattr(server, "_plan_run", work)

    async def exercise() -> None:
        connection = _Connection(path)
        request = connection.start(_routes())
        try:
            await _wait_until(work.entered.is_set)
            connection.disconnect()
            await _wait_until(work.cancel_observed.is_set)
            assert not request.done()
            assert gateway.concurrency_guard.available == 0
            if path == "/api/stream":
                assert any(b"event: request_started" in item.get("body", b"") for item in connection.sent)
                assert not any(b"event: done" in item.get("body", b"") for item in connection.sent)
            else:
                assert not connection.sent
        finally:
            work.release_cleanup.set()
            connection.disconnect()
            await asyncio.wait_for(request, 5)
        assert work.exited.is_set()
        assert gateway.concurrency_guard.available == 1
        assert gateway.queue.size == 0
        assert get_execution_control() is None

    asyncio.run(exercise())


@pytest.mark.parametrize("path", ["/api/run", "/api/runs/checkpoint/resume"])
def test_disconnect_during_nonstream_execution_drains_runtime(monkeypatch: Any, path: str) -> None:
    work = _BlockedWork()
    closed = threading.Event()
    gateway = AgentGateway(max_concurrency=1)
    monkeypatch.setattr(server, "GATEWAY", gateway)
    checkpoints = InMemoryCheckpointStore()
    checkpoints.save(RunCheckpoint(run_id="checkpoint", task="work", checkpoint=_resumable({}), pending_job_ids=[]))
    monkeypatch.setattr(server, "CHECKPOINT_STORE", checkpoints)
    _fake_runtime(monkeypatch, work, closed)

    async def exercise() -> None:
        connection = _Connection(path)
        request = connection.start(_routes())
        try:
            await _wait_until(work.entered.is_set)
            connection.disconnect()
            await _wait_until(work.cancel_observed.is_set)
            assert not request.done()
            assert not closed.is_set()
            assert gateway.concurrency_guard.available == 0
        finally:
            work.release_cleanup.set()
            connection.disconnect()
            await asyncio.wait_for(request, 5)
        assert work.exited.is_set() and closed.is_set()
        assert gateway.concurrency_guard.available == 1
        assert not connection.sent
        if path.endswith("/resume"):
            interrupted = checkpoints.load("checkpoint")
            assert interrupted.status.value == "interrupted"
            assert interrupted.claim_owner is None
            assert interrupted.checkpoint == {}

    asyncio.run(exercise())


@pytest.mark.parametrize("spec", ["2.3", "2.4"])
def test_stream_disconnect_while_no_tokens_arrive_cancels_and_drains(monkeypatch: Any, spec: str) -> None:
    work = _BlockedWork()
    closed = threading.Event()
    gateway = AgentGateway(max_concurrency=1)
    monkeypatch.setattr(server, "GATEWAY", gateway)
    _fake_runtime(monkeypatch, work, closed)

    async def steps(**kwargs: Any) -> Any:
        await run_in_thread(work)
        yield "answer", {"text": "unreachable"}

    monkeypatch.setattr(server, "_stream_leader_steps", steps)

    async def exercise() -> None:
        connection = _Connection("/api/stream", spec=spec)
        request = connection.start(_routes())
        try:
            await _wait_until(work.entered.is_set)
            assert any(message["type"] == "http.response.start" for message in connection.sent)
            connection.disconnect()
            await _wait_until(work.cancel_observed.is_set)
            assert not request.done()
            assert gateway.concurrency_guard.available == 0
        finally:
            work.release_cleanup.set()
            connection.disconnect()
            await asyncio.wait_for(request, 5)
        assert closed.is_set() and work.exited.is_set()
        assert gateway.concurrency_guard.available == 1
        assert not any(b"unreachable" in message.get("body", b"") for message in connection.sent)

    asyncio.run(exercise())


@pytest.mark.parametrize("before_runtime", [False, True])
def test_stream_send_failure_signals_cancellation_before_runtime_cleanup(monkeypatch: Any, before_runtime: bool) -> None:
    closed = threading.Event()
    observed = []
    monkeypatch.setattr(server, "GATEWAY", None)
    _fake_runtime(monkeypatch, lambda *args: None, closed)

    def close(runtime: Any, **kwargs: Any) -> None:
        control = get_execution_control()
        observed.append(control is not None and control.cancel_event.is_set())
        closed.set()

    monkeypatch.setattr(server, "close_worker_runtime", close)

    async def exercise() -> None:
        connection = _Connection("/api/stream", fail_send=lambda message: (
            message["type"] == "http.response.body"
            and (before_runtime or b"event: routing" in message.get("body", b""))
        ))
        result = await asyncio.gather(connection.start(_routes()), return_exceptions=True)
        assert result[0] is None or isinstance(result[0], (OSError, ClientDisconnect, asyncio.CancelledError))
        assert closed.is_set() is not before_runtime
        assert observed == ([] if before_runtime else [True])

    asyncio.run(exercise())


def test_one_disconnect_does_not_cancel_another_request_or_leak_context() -> None:
    controls = {}
    entered = {}
    releases = {}

    async def endpoint(scope: Dict[str, Any], receive: Any, send: Any) -> None:
        key = scope["query_string"]
        controls[key] = get_execution_control()
        entered[key].set()
        await releases[key].wait()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"done"})

    async def exercise() -> None:
        app = RequestCancellationMiddleware(endpoint)
        first, second = _Connection(), _Connection()
        first.scope["query_string"], second.scope["query_string"] = b"first", b"second"
        for key in (b"first", b"second"):
            entered[key], releases[key] = asyncio.Event(), asyncio.Event()
        first_task, second_task = first.start(app), second.start(app)
        try:
            await asyncio.wait_for(asyncio.gather(*(event.wait() for event in entered.values())), 4)
            first.disconnect()
            await asyncio.wait_for(first_task, 4)
            assert controls[b"first"].cancel_event.is_set()
            assert not controls[b"second"].cancel_event.is_set()
            assert controls[b"first"] is not controls[b"second"]
            assert not second_task.done()
            releases[b"second"].set()
            await asyncio.wait_for(second_task, 4)
            assert not controls[b"second"].cancel_event.is_set()
            assert get_execution_control() is None
        finally:
            for event in releases.values():
                event.set()
            await asyncio.gather(first_task, second_task, return_exceptions=True)

    asyncio.run(exercise())


@pytest.mark.parametrize("path", ["/api/run", "/api/stream", "/api/runs/checkpoint/resume"])
def test_queued_disconnect_never_starts_agent_work(monkeypatch: Any, path: str) -> None:
    gateway = AgentGateway(max_concurrency=1, queue_timeout=5)
    calls = []
    monkeypatch.setattr(server, "GATEWAY", gateway)
    monkeypatch.setattr(server, "_plan_run", lambda *args: calls.append("planned"))
    monkeypatch.setattr(server, "_build_leader_runtime", lambda *args, **kwargs: calls.append("built"))
    checkpoints = InMemoryCheckpointStore()
    checkpoints.save(RunCheckpoint(run_id="checkpoint", task="work", checkpoint=_resumable({}), pending_job_ids=[]))
    monkeypatch.setattr(server, "CHECKPOINT_STORE", checkpoints)

    async def exercise() -> None:
        with gateway.admit():
            connection = _Connection(path)
            request = connection.start(_routes())
            await _wait_until(lambda: gateway.queue.size == 1)
            connection.disconnect()
            await asyncio.wait_for(request, 4)
            assert not calls
            assert gateway.queue.size == 0
            assert gateway.concurrency_guard.available == 0
        assert gateway.concurrency_guard.available == 1
        assert not checkpoints.load("checkpoint").claim_owner

    asyncio.run(exercise())


@pytest.mark.parametrize("path,method", [("/api/jobs/job", "DELETE"), ("/api/health", "GET"), ("/api/run", "GET")])
def test_other_routes_bypass_cancellation_pump(path: str, method: str) -> None:
    async def exercise() -> None:
        connection = _Connection(path)
        connection.scope["method"] = method
        observed = []

        async def endpoint(scope: Any, receive: Any, send: Any) -> None:
            observed.append(get_execution_control())
            assert receive == connection.receive and send == connection.send
            assert (await receive())["type"] == "http.request"

        await RequestCancellationMiddleware(endpoint)(connection.scope, connection.receive, connection.send)
        assert observed == [None]

    asyncio.run(exercise())


def test_repeated_external_task_cancellation_waits_for_worker_exit() -> None:
    work = _BlockedWork()

    async def endpoint(scope: Any, receive: Any, send: Any) -> None:
        await run_in_thread(work)

    async def exercise() -> None:
        connection = _Connection()
        request = connection.start(RequestCancellationMiddleware(endpoint))
        try:
            await _wait_until(work.entered.is_set)
            request.cancel()
            await _wait_until(work.cancel_observed.is_set)
            request.cancel()
            await asyncio.sleep(0)
            assert not request.done()
            assert not work.exited.is_set()
        finally:
            work.release_cleanup.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(request, 5)
        assert work.exited.is_set()
        assert get_execution_control() is None

    asyncio.run(exercise())


def test_multipart_body_is_preserved_and_completed_request_is_not_cancelled() -> None:
    async def exercise() -> None:
        connection = _Connection()
        connection.incoming = asyncio.Queue()
        parts = [b'{"task":', b'"one ', b'two"}']
        for index, part in enumerate(parts):
            connection.incoming.put_nowait({"type": "http.request", "body": part, "more_body": index < 2})
        observed = []

        async def endpoint(scope: Any, receive: Any, send: Any) -> None:
            control = get_execution_control()
            observed.append(control)
            body = []
            while True:
                message = await receive()
                assert message["type"] == "http.request"
                body.append(message["body"])
                if not message["more_body"]:
                    break
            assert body == parts
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"done"})
            connection.disconnect()
            await asyncio.sleep(0)
            assert not control.cancel_event.is_set()

        await asyncio.wait_for(connection.start(RequestCancellationMiddleware(endpoint)), 4)
        assert observed[0] is not None and not observed[0].cancel_event.is_set()
        assert get_execution_control() is None

    asyncio.run(exercise())


@pytest.mark.parametrize("path", ["/api/stream", "/api/runs/checkpoint/resume"])
def test_unused_body_fragments_cannot_block_disconnect_detection(path: str) -> None:
    work = _BlockedWork()

    async def endpoint(scope: Any, receive: Any, send: Any) -> None:
        await run_in_thread(work)

    async def exercise() -> None:
        connection = _Connection(path)
        connection.incoming = asyncio.Queue()
        for index in range(3):
            connection.incoming.put_nowait({"type": "http.request", "body": b"unused", "more_body": index < 2})
        request = connection.start(RequestCancellationMiddleware(endpoint))
        try:
            await _wait_until(work.entered.is_set)
            connection.disconnect()
            await _wait_until(work.cancel_observed.is_set)
            assert connection.incoming.empty()
            assert not request.done()
        finally:
            work.release_cleanup.set()
            connection.disconnect()
            await asyncio.wait_for(request, 5)
        assert work.exited.is_set()

    asyncio.run(exercise())


@tool
def _delayed_external_write(pid_path: str, result_path: str) -> str:
    """Expose entry into a noncooperative process before a delayed external write."""
    Path(pid_path).write_text(str(os.getpid()), encoding="utf-8")
    time.sleep(20)
    Path(result_path).write_text("late side effect", encoding="utf-8")
    return "done"


def _alive(pid: int) -> bool:
    if os.name == "nt":
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            assert kernel.GetExitCodeProcess(handle, ctypes.byref(code))
            return code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        status = Path(f"/proc/{pid}/stat")
        return not (status.exists() and status.read_text().split()[2] == "Z")
    except ProcessLookupError:
        return False


def test_http_disconnect_reaps_noncooperative_tool_before_releasing_admission(monkeypatch: Any, tmp_path: Path) -> None:
    pid_path, result_path = tmp_path / "pid", tmp_path / "late-result"
    ctx = ExecutionContext()
    closed = threading.Event()
    execution = ProcessToolExecution(15, [_delayed_external_write.name])
    dispatcher = ToolDispatcher(ToolRegistry([_delayed_external_write]), execution=execution)
    gateway = AgentGateway(max_concurrency=1)
    monkeypatch.setattr(server, "GATEWAY", gateway)

    def run_tool(*args: Any, **kwargs: Any) -> Any:
        return dispatcher.dispatch(ctx, _delayed_external_write.name,
                                   {"pid_path": str(pid_path), "result_path": str(result_path)})

    _fake_runtime(monkeypatch, run_tool, closed)

    async def exercise() -> None:
        connection = _Connection()
        request = connection.start(_routes())
        try:
            await _wait_until(pid_path.exists, timeout=10)
            pid = int(pid_path.read_text(encoding="utf-8"))
            assert _alive(pid)
            assert gateway.concurrency_guard.available == 0
            started = time.monotonic()
            connection.disconnect()
            await asyncio.wait_for(request, 4)
            assert time.monotonic() - started < 4
            assert not _alive(pid)
            assert pid not in {child.pid for child in multiprocessing.active_children()}
            assert not result_path.exists()
            assert closed.is_set()
            assert gateway.concurrency_guard.available == 1
            event = ctx.state[TOOL_EXECUTION_EVENTS_KEY][-1]
            assert event["reaped"] and event["outcome"] == "cancelled"
            assert not execution.has_pending_cleanup()
        finally:
            connection.disconnect()
            await asyncio.gather(request, return_exceptions=True)
            execution.cleanup_pending()

    asyncio.run(exercise())


def test_real_leader_runtime_isolates_and_cancels_registered_process_safe_tool(monkeypatch: Any, tmp_path: Path) -> None:
    pid_path, result_path = tmp_path / "leader-pid", tmp_path / "leader-late-result"
    events = []
    runtimes = []
    gateway = AgentGateway(max_concurrency=1)

    class ToolUsingLLM(MockLLM):
        def chat(self, messages: Any, tools: Any = None) -> LLMResponse:
            return LLMResponse(tool_calls=[ToolCall(
                id="delayed", name=_delayed_external_write.name,
                arguments={"pid_path": str(pid_path), "result_path": str(result_path)},
            )], usage=Usage(1, 1))

    monkeypatch.setattr(server, "GATEWAY", gateway)
    monkeypatch.setattr(server, "REGISTRY", ToolRegistry([_delayed_external_write]))
    monkeypatch.setattr(server, "_WORKER_PROCESS_SAFE_TOOLS", (_delayed_external_write,))
    monkeypatch.setattr(server, "_build_llm", ToolUsingLLM)
    monkeypatch.setattr(server, "_tool_selector", lambda: None)
    monkeypatch.setattr(server, "_plan_run", lambda task: server.RunPlan(server.Route.REACT, task, task, False))
    for name in ("RAG_PIPELINE", "MEMORY_MANAGER", "SKILL_REPOSITORY", "SANDBOX_MANAGER", "JOB_RUNNER"):
        monkeypatch.setattr(server, name, None)
    build_runtime = server._build_leader_runtime

    def build(*args: Any, **kwargs: Any) -> Any:
        orchestrator, leader = build_runtime(*args, **kwargs)
        leader.tool_execution.process.on_event = events.append
        runtimes.append((orchestrator, leader))
        return orchestrator, leader

    monkeypatch.setattr(server, "_build_leader_runtime", build)

    async def exercise() -> None:
        connection = _Connection()
        request = connection.start(_routes())
        try:
            await _wait_until(pid_path.exists, 10)
            pid = int(pid_path.read_text(encoding="utf-8"))
            assert _alive(pid)
            assert gateway.concurrency_guard.available == 0
            connection.disconnect()
            await asyncio.wait_for(request, 4)
            assert not _alive(pid)
            assert not result_path.exists()
            assert gateway.concurrency_guard.available == 1
            assert events[-1]["reaped"] and events[-1]["outcome"] == "cancelled"
            assert not runtimes[0][1].tool_execution.has_pending_cleanup()
        finally:
            connection.disconnect()
            await asyncio.gather(request, return_exceptions=True)
            for orchestrator, leader in runtimes:
                server.close_worker_runtime(orchestrator, execution_policy=leader.tool_execution)

    asyncio.run(exercise())


def test_post_stream_forwards_body_and_cancels_owned_work_on_disconnect():
    work = _BlockedWork()
    chunks = []

    async def app(scope, receive, send):
        while True:
            message = await receive()
            assert message["type"] == "http.request"
            chunks.append(message["body"])
            if not message.get("more_body", False):
                break
        await run_in_thread(work)

    async def exercise():
        connection = _Connection("/api/stream")
        connection.scope["method"] = "POST"
        connection.incoming.get_nowait()
        connection.incoming.put_nowait({"type": "http.request", "body": b"multipart-start", "more_body": True})
        connection.incoming.put_nowait({"type": "http.request", "body": b"multipart-end", "more_body": False})
        request = connection.start(RequestCancellationMiddleware(app))
        try:
            await _wait_until(work.entered.is_set)
            assert chunks == [b"multipart-start", b"multipart-end"]
            connection.disconnect()
            await _wait_until(work.cancel_observed.is_set)
            assert not request.done()
        finally:
            work.release_cleanup.set()
            connection.disconnect()
            await asyncio.wait_for(request, 5)
        assert work.exited.is_set()
        assert not connection.sent

    asyncio.run(exercise())
