"""Exercise resource cleanup at boundaries ordinary stream tests do not enter."""

from __future__ import annotations

import asyncio
import threading
from contextlib import contextmanager

import pytest

from app import server
from app.streaming import StreamLifetime
from agent import AdmissionTicket, AgentGateway


def _gateway(monkeypatch):
    gateway = AgentGateway(max_concurrency=1, rate_limit=100, queue_timeout=0.05)
    monkeypatch.setattr(server, "GATEWAY", gateway)
    return gateway


def _assert_available(gateway):
    with gateway.admit():
        pass


@pytest.mark.parametrize("point", ["_plan_run", "_build_leader_runtime"])
def test_stream_initialization_failure_releases_admission(monkeypatch, point):
    gateway = _gateway(monkeypatch)

    def fail(*args, **kwargs):
        raise ValueError("fixture initialization failure")

    monkeypatch.setattr(server, point, fail)

    async def check():
        response = await server.stream("calculate 2 + 2")
        assert "event: request_started" in await response.body_iterator.__anext__()
        with pytest.raises(ValueError, match="fixture initialization"):
            await response.body_iterator.__anext__()
        _assert_available(gateway)

    asyncio.run(check())


def test_session_write_failure_releases_stream_admission(monkeypatch):
    gateway = _gateway(monkeypatch)

    class BrokenHistory:
        def __init__(self, *args, **kwargs):
            pass

        def record_user_message(self, task, *, request_run_id=None):
            raise OSError("fixture storage failure")

    monkeypatch.setattr(server, "SessionContextProvider", BrokenHistory)

    async def check():
        response = await server.stream("calculate 2 + 2", conversation_id="fixture")
        with pytest.raises(OSError, match="fixture storage"):
            await response.body_iterator.__anext__()
        _assert_available(gateway)

    asyncio.run(check())


def test_closing_an_unstarted_body_still_releases_admission(monkeypatch):
    gateway = _gateway(monkeypatch)

    async def check():
        response = await server.stream("hello")
        await response.body_iterator.aclose()
        await response.body_iterator.aclose()
        _assert_available(gateway)

    asyncio.run(check())


def test_runtime_cleanup_error_cannot_skip_admission_cleanup(monkeypatch):
    gateway = _gateway(monkeypatch)
    build = server._build_leader_runtime

    def wrapped(*args, **kwargs):
        orchestrator, agent = build(*args, **kwargs)
        close = orchestrator.close

        def broken_close():
            close()
            raise RuntimeError("fixture close failure")

        orchestrator.close = broken_close
        return orchestrator, agent

    monkeypatch.setattr(server, "_build_leader_runtime", wrapped)

    async def check():
        response = await server.stream("hello")
        assert "event: request_started" in await response.body_iterator.__anext__()
        await response.body_iterator.__anext__()
        with pytest.raises(RuntimeError, match="fixture close"):
            await response.body_iterator.aclose()
        _assert_available(gateway)

    asyncio.run(check())


def test_asgi_send_failure_before_body_start_releases_admission(monkeypatch):
    gateway = _gateway(monkeypatch)

    async def check():
        response = await server.stream("hello")

        async def receive():
            await asyncio.Event().wait()

        async def send(message):
            raise OSError("fixture client disconnected")

        with pytest.raises(Exception):
            await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)
        _assert_available(gateway)

    asyncio.run(check())


def test_cancelled_admission_releases_a_late_acquisition():
    started = threading.Event()
    allowed = threading.Event()
    released = threading.Event()

    @contextmanager
    def delayed_admission():
        started.set()
        assert allowed.wait(3)
        try:
            yield
        finally:
            released.set()

    async def check():
        lifetime = StreamLifetime()
        task = asyncio.create_task(lifetime.acquire(delayed_admission))
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        await asyncio.sleep(0.02)
        assert not task.done()
        allowed.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await asyncio.to_thread(released.wait, 2)

    try:
        asyncio.run(check())
    finally:
        allowed.set()


def test_cancelled_cleanup_wait_does_not_cancel_resource_release():
    started = threading.Event()
    allowed = threading.Event()
    released = threading.Event()

    def slow_cleanup():
        started.set()
        assert allowed.wait(3)
        released.set()

    async def check():
        lifetime = StreamLifetime()
        lifetime.add_cleanup(slow_cleanup)
        task = asyncio.create_task(lifetime.aclose())
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        allowed.set()
        await lifetime.aclose()
        assert released.is_set()

    try:
        asyncio.run(check())
    finally:
        allowed.set()


@pytest.mark.parametrize("asgi_disconnect", [False, True], ids=["task-cancel", "asgi-disconnect"])
def test_cancelling_a_stream_keeps_admission_until_the_tool_thread_exits(monkeypatch, asgi_disconnect):
    from agent import FunctionTool, LLMResponse, MockLLM, ReActAgent, ToolCall, ToolRegistry
    from agent.trigger.router import StaticRouter

    gateway = _gateway(monkeypatch)
    started = threading.Event()
    allowed = threading.Event()
    finished = threading.Event()
    build = server._build_leader_runtime

    def slow_tool() -> str:
        started.set()
        assert allowed.wait(5)
        finished.set()
        return "done"

    class SlowToolLLM(MockLLM):
        def chat(self, messages, tools=None):
            return LLMResponse(tool_calls=[ToolCall("slow", "slow_tool", {})])

    def build_slow_runtime(*args, **kwargs):
        orchestrator, _ = build(*args, **kwargs)
        agent = ReActAgent(llm=SlowToolLLM(), tools=ToolRegistry([FunctionTool(slow_tool)]))
        return orchestrator, agent

    monkeypatch.setattr(server, "_build_leader_runtime", build_slow_runtime)
    monkeypatch.setattr(server, "_plan_run", StaticRouter().route)

    async def check():
        response = await server.stream("run the slow tool")
        disconnect = asyncio.Event()

        async def receive():
            await disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            pass

        async def consume():
            async for _ in response.body_iterator:
                pass

        if asgi_disconnect:
            task = asyncio.create_task(response(
                {"type": "http", "asgi": {"spec_version": "2.3"}}, receive, send
            ))
        else:
            task = asyncio.create_task(consume())
        assert await asyncio.to_thread(started.wait, 2)
        if asgi_disconnect:
            disconnect.set()
        else:
            task.cancel()
        # Give cancellation a chance to reach the in-flight effect.
        await asyncio.sleep(0.02)
        assert not task.done()
        assert not finished.is_set()
        assert gateway.concurrency_guard.available == 0
        if not asgi_disconnect:
            task.cancel()
            await asyncio.sleep(0.02)
            assert not task.done()
            assert gateway.concurrency_guard.available == 0
        allowed.set()
        if asgi_disconnect:
            await asyncio.wait_for(task, 2)
        else:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2)
        assert finished.is_set()
        _assert_available(gateway)

    try:
        asyncio.run(check())
    finally:
        allowed.set()


def test_default_model_astream_waits_for_its_blocking_call_after_cancellation():
    from agent import LLMResponse, MockLLM

    started = threading.Event()
    allowed = threading.Event()
    finished = threading.Event()

    class SlowLLM(MockLLM):
        def chat(self, messages, tools=None):
            started.set()
            assert allowed.wait(5)
            finished.set()
            return LLMResponse(content="done")

    async def check():
        iterator = SlowLLM().astream([])
        task = asyncio.create_task(iterator.__anext__())
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        await asyncio.sleep(0.02)
        assert not task.done()
        assert not finished.is_set()
        allowed.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
        assert finished.is_set()
        await iterator.aclose()

    try:
        asyncio.run(check())
    finally:
        allowed.set()


def test_closing_stream_after_attachment_receipt_releases_admission(monkeypatch):
    from app.attachments import UploadedMessage

    gateway = _gateway(monkeypatch)
    from agent.memory.session import InMemorySessionStore

    monkeypatch.setattr(server, "SESSION_STORE", InMemorySessionStore())
    uploaded = UploadedMessage("Read the file", "attachment-test", [], [])

    async def check():
        response = await server._stream_response(
            uploaded.task, conversation_id=uploaded.conversation_id, uploaded=uploaded,
        )
        first = await response.body_iterator.__anext__()
        assert "event: request_started" in first
        first = await response.body_iterator.__anext__()
        assert "event: attachments" in first
        assert gateway.concurrency_guard.available == 0
        await response.body_iterator.aclose()
        _assert_available(gateway)

    asyncio.run(check())


def test_async_ticket_is_owned_until_lifetime_closes():
    released = []
    ticket = AdmissionTicket("fixture", 0, lambda: released.append(True))

    async def admit():
        return ticket

    async def check():
        lifetime = StreamLifetime()
        await lifetime.acquire_ticket(admit)
        assert not ticket.released
        await lifetime.aclose()
        await lifetime.aclose()
        assert ticket.released
        assert released == [True]

    asyncio.run(check())


@pytest.mark.parametrize("cancelled", [False, True])
def test_async_admission_failure_closes_lifetime(cancelled):
    closed = []

    async def admit():
        if cancelled:
            raise asyncio.CancelledError()
        raise ValueError("fixture rejection")

    async def check():
        lifetime = StreamLifetime()
        lifetime.add_cleanup(lambda: closed.append(True))
        with pytest.raises(asyncio.CancelledError if cancelled else ValueError):
            await lifetime.acquire_ticket(admit)
        assert closed == [True]
        with pytest.raises(RuntimeError, match="already closed"):
            lifetime.add_cleanup(lambda: None)

    asyncio.run(check())


def test_ticket_received_after_lifetime_closed_is_released_immediately():
    async def check():
        lifetime = StreamLifetime()
        started, allowed = asyncio.Event(), asyncio.Event()
        released = []
        ticket = AdmissionTicket("late", 0, lambda: released.append(True))

        async def admit():
            started.set()
            await allowed.wait()
            return ticket

        task = asyncio.create_task(lifetime.acquire_ticket(admit))
        await started.wait()
        await lifetime.aclose()
        allowed.set()
        await task
        assert ticket.released
        assert released == [True]

    asyncio.run(check())


def test_none_ticket_leaves_lifetime_available_for_cleanup():
    async def admit():
        return None

    async def check():
        lifetime = StreamLifetime()
        await lifetime.acquire_ticket(admit)
        closed = []
        lifetime.add_cleanup(lambda: closed.append(True))
        await lifetime.aclose()
        assert closed == [True]

    asyncio.run(check())
