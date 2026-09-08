"""Cancelling one MCP request drains its coroutine and preserves shared slots."""

from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import Future
from types import SimpleNamespace

import pytest

pytest.importorskip("mcp")
from mcp import types

from agent.execution_control import (
    DeadlineExceeded, ExecutionCancelled, ExecutionControl,
    get_execution_control, use_execution_control,
)
from agent.mcp import MCPManager, MCPServerConfig
from agent.mcp.client import _CallRequest
from agent.mcp.errors import MCPToolCallError


class ControlledClient:
    def __init__(self):
        self.started = {name: threading.Event() for name in ("a", "b", "c")}
        self.release = {name: threading.Event() for name in ("a", "b", "c")}
        self.finished = {name: threading.Event() for name in ("a", "b", "c")}
        self.calls = []
        self.controls = []
        self.timeouts = []
        self.closed = False
        self.release["c"].set()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        self.closed = True

    async def list_tools(self):
        return SimpleNamespace(tools=[])

    async def call_tool(self, name, arguments, read_timeout_seconds=None):
        self.calls.append(name)
        self.controls.append(get_execution_control())
        self.timeouts.append(read_timeout_seconds)
        self.started[name].set()
        try:
            while not self.release[name].is_set():
                await asyncio.sleep(0.005)
            return types.CallToolResult(content=[types.TextContent(text=name)])
        finally:
            # Detect a bridge that completes its Future before async cleanup,
            # or issues a second cancellation that interrupts cleanup itself.
            await asyncio.sleep(0.06)
            self.finished[name].set()


def _start_call(manager, name, control=None):
    outcome = []

    def call():
        try:
            with use_execution_control(control):
                outcome.append(manager.call("test", name, {}))
        except BaseException as exc:
            outcome.append(exc)

    thread = threading.Thread(target=call)
    thread.start()
    return thread, outcome


def _wait_for_pending(manager, count):
    observed = threading.Event()

    def inspect():
        if len(manager._calls) >= count:
            observed.set()
        elif not observed.is_set():
            manager._loop.call_later(0.005, inspect)

    manager._loop.call_soon_threadsafe(inspect)
    assert observed.wait(2), "MCP calls were not submitted"


def test_queued_cancellation_never_sends_tool_and_does_not_cancel_slot_owner():
    client = ControlledClient()
    config = MCPServerConfig.stdio(
        name="test", command="unused", max_concurrent_calls=1,
        slot_wait_timeout=5, call_timeout=5,
    )
    with MCPManager([config], client_factory=lambda _: client) as manager:
        blocker, first = _start_call(manager, "a")
        assert client.started["a"].wait(2)
        cancel = threading.Event()
        waiter, second = _start_call(
            manager, "b", ExecutionControl(time.monotonic() + 10, cancel)
        )
        _wait_for_pending(manager, 2)
        cancel.set()
        waiter.join(2)
        assert not waiter.is_alive()
        assert isinstance(second[0], ExecutionCancelled)
        assert client.calls == ["a"]
        assert blocker.is_alive()
        client.release["a"].set()
        blocker.join(2)
        assert first == ["a"]
        assert manager.call("test", "c", {}) == "c"


def test_cancelling_running_call_drains_cleanup_without_affecting_parallel_call():
    client = ControlledClient()
    config = MCPServerConfig.stdio(name="test", command="unused", max_concurrent_calls=2)
    with MCPManager([config], client_factory=lambda _: client) as manager:
        cancel = threading.Event()
        control = ExecutionControl(time.monotonic() + 10, cancel)
        first_thread, first = _start_call(manager, "a", control)
        second_thread, second = _start_call(manager, "b")
        assert client.started["a"].wait(2) and client.started["b"].wait(2)
        cancel.set()
        first_thread.join(2)
        assert not first_thread.is_alive()
        assert isinstance(first[0], ExecutionCancelled)
        assert client.finished["a"].is_set()
        assert second_thread.is_alive()
        assert not client.closed
        assert control in client.controls
        client.release["b"].set()
        second_thread.join(2)
        assert second == ["b"]
        assert manager.call("test", "c", {}) == "c"


def test_worker_deadline_bounds_mcp_request_and_waits_for_cleanup_before_return():
    client = ControlledClient()
    config = MCPServerConfig.stdio(name="test", command="unused", max_concurrent_calls=1)
    with MCPManager([config], client_factory=lambda _: client) as manager:
        control = ExecutionControl(time.monotonic() + 0.15, threading.Event())
        with use_execution_control(control), pytest.raises(DeadlineExceeded):
            manager.call("test", "a", {})
        assert client.finished["a"].is_set()
        assert 0 < client.timeouts[0] <= 0.15
        assert manager.call("test", "c", {}) == "c"


def test_server_call_timeout_waits_for_async_cleanup_without_worker_control():
    client = ControlledClient()
    config = MCPServerConfig.stdio(
        name="test", command="unused", max_concurrent_calls=1, call_timeout=0.03,
    )
    with MCPManager([config], client_factory=lambda _: client) as manager:
        with pytest.raises(MCPToolCallError, match="call timeout"):
            manager.call("test", "a", {})
        assert client.finished["a"].is_set()
        assert not manager._calls
        assert not manager._cancelled_calls


def test_cancel_is_sent_only_once_without_python_311_task_cancelling_api():
    class LegacyTask:
        def __init__(self):
            self.cancel_count = 0

        def done(self):
            return False

        def cancel(self):
            self.cancel_count += 1

        def result(self):
            raise asyncio.CancelledError()

    manager = MCPManager([])
    task = LegacyTask()
    request = _CallRequest("call", "server", "tool", {}, None)
    request.cancellation_error = ExecutionCancelled("stop")
    manager._calls[request.call_id] = task
    manager._cancel_call(request.call_id)
    manager._cancel_call(request.call_id)
    assert task.cancel_count == 1
    future = Future()
    manager._finish_call(request, future, task)
    assert isinstance(future.exception(), ExecutionCancelled)
    assert request.call_id not in manager._calls
    assert request.call_id not in manager._cancelled_calls
    manager._cancel_call(request.call_id)
    assert task.cancel_count == 1
