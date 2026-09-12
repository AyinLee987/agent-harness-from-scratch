"""Exercise real process lifetime so timeout tests cannot pass with orphan work."""

from __future__ import annotations

import ctypes
import gc
import multiprocessing
import os
import threading
import time
from pathlib import Path

import pytest
import cloudpickle

from agent import FatalToolError, RecoverableToolError, ToolRegistry, tool
from agent.jobs.models import SuspendRun
from agent.jobs.process import IsolatedToolExecution
from agent.jobs.runner import JobCancelled
from agent.execution_control import ExecutionControl
from agent.state.context import ExecutionContext
from agent.tool_execution import (
    InProcessToolExecution, ProcessToolExecution, TOOL_CANCELLATION_EVENT_KEY,
    TOOL_DEADLINE_KEY, TOOL_EXECUTION_EVENTS_KEY,
)
from agent.trigger.dispatch import ToolDispatcher


@tool
def _write_file(path: str, value: str) -> str:
    Path(path).write_text(value, encoding="utf-8")
    return value


@tool
def _block_twenty_seconds(pid_path: str) -> str:
    Path(pid_path).write_text(str(os.getpid()), encoding="utf-8")
    time.sleep(20)
    return "too late"


@tool
def _spawn_blocked_child(pid_path: str) -> str:
    import subprocess
    import sys
    subprocess.Popen([
        sys.executable, "-c",
        "import os,sys,time; from pathlib import Path; "
        "Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(20)", pid_path,
    ])
    time.sleep(20)
    return "too late"


@tool
def _raise_classified(kind: str) -> str:
    if kind == "recoverable":
        raise RecoverableToolError("change arguments")
    if kind == "fatal":
        raise FatalToolError("do not retry")
    if kind == "cancelled":
        raise JobCancelled("job-original")
    if kind == "suspend":
        raise SuspendRun(["pending-1"])
    raise ValueError("unclassified")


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


def _dispatcher(selected_tool, timeout: float = 4.0, **kwargs) -> ToolDispatcher:
    return ToolDispatcher(
        ToolRegistry([selected_tool]),
        execution=ProcessToolExecution(timeout, [selected_tool.name], **kwargs),
    )


def _assert_reaped(ctx: ExecutionContext) -> None:
    events = ctx.state[TOOL_EXECUTION_EVENTS_KEY]
    assert events[-1]["event"] == "tool.process.completed"
    assert events[-1]["reaped"]
    assert not _alive(events[-1]["pid"])
    assert events[-1]["pid"] not in {child.pid for child in multiprocessing.active_children()}


def test_spawn_startup_survives_parent_garbage_collection(tmp_path: Path) -> None:
    path = tmp_path / "spawn-result.txt"
    invocation = IsolatedToolExecution(
        cloudpickle.dumps((_write_file, {"path": str(path), "value": "done"})),
        "startup-gc", 1024,
    )
    pid = invocation.process.pid
    try:
        gc.collect()
        assert invocation.connection.poll(10), "child did not finish startup"
        assert invocation.connection.recv() == ("ready", "")
        assert invocation.connection.poll(10), "child did not return a result"
        assert invocation.connection.recv() == ("result", "done")
        assert path.read_text(encoding="utf-8") == "done"
    finally:
        invocation.close()
    assert not _alive(pid)


def test_default_execution_retains_parent_memory_effects() -> None:
    values = []

    @tool
    def add(value: str) -> str:
        values.append(value)
        return value

    dispatcher = ToolDispatcher(ToolRegistry([add]))
    assert isinstance(dispatcher.execution, InProcessToolExecution)
    assert dispatcher.dispatch(ExecutionContext(), "add", {"value": "one"}) == "one"
    assert values == ["one"]


def test_isolation_requires_explicit_process_safe_declaration() -> None:
    values = []

    @tool
    def add(value: str) -> str:
        values.append(value)
        return value

    dispatcher = ToolDispatcher(ToolRegistry([add]), execution=ProcessToolExecution(1, []))
    with pytest.raises(FatalToolError, match="not declared process safe"):
        dispatcher.dispatch(ExecutionContext(), "add", {"value": "one"})
    assert values == []


def test_unserializable_declared_tool_fails_before_invocation() -> None:
    lock = threading.Lock()
    values = []

    @tool
    def locked() -> str:
        with lock:
            values.append("executed")
        return "done"

    ctx = ExecutionContext()
    with pytest.raises(FatalToolError, match="cannot be serialized"):
        _dispatcher(locked).dispatch(ctx, "locked", {})
    assert values == []
    assert TOOL_EXECUTION_EVENTS_KEY not in ctx.state


def test_isolated_result_and_external_write_are_visible_after_reaping(tmp_path: Path) -> None:
    ctx = ExecutionContext()
    events = []
    parent_pid = os.getpid()
    path = tmp_path / "value.txt"
    # The observer owns an unpickleable lock but stays exclusively in the parent.
    lock = threading.Lock()

    def observe(event: dict) -> None:
        with lock:
            assert os.getpid() == parent_pid
            events.append(event)

    result = _dispatcher(_write_file, on_event=observe).dispatch(
        ctx, _write_file.name, {"path": str(path), "value": "visible"},
    )
    assert result == "visible"
    assert path.read_text(encoding="utf-8") == "visible"
    assert [event["event"] for event in events] == [
        "tool.process.spawned", "tool.process.started", "tool.process.completed",
    ]
    _assert_reaped(ctx)


def test_twenty_second_tool_stops_before_three_second_deadline_without_worker(tmp_path: Path) -> None:
    ctx = ExecutionContext()
    path = tmp_path / "pid"
    started = time.monotonic()
    with pytest.raises(FatalToolError, match="deadline"):
        _dispatcher(_block_twenty_seconds, timeout=3).dispatch(
            ctx, _block_twenty_seconds.name, {"pid_path": str(path)},
        )
    elapsed = time.monotonic() - started
    assert path.exists(), "The test must actually enter the blocked tool."
    assert elapsed < 3.0
    assert ctx.state["__tool_timed_out__"]
    assert ctx.state[TOOL_EXECUTION_EVENTS_KEY][-1]["outcome"] == "timed_out"
    assert not _alive(int(path.read_text(encoding="utf-8")))
    _assert_reaped(ctx)


def test_deadline_also_terminates_descendant_process(tmp_path: Path) -> None:
    ctx = ExecutionContext()
    path = tmp_path / "child-pid"
    with pytest.raises(FatalToolError, match="deadline"):
        _dispatcher(_spawn_blocked_child, timeout=3).dispatch(
            ctx, _spawn_blocked_child.name, {"pid_path": str(path)},
        )
    assert path.exists()
    assert not _alive(int(path.read_text(encoding="utf-8")))
    _assert_reaped(ctx)


def test_parent_cancellation_interrupts_noncooperative_tool(tmp_path: Path) -> None:
    cancellation = threading.Event()
    ctx = ExecutionContext(state={TOOL_CANCELLATION_EVENT_KEY: cancellation})
    timers = []

    def observe(event: dict) -> None:
        if event["event"] == "tool.process.started":
            timer = threading.Timer(0.1, cancellation.set)
            timers.append(timer)
            timer.start()

    started = time.monotonic()
    try:
        with pytest.raises(JobCancelled):
            _dispatcher(_block_twenty_seconds, on_event=observe).dispatch(
                ctx, _block_twenty_seconds.name, {"pid_path": str(tmp_path / "pid")},
            )
    finally:
        for timer in timers:
            timer.join()
    assert time.monotonic() - started < 3
    assert ctx.state[TOOL_EXECUTION_EVENTS_KEY][-1]["outcome"] == "cancelled"
    _assert_reaped(ctx)


def test_parent_control_cancellation_reaps_tool_and_descendant(tmp_path: Path) -> None:
    parent = ExecutionControl(None, threading.Event())
    child = ExecutionControl(time.monotonic() + 10, threading.Event(), parent=parent)
    ctx = ExecutionContext(state={"__execution_control__": child,
                                  TOOL_CANCELLATION_EVENT_KEY: child.cancel_event})
    path = tmp_path / "descendant-pid"

    def cancel_after_child_starts():
        until = time.monotonic() + 6
        while not path.exists() and time.monotonic() < until:
            time.sleep(0.01)
        parent.cancel_event.set()

    owner = threading.Thread(target=cancel_after_child_starts)
    owner.start()
    try:
        with pytest.raises(JobCancelled):
            _dispatcher(_spawn_blocked_child, timeout=8).dispatch(
                ctx, _spawn_blocked_child.name, {"pid_path": str(path)},
            )
    finally:
        parent.cancel_event.set()
        owner.join(timeout=2)
    assert not owner.is_alive()
    assert path.exists(), "The test must enter the descendant process before cancellation."
    assert not child.cancel_event.is_set()
    assert not _alive(int(path.read_text(encoding="utf-8")))
    assert ctx.state[TOOL_EXECUTION_EVENTS_KEY][-1]["outcome"] == "cancelled"
    _assert_reaped(ctx)


def test_cancelled_or_expired_invocation_never_starts(tmp_path: Path) -> None:
    cancellation = threading.Event()
    cancellation.set()
    ctx = ExecutionContext(state={TOOL_CANCELLATION_EVENT_KEY: cancellation})
    dispatcher = _dispatcher(_write_file)
    arguments = {"path": str(tmp_path / "value"), "value": "unexpected"}
    with pytest.raises(JobCancelled):
        dispatcher.dispatch(ctx, _write_file.name, arguments)
    assert not (tmp_path / "value").exists()
    assert TOOL_EXECUTION_EVENTS_KEY not in ctx.state
    ctx = ExecutionContext(state={TOOL_DEADLINE_KEY: time.monotonic() - 1})
    with pytest.raises(FatalToolError, match="expired"):
        dispatcher.dispatch(ctx, _write_file.name, arguments)
    assert not (tmp_path / "value").exists()
    assert ctx.state["__tool_timed_out__"]


def test_run_deadline_tightens_per_tool_deadline(tmp_path: Path) -> None:
    ctx = ExecutionContext(state={TOOL_DEADLINE_KEY: time.monotonic() + 1.5})
    started = time.monotonic()
    with pytest.raises(FatalToolError, match="deadline"):
        _dispatcher(_block_twenty_seconds, timeout=20).dispatch(
            ctx, _block_twenty_seconds.name, {"pid_path": str(tmp_path / "pid")},
        )
    assert time.monotonic() - started < 1.6
    _assert_reaped(ctx)


@pytest.mark.parametrize("kind", ["recoverable", "fatal", "cancelled", "suspend", "unclassified"])
def test_isolation_preserves_tool_error_and_control_signal_contract(kind: str) -> None:
    ctx = ExecutionContext()
    dispatcher = _dispatcher(_raise_classified)
    if kind == "recoverable":
        assert dispatcher.dispatch(ctx, _raise_classified.name, {"kind": kind}) == (
            "ERROR calling '_raise_classified': change arguments"
        )
    else:
        error_type = {"fatal": FatalToolError, "cancelled": JobCancelled,
                      "suspend": SuspendRun, "unclassified": FatalToolError}[kind]
        with pytest.raises(error_type) as raised:
            dispatcher.dispatch(ctx, _raise_classified.name, {"kind": kind})
        if kind == "suspend":
            assert raised.value.job_ids == ["pending-1"]
        if kind == "cancelled":
            assert str(raised.value) == "Job job-original was cancelled."
    _assert_reaped(ctx)


def test_validation_remains_recoverable_without_starting_a_process() -> None:
    ctx = ExecutionContext()
    result = _dispatcher(_write_file).dispatch(ctx, _write_file.name, {"value": "x"})
    assert result.startswith("ERROR")
    assert TOOL_EXECUTION_EVENTS_KEY not in ctx.state


def test_observer_failure_does_not_lose_result_or_cleanup(tmp_path: Path) -> None:
    def broken_observer(event: dict) -> None:
        raise RuntimeError("trace unavailable")

    ctx = ExecutionContext()
    result = _dispatcher(_write_file, on_event=broken_observer).dispatch(
        ctx, _write_file.name, {"path": str(tmp_path / "value"), "value": "ok"},
    )
    assert result == "ok"
    _assert_reaped(ctx)


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan"), True])
def test_invalid_timeout_fails_at_setup(timeout: float) -> None:
    with pytest.raises(ValueError):
        ProcessToolExecution(timeout, [])
