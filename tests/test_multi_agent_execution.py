"""Cancellation must release real resources without losing completed model usage."""

from __future__ import annotations

import asyncio
import ctypes
import os
import threading
import time
from pathlib import Path

import pytest

from agent import (
    AgentRegistry, AgentSpec, FatalToolError, LLMResponse, MockLLM,
    MultiAgentOrchestrator, ReActAgent, RecoverableToolError, RunBudget,
    ToolCall, ToolRegistry, Usage, tool,
)
from agent.execution_control import ExecutionCancelled, ExecutionControl, get_execution_control, use_execution_control
from agent.jobs.process import IsolatedToolExecution
from agent.multi_agent.models import ExecutionState, TaskStatus
from agent.retry import TransientLLMError
from agent.state.context import ExecutionContext
from agent.tool_execution import BoundedToolExecution
from agent.trigger.dispatch import ToolDispatcher


class _HeldLLM(MockLLM):
    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls = 0

    def chat(self, messages, tools=None):
        self.calls += 1
        self.entered.set()
        assert self.release.wait(8), "Test must release its deliberately noncooperative fake."
        return LLMResponse(content="late answer", usage=Usage(3, 2))


class _FastLLM(MockLLM):
    def chat(self, messages, tools=None):
        return LLMResponse(content="done", usage=Usage(2, 1))


def _registry(llm: MockLLM) -> AgentRegistry:
    registry = AgentRegistry()
    registry.register(AgentSpec("worker", "Run a unit of work."),
                      lambda: ReActAgent(llm=llm, tools=ToolRegistry()))
    return registry


def test_worker_parent_cancellation_propagates_without_child_cancelling_siblings():
    class ControlledLLM(_FastLLM):
        def __init__(self):
            super().__init__()
            self.entered = threading.Event()
            self.release = threading.Event()
            self.control = None

        def chat(self, messages, tools=None):
            self.control = get_execution_control()
            self.entered.set()
            while not self.release.wait(0.01):
                self.control.check()
            return super().chat(messages, tools)

    parent = ExecutionControl(None, threading.Event())
    first, second = ControlledLLM(), ControlledLLM()
    registry = AgentRegistry()
    registry.register(AgentSpec("first", "First child."),
                      lambda: ReActAgent(llm=first, tools=ToolRegistry()))
    registry.register(AgentSpec("second", "Second child."),
                      lambda: ReActAgent(llm=second, tools=ToolRegistry()))
    orchestrator = MultiAgentOrchestrator(registry, RunBudget(subagent_timeout_seconds=10))
    try:
        with use_execution_control(parent), orchestrator.leader_scope() as root:
            first_id = orchestrator.spawn_subagent("first", "wait first")["task_id"]
            second_id = orchestrator.spawn_subagent("second", "wait second")["task_id"]
            assert first.entered.wait(2) and second.entered.wait(2)
            assert first.control.parent is parent and second.control.parent is parent
            assert first.control.deadline is not None and second.control.deadline is not None
            orchestrator.cancel_subagent(first_id)
            assert not parent.cancel_event.is_set()
            second.control.check()
            assert orchestrator.get_subagent_status(second_id)["status"] == "running"
            parent.cancel_event.set()
            with pytest.raises(ExecutionCancelled):
                orchestrator.wait_subagents([second_id], 30)
            assert orchestrator.wait_for_stopped(root, 2) == []
            assert orchestrator.get_subagent_status(first_id)["status"] == "cancelled"
            assert orchestrator.get_subagent_status(second_id)["status"] == "cancelled"
    finally:
        first.release.set()
        second.release.set()
        orchestrator.close()


def test_parent_cancelled_queued_worker_never_prepares_an_agent():
    parent = ExecutionControl(None, threading.Event())
    held = _HeldLLM()
    prepared = []

    def factory():
        prepared.append("prepared")
        return ReActAgent(llm=held, tools=ToolRegistry())

    registry = AgentRegistry()
    registry.register(AgentSpec("worker", "Queued work."), factory)
    orchestrator = MultiAgentOrchestrator(registry, RunBudget(max_parallel_tasks=1))
    try:
        with use_execution_control(parent), orchestrator.leader_scope() as root:
            orchestrator.spawn_subagent("worker", "first")
            assert held.entered.wait(2)
            queued = orchestrator.spawn_subagent("worker", "second")["task_id"]
            parent.cancel_event.set()
            held.release.set()
            assert orchestrator.wait_for_stopped(root, 2) == []
            assert prepared == ["prepared"]
            assert orchestrator.get_subagent_status(queued)["status"] == "cancelled"
    finally:
        held.release.set()
        orchestrator.close()


def test_cancelled_worker_keeps_capacity_until_it_exits_and_charges_late_usage() -> None:
    llm = _HeldLLM()
    capacity = threading.BoundedSemaphore(1)
    first = MultiAgentOrchestrator(_registry(llm), RunBudget(max_total_tokens=10000), capacity=capacity)
    second = MultiAgentOrchestrator(_registry(_FastLLM()), capacity=capacity)
    try:
        with first.leader_scope() as root:
            task_id = first.spawn_subagent("worker", "first")["task_id"]
            assert llm.entered.wait(2)
            cancelled = first.cancel_subagent(task_id)
            assert cancelled["status"] == "cancelled"
            assert cancelled["execution_state"] == "stopping"
            assert cancelled["stopped_at"] is None
            assert not first.usage_complete(root)
            with second.leader_scope() as next_root:
                with pytest.raises(RecoverableToolError, match="capacity"):
                    second.spawn_subagent("worker", "second")
                llm.release.set()
                assert first.wait_for_stopped(root, 2) == []
                result = first.results_for_run(root)[0]
                assert result.stop_reason == "cancelled"
                assert not result.success
                assert result.tokens == 5
                assert result.execution_state == ExecutionState.STOPPED
                assert result.stopped_at >= result.cancel_requested_at
                assert first.token_budget_for_run(root)["spent_tokens"] == 5
                assert first.usage_complete(root)
                task_id = second.spawn_subagent("worker", "second")["task_id"]
                assert second.wait_subagents([task_id], 2)[0]["success"]
                assert second.wait_for_stopped(next_root, 2) == []
    finally:
        llm.release.set()
        first.close()
        second.close()


def test_timeout_remains_terminal_when_noncooperative_model_returns() -> None:
    llm = _HeldLLM()
    orchestrator = MultiAgentOrchestrator(
        _registry(llm), RunBudget(subagent_timeout_seconds=0.08, max_total_tokens=10000),
    )
    try:
        with orchestrator.leader_scope() as root:
            task_id = orchestrator.spawn_subagent("worker", "held")["task_id"]
            assert llm.entered.wait(2)
            result = orchestrator.wait_subagents([task_id], 2)[0]
            assert result["status"] == "timed_out"
            assert result["execution_state"] == "stopping"
            llm.release.set()
            assert orchestrator.wait_for_stopped(root, 2) == []
            result = orchestrator.get_subagent_status(task_id)
            assert result["status"] == "timed_out"
            assert result["execution_state"] == "stopped"
            assert result["result"]["execution_state"] == "stopped"
            assert result["result"]["tokens"] == 5
            assert not result["result"]["success"]
    finally:
        llm.release.set()
        orchestrator.close()


def test_close_reports_an_unstopped_thread_without_releasing_its_slot() -> None:
    llm = _HeldLLM()
    capacity = threading.BoundedSemaphore(1)
    orchestrator = MultiAgentOrchestrator(_registry(llm), capacity=capacity)
    try:
        with orchestrator.leader_scope() as root:
            task_id = orchestrator.spawn_subagent("worker", "held")["task_id"]
            assert llm.entered.wait(2)
            started = time.monotonic()
            assert orchestrator.close(timeout_seconds=0.02) == [task_id]
            assert time.monotonic() - started < 0.3
            assert not capacity.acquire(blocking=False)
            assert orchestrator.tasks_for_run(root)[0].execution_state == ExecutionState.STOPPING
            llm.release.set()
            assert orchestrator.close(timeout_seconds=2) == []
            assert capacity.acquire(blocking=False)
            capacity.release()
    finally:
        llm.release.set()
        orchestrator.close()


def test_cancel_queued_worker_prevents_its_factory_from_running() -> None:
    llm = _HeldLLM()
    count = []
    registry = AgentRegistry()

    def factory():
        count.append("created")
        return ReActAgent(llm=llm, tools=ToolRegistry())

    registry.register(AgentSpec("worker", "A held worker."), factory)
    orchestrator = MultiAgentOrchestrator(registry, RunBudget(max_parallel_tasks=1))
    try:
        with orchestrator.leader_scope():
            orchestrator.spawn_subagent("worker", "first")
            assert llm.entered.wait(2)
            queued_id = orchestrator.spawn_subagent("worker", "second")["task_id"]
            cancelled = orchestrator.cancel_subagent(queued_id)
            assert cancelled["execution_state"] == "stopped"
            assert cancelled["started_at"] is None
            assert cancelled["stopped_at"] is not None
            assert count == ["created"]
    finally:
        llm.release.set()
        orchestrator.close()


def test_worker_deadline_includes_initialization_and_no_model_starts_after_it() -> None:
    entered = threading.Event()
    release = threading.Event()
    model_calls = []

    class ObservedLLM(_FastLLM):
        def chat(self, messages, tools=None):
            model_calls.append("called")
            return super().chat(messages, tools)

    def factory():
        assert get_execution_control() is not None
        entered.set()
        assert release.wait(3)
        return ReActAgent(llm=ObservedLLM(), tools=ToolRegistry())

    registry = AgentRegistry()
    registry.register(AgentSpec("worker", "Initialize slowly."), factory)
    orchestrator = MultiAgentOrchestrator(registry, RunBudget(subagent_timeout_seconds=0.08))
    try:
        with orchestrator.leader_scope() as root:
            task_id = orchestrator.spawn_subagent("worker", "initialize")["task_id"]
            assert entered.wait(2)
            assert orchestrator.wait_subagents([task_id], 2)[0]["status"] == "timed_out"
            release.set()
            assert orchestrator.wait_for_stopped(root, 2) == []
            assert model_calls == []
    finally:
        release.set()
        orchestrator.close()


@tool
def _block_until_terminated(pid_path: str) -> str:
    Path(pid_path).write_text(str(os.getpid()), encoding="utf-8")
    while True:
        time.sleep(1)


def _pid_alive(pid: int) -> bool:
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
        return True
    except ProcessLookupError:
        return False


def test_worker_deadline_kills_noncooperative_tool_and_next_worker_runs(tmp_path: Path) -> None:
    events = []
    path = tmp_path / "tool-pid"

    class BlockingToolLLM(MockLLM):
        def chat(self, messages, tools=None):
            return LLMResponse(tool_calls=[ToolCall("block", _block_until_terminated.name,
                                                   {"pid_path": str(path)})], usage=Usage(2, 1))

    registry = AgentRegistry()
    registry.register(AgentSpec("blocked", "Block in an isolated process."), lambda: ReActAgent(
        llm=BlockingToolLLM(), tools=ToolRegistry([_block_until_terminated]),
        tool_execution=BoundedToolExecution(30, [_block_until_terminated.name], on_event=events.append),
    ))
    registry.register(AgentSpec("fast", "Complete normally."),
                      lambda: ReActAgent(llm=_FastLLM(), tools=ToolRegistry()))
    with MultiAgentOrchestrator(
        registry, RunBudget(max_parallel_tasks=1, subagent_timeout_seconds=3.0),
    ) as orchestrator:
        with orchestrator.leader_scope() as root:
            task_id = orchestrator.spawn_subagent("blocked", "block")["task_id"]
            outcome = orchestrator.wait_subagents([task_id], 6)[0]
            assert outcome["status"] == "timed_out"
            assert orchestrator.wait_for_stopped(root, 2) == []
            assert path.exists(), "The regression must enter the noncooperative tool."
            assert not _pid_alive(int(path.read_text(encoding="utf-8")))
            assert events[-1]["reaped"]
            next_id = orchestrator.spawn_subagent("fast", "next task")["task_id"]
            assert orchestrator.wait_subagents([next_id], 2)[0]["success"]


def test_bounded_policy_rejects_unknown_tools_before_side_effects() -> None:
    values = []

    @tool
    def unsafe() -> str:
        values.append("executed")
        return "done"

    registry = ToolRegistry([unsafe])
    policy = BoundedToolExecution(1)
    with pytest.raises(ValueError, match="no bounded"):
        policy.validate_registry(registry)
    with pytest.raises(FatalToolError, match="no bounded"):
        ToolDispatcher(registry, execution=policy).dispatch(ExecutionContext(), unsafe.name, {})
    assert values == []


def test_control_covers_context_preparation_and_is_not_leaked_to_the_caller() -> None:
    called = []

    class Provider:
        def prepare(self, task):
            called.append("prepared")
            return []

    control = ExecutionControl(time.monotonic() - 1, threading.Event())
    result = ReActAgent(llm=_FastLLM(), tools=ToolRegistry(), context_providers=[Provider()]).run(
        "do not prepare", execution_control=control,
    )
    assert result.stop_reason == "timed_out"
    assert result.steps == 0
    assert called == []
    assert get_execution_control() is None


def test_contract_timeout_can_tighten_but_cannot_extend_worker_deadline() -> None:
    seen = []

    class ObservedLLM(_FastLLM):
        def chat(self, messages, tools=None):
            seen.append(get_execution_control().remaining())
            return super().chat(messages, tools)

    with MultiAgentOrchestrator(_registry(ObservedLLM()), RunBudget(subagent_timeout_seconds=1)) as orchestrator:
        with orchestrator.leader_scope():
            first = orchestrator.spawn_subagent("worker", "short", {"timeout_seconds": 0.5})
            assert orchestrator.wait_subagents([first["task_id"]], 2)[0]["success"]
            second = orchestrator.spawn_subagent("worker", "long", {"timeout_seconds": 10})
            assert orchestrator.wait_subagents([second["task_id"]], 2)[0]["success"]
    assert 0 < seen[0] <= 0.5
    assert 0 < seen[1] <= 1


def test_failed_process_reaping_keeps_capacity_until_cleanup_retry_succeeds(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "held-pid"
    failed_cleanup = threading.Event()
    allow_cleanup = threading.Event()
    original_close = IsolatedToolExecution.close

    def close_when_allowed(self, **kwargs):
        if not allow_cleanup.is_set():
            raise RuntimeError("Injected process cleanup failure.")
        return original_close(self, **kwargs)

    monkeypatch.setattr(IsolatedToolExecution, "close", close_when_allowed)

    def observe(event):
        if event["event"] == "tool.process.cleanup_failed":
            failed_cleanup.set()

    class BlockingToolLLM(MockLLM):
        def chat(self, messages, tools=None):
            return LLMResponse(tool_calls=[ToolCall("block", _block_until_terminated.name,
                                                   {"pid_path": str(path)})], usage=Usage(2, 1))

    registry = AgentRegistry()
    registry.register(AgentSpec("worker", "Block in a process."), lambda: ReActAgent(
        llm=BlockingToolLLM(), tools=ToolRegistry([_block_until_terminated]),
        tool_execution=BoundedToolExecution(30, [_block_until_terminated.name], on_event=observe),
    ))
    capacity = threading.BoundedSemaphore(1)
    orchestrator = MultiAgentOrchestrator(
        registry, RunBudget(subagent_timeout_seconds=2), capacity=capacity,
    )
    try:
        with orchestrator.leader_scope() as root:
            task_id = orchestrator.spawn_subagent("worker", "block")["task_id"]
            assert failed_cleanup.wait(5)
            assert orchestrator.wait_for_stopped(root, 0.05) == [task_id]
            assert orchestrator.get_subagent_status(task_id)["execution_state"] == "stopping"
            assert not capacity.acquire(blocking=False)
            assert path.exists()
            assert _pid_alive(int(path.read_text(encoding="utf-8")))
            allow_cleanup.set()
            assert orchestrator.wait_for_stopped(root, 2) == []
            assert not _pid_alive(int(path.read_text(encoding="utf-8")))
            assert capacity.acquire(blocking=False)
            capacity.release()
    finally:
        allow_cleanup.set()
        orchestrator.close()


def test_async_model_deadline_interrupts_wait_and_does_not_emit_late_text() -> None:
    closed = threading.Event()

    class SlowStream(MockLLM):
        async def astream(self, messages, tools=None):
            try:
                await asyncio.sleep(1)
                yield {"type": "text", "data": "late"}
            finally:
                closed.set()

    async def run():
        control = ExecutionControl(time.monotonic() + 0.05, threading.Event())
        started = time.monotonic()
        events = [event async for event in ReActAgent(llm=SlowStream(), tools=ToolRegistry()).aiter_run(
            "stream", execution_control=control,
        )]
        assert time.monotonic() - started < 0.4
        assert closed.is_set()
        assert not any(event.kind == "text" for event in events)
        assert events[-1].data["result"].stop_reason == "timed_out"

    asyncio.run(run())


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), True, "slow", None])
def test_worker_timeout_rejects_invalid_configuration_before_scheduling(timeout) -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        RunBudget(subagent_timeout_seconds=timeout)


def test_async_cancellation_preserves_usage_received_in_the_same_chunk() -> None:
    cancellation = threading.Event()

    class UsageStream(MockLLM):
        async def astream(self, messages, tools=None):
            cancellation.set()
            yield {"type": "usage", "data": {"prompt_tokens": 10, "completion_tokens": 5}}

    async def run():
        control = ExecutionControl(time.monotonic() + 2, cancellation)
        events = [event async for event in ReActAgent(llm=UsageStream(), tools=ToolRegistry()).aiter_run(
            "stream", execution_control=control,
        )]
        result = events[-1].data["result"]
        assert result.stop_reason == "cancelled"
        assert result.tokens == 15
        assert result.token_budget["spent_tokens"] == 15
        assert result.token_budget["unknown_requests"] == 0

    asyncio.run(run())


def test_concurrent_cleanup_retries_never_reap_the_same_handle_twice() -> None:
    entered = threading.Event()
    release = threading.Event()
    calls = []

    class HeldCleanup:
        def close(self, **kwargs):
            calls.append("close")
            entered.set()
            assert release.wait(2)

    policy = BoundedToolExecution(1)
    policy.process._pending_cleanup["held"] = HeldCleanup()
    first = threading.Thread(target=policy.cleanup_pending, args=(1,))
    first.start()
    try:
        assert entered.wait(1)
        started = time.monotonic()
        assert not policy.cleanup_pending(0.01)
        assert time.monotonic() - started < 0.2
        assert calls == ["close"]
    finally:
        release.set()
        first.join(2)
    assert not first.is_alive()
    assert not policy.has_pending_cleanup()


def test_unknown_worker_usage_is_incomplete_even_without_a_root_token_budget() -> None:
    class FailedTransport(MockLLM):
        def chat(self, messages, tools=None):
            raise TransientLLMError("Transport ended before usage was received.")

    with MultiAgentOrchestrator(_registry(FailedTransport())) as orchestrator:
        with orchestrator.leader_scope() as root:
            task = orchestrator.spawn_subagent("worker", "try transport")
            result = orchestrator.wait_subagents([task["task_id"]], 2)[0]
            assert not result["success"]
            assert orchestrator.wait_for_stopped(root, 2) == []
            assert orchestrator.token_budget_for_run(root) is None
            assert not orchestrator.usage_complete(root)


def test_unknown_leader_usage_is_incomplete_without_a_root_token_budget() -> None:
    class FailedTransport(MockLLM):
        def chat(self, messages, tools=None):
            raise TransientLLMError("Transport ended before usage was received.")

    with MultiAgentOrchestrator(AgentRegistry()) as orchestrator:
        result = orchestrator.run_leader(ReActAgent(llm=FailedTransport(), tools=ToolRegistry()), "try")
        assert result.token_budget is None
        assert not result.usage_complete
        assert not orchestrator.usage_complete(result.root_run_id)
