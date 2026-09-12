"""A run's time budget survives retries and cancellation preserves usage."""

from __future__ import annotations

import threading
import time
import math

import pytest

from agent.errors import ControlSignal
from agent.execution_control import (
    DeadlineExceeded, ExecutionCancelled, ExecutionControl,
    get_execution_control, use_execution_control,
)
from agent.llm import LLMResponse, Usage
from agent.retry import RetryPolicy, call_with_retry
from agent.token_budget import TokenBudget, budget_scope, budgeted_chat


def test_cancellation_only_control_keeps_local_timeouts_and_child_isolation():
    parent = ExecutionControl(None, threading.Event())
    first = ExecutionControl(time.monotonic() + 20, threading.Event(), parent=parent)
    second = ExecutionControl(time.monotonic() + 20, threading.Event(), parent=parent)
    assert math.isinf(parent.remaining())
    assert parent.timeout(3) == 3
    first.cancel_event.set()
    with pytest.raises(ExecutionCancelled):
        first.check()
    second.check()
    assert not parent.cancel_event.is_set()
    parent.cancel_event.set()
    with pytest.raises(ExecutionCancelled):
        second.check()
    assert not second.cancel_event.is_set()


def test_child_remaining_observes_ancestor_deadline_without_copying_it(monkeypatch):
    monkeypatch.setattr(time, "monotonic", lambda: 100.0)
    ancestor = ExecutionControl(102.0, threading.Event())
    parent = ExecutionControl(None, threading.Event(), parent=ancestor)
    child = ExecutionControl(120.0, threading.Event(), parent=parent)
    assert child.remaining() == 2.0
    assert child.timeout(10.0) == 2.0


def test_child_backoff_observes_parent_event_without_cancelling_its_own_event():
    parent = ExecutionControl(None, threading.Event())
    waits = []

    class CancelParentOnWait(threading.Event):
        def wait(self, timeout=None):
            waits.append(timeout)
            parent.cancel_event.set()
            return False

    child = ExecutionControl(time.monotonic() + 30, CancelParentOnWait(), parent=parent)
    with pytest.raises(ExecutionCancelled):
        child.wait(20)
    assert waits == [0.05]
    assert not child.cancel_event.is_set()


def test_scope_restores_reference_and_expired_control_does_not_dispatch(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    control = ExecutionControl(120.0, threading.Event())
    assert get_execution_control() is None
    with use_execution_control(control):
        assert get_execution_control() is control
        assert control.timeout(60.0) == 20.0
        clock[0] = 115.0
        assert control.timeout(60.0) == 5.0
        clock[0] = 120.0
        calls = []
        with pytest.raises(DeadlineExceeded):
            call_with_retry(calls.append, policy=RetryPolicy(), operation="test")
        assert calls == []
    assert get_execution_control() is None


def test_retry_inherits_worker_remaining_without_resetting_each_attempt(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    control = ExecutionControl(10.0, threading.Event())
    attempts = []

    class RetryableError(Exception):
        status_code = 503

    def request(timeout):
        attempts.append(timeout)
        if len(attempts) == 1:
            clock[0] = 7.0
            raise RetryableError()
        return "done"

    with use_execution_control(control):
        assert call_with_retry(
            request, operation="test",
            policy=RetryPolicy(timeout_seconds=6, initial_backoff=0, jitter=0),
        ) == "done"
    assert attempts == [6.0, 3.0]


def test_retry_backoff_wakes_on_cancel_without_starting_another_request():
    class CancelOnWait(threading.Event):
        def wait(self, timeout=None):
            self.set()
            return True

    class RetryableError(Exception):
        status_code = 503

    attempts = []
    control = ExecutionControl(time.monotonic() + 30, CancelOnWait())

    def request(timeout):
        attempts.append(timeout)
        raise RetryableError()

    with use_execution_control(control), pytest.raises(ExecutionCancelled):
        call_with_retry(request, operation="test", policy=RetryPolicy(initial_backoff=20))
    assert len(attempts) == 1


def test_worker_deadline_includes_retry_backoff(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    waits = []

    class AdvanceOnWait(threading.Event):
        def wait(self, timeout=None):
            waits.append(timeout)
            clock[0] += timeout
            return False

    class RetryableError(Exception):
        status_code = 503

    calls = []

    def request(timeout):
        calls.append(timeout)
        clock[0] = 3.0
        raise RetryableError()

    with use_execution_control(ExecutionControl(5.0, AdvanceOnWait())):
        with pytest.raises(DeadlineExceeded):
            call_with_retry(
                request, operation="test",
                policy=RetryPolicy(initial_backoff=8, jitter=0),
            )
    assert calls == [5.0]
    assert waits == [2.0]


def test_control_signal_is_never_classified_as_provider_failure():
    signal = ExecutionCancelled("cancelled by owner")

    def request(timeout):
        raise signal

    with pytest.raises(ControlSignal) as caught:
        call_with_retry(request, operation="test", policy=RetryPolicy())
    assert caught.value is signal


def test_late_response_is_charged_before_deadline_signal_preserves_usage(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    response = LLMResponse(content="late", usage=Usage(10, 5))

    class LateLLM:
        def chat(self, messages, tools=None):
            clock[0] = 11.0
            return response

    budget = TokenBudget(1000)
    with use_execution_control(ExecutionControl(10.0, threading.Event())), budget_scope(budget):
        with pytest.raises(DeadlineExceeded) as caught:
            budgeted_chat(LateLLM(), [])
    assert budget.total_tokens == 15
    assert budget.snapshot()["pending_requests"] == 0
    assert budget.snapshot()["unknown_requests"] == 0
    assert caught.value.response is response
    assert caught.value.usage is response.usage


def test_pre_cancelled_model_call_does_not_reserve_or_dispatch():
    cancel = threading.Event()
    cancel.set()
    budget = TokenBudget(1000)

    class UnusedLLM:
        def chat(self, messages, tools=None):
            raise AssertionError("cancelled request was dispatched")

    with use_execution_control(ExecutionControl(time.monotonic() + 10, cancel)), budget_scope(budget):
        with pytest.raises(ExecutionCancelled):
            budgeted_chat(UnusedLLM(), [])
    assert budget.snapshot()["total_tokens"] == 0
    assert budget.snapshot()["pending_requests"] == 0
