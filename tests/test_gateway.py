"""Tests for gateway admission control and its wiring into the server."""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from agent import (
    AgentGateway,
    MockLLM,
    QueueTimeout,
    RateLimitExceeded,
    ReActAgent,
    ToolRegistry,
)
from agent.trigger.gateway import RequestQueue
from agent import AdmissionTicket, QueueFull
from agent.metrics import METRICS
from agent.execution_control import ExecutionCancelled, ExecutionControl, use_execution_control


def test_pre_cancelled_admission_does_not_consume_rate_or_capacity():
    gateway = AgentGateway(rate_limit=1, max_concurrency=1)
    control = ExecutionControl(None, threading.Event())
    control.cancel_event.set()
    with use_execution_control(control), pytest.raises(ExecutionCancelled):
        with gateway.admit():
            raise AssertionError("A cancelled request was admitted.")
    assert gateway.rate_limiter.current_rate == 0
    assert gateway.concurrency_guard.available == 1
    assert gateway.queue.size == 0


def test_cancellation_removes_waiting_request_without_releasing_another_slot(monkeypatch):
    gateway = AgentGateway(max_concurrency=1, queue_timeout=30)
    control = ExecutionControl(None, threading.Event())
    queued = threading.Event()
    stopped = threading.Event()
    original = gateway.queue.enqueue

    def enqueue(trace_id):
        item = original(trace_id)
        queued.set()
        return item

    def wait_for_admission():
        with use_execution_control(control):
            try:
                with gateway.admit():
                    raise AssertionError("The disconnected request was admitted.")
            except ExecutionCancelled:
                stopped.set()

    with gateway.admit():
        monkeypatch.setattr(gateway.queue, "enqueue", enqueue)
        worker = threading.Thread(target=wait_for_admission)
        worker.start()
        try:
            assert queued.wait(2)
            control.cancel_event.set()
            assert stopped.wait(1)
            worker.join(timeout=1)
            assert not worker.is_alive()
            assert gateway.queue.size == 0
            assert gateway.concurrency_guard.available == 0
        finally:
            control.cancel_event.set()
            worker.join(timeout=2)
    assert gateway.concurrency_guard.available == 1


def test_cancellation_racing_with_acquisition_releases_the_acquired_slot(monkeypatch):
    gateway = AgentGateway(max_concurrency=1)
    control = ExecutionControl(None, threading.Event())
    original = gateway.concurrency_guard.acquire

    def acquire(*args, **kwargs):
        accepted = original(*args, **kwargs)
        if accepted:
            control.cancel_event.set()
        return accepted

    monkeypatch.setattr(gateway.concurrency_guard, "acquire", acquire)
    with use_execution_control(control), pytest.raises(ExecutionCancelled):
        with gateway.admit():
            raise AssertionError("Cancelled admission reached its body.")
    assert gateway.concurrency_guard.available == 1
    assert gateway.queue.size == 0


# -- RequestQueue bookkeeping ----------------------------------------------
def test_admitted_requests_are_removed_from_the_queue():
    """Regression guard: the first version enqueued every request and only
    ever removed one on the timeout path, so the list grew by one entry per
    request forever and `size` never went back to zero."""

    queue = RequestQueue()
    first = queue.enqueue("a")
    second = queue.enqueue("b")
    assert queue.size == 2

    queue.release(first)
    queue.release(second)
    assert queue.size == 0


def test_releasing_removes_that_request_and_not_merely_the_oldest():
    queue = RequestQueue()
    first = queue.enqueue("a")
    second = queue.enqueue("b")

    queue.release(second)
    assert queue.size == 1
    queue.release(first)
    assert queue.size == 0


def test_releasing_twice_is_harmless():
    queue = RequestQueue()
    req = queue.enqueue("a")
    queue.release(req)
    queue.release(req)
    assert queue.size == 0


# -- admit() ----------------------------------------------------------------
def test_admit_yields_a_trace_id_and_frees_the_slot_afterwards():
    gateway = AgentGateway(max_concurrency=1)

    with gateway.admit() as admission:
        assert admission.trace_id
        assert gateway.concurrency_guard.available == 0
        assert gateway.queue.size == 0

    assert gateway.concurrency_guard.available == 1


def test_admit_releases_its_slot_even_when_the_body_raises():
    gateway = AgentGateway(max_concurrency=1)

    with pytest.raises(RuntimeError):
        with gateway.admit():
            raise RuntimeError("boom")

    assert gateway.concurrency_guard.available == 1
    assert gateway.queue.size == 0


def test_the_rate_limit_rejects_with_a_retry_after_window():
    gateway = AgentGateway(rate_limit=1, rate_window_seconds=60.0)

    with gateway.admit():
        pass

    with pytest.raises(RateLimitExceeded) as excinfo:
        with gateway.admit():
            pass

    assert excinfo.value.retry_after == 60.0


def test_a_request_that_cannot_get_a_slot_in_time_is_rejected_and_not_leaked():
    gateway = AgentGateway(max_concurrency=1, queue_timeout=0.05)
    holding = threading.Event()
    release = threading.Event()

    def hold():
        with gateway.admit():
            holding.set()
            release.wait(timeout=5)

    worker = threading.Thread(target=hold)
    worker.start()
    assert holding.wait(timeout=5)

    try:
        with pytest.raises(QueueTimeout):
            with gateway.admit():
                pass
        assert gateway.queue.size == 0
    finally:
        release.set()
        worker.join(timeout=5)

    assert gateway.concurrency_guard.available == 1


def test_run_still_wraps_a_plain_agent_through_admit():
    gateway = AgentGateway()
    agent = ReActAgent(llm=MockLLM(), tools=ToolRegistry([]))

    free_before = gateway.concurrency_guard.available
    result = gateway.run(agent, "hello")

    assert result.trace_id
    assert result.answer
    assert gateway.concurrency_guard.available == free_before
    assert gateway.queue.size == 0


# -- server wiring ----------------------------------------------------------
def test_run_endpoint_returns_429_when_the_gateway_rate_limits(monkeypatch):
    """The gateway used to be entirely unreferenced by app/server.py -- this
    asserts a request actually passes through it."""

    from fastapi import HTTPException

    import app.server as server

    gateway = AgentGateway(rate_limit=1, rate_window_seconds=60.0)
    monkeypatch.setattr(server, "GATEWAY", gateway)
    monkeypatch.setattr(server, "_build_llm", lambda: MockLLM())

    first = asyncio.run(server.run(server.RunRequest(task="What is 2 plus 2?")))
    assert first.answer

    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(server.run(server.RunRequest(task="again")))

    assert excinfo.value.status_code == 429
    assert excinfo.value.headers["Retry-After"] == "60"


def test_health_reports_gateway_saturation(monkeypatch):
    import app.server as server

    monkeypatch.setattr(server, "GATEWAY", AgentGateway(max_concurrency=4))
    monkeypatch.setattr(server, "_build_llm", lambda: MockLLM())

    payload = asyncio.run(server.health())

    assert payload["gateway"]["free_slots"] == 4
    assert payload["gateway"]["queued"] == 0


def test_a_disabled_gateway_admits_everything(monkeypatch):
    import app.server as server

    monkeypatch.setattr(server, "GATEWAY", None)
    monkeypatch.setattr(server, "_build_llm", lambda: MockLLM())

    for _ in range(3):
        result = asyncio.run(server.run(server.RunRequest(task="What is 2 plus 2?")))
        assert result.answer

    assert "gateway" not in asyncio.run(server.health())


async def _wait_for_waiters(gateway, count):
    async def wait():
        while gateway.concurrency_guard.waiting != count:
            await asyncio.sleep(0)
    await asyncio.wait_for(wait(), 2)


def test_async_admission_returns_an_idempotent_ticket_and_records_success():
    gateway = AgentGateway(max_concurrency=1, trace_id_factory=lambda: "fixture")
    before = METRICS.sample("agent_gateway_admissions_total", outcome="admitted") or 0

    async def check():
        ticket = await gateway.admit_async()
        assert ticket.trace_id == "fixture"
        assert ticket.queued_ms >= 0
        assert gateway.concurrency_guard.available == 0
        assert gateway.queue.size == 0
        with ticket:
            assert not ticket.released
        ticket.release()
        assert ticket.released
        assert gateway.concurrency_guard.available == 1

    asyncio.run(check())
    assert METRICS.sample("agent_gateway_admissions_total", outcome="admitted") == before + 1


def test_ticket_release_is_thread_safe_and_does_not_suppress_exceptions():
    calls = []
    ticket = AdmissionTicket("fixture", 0, lambda: calls.append("released"))
    threads = [threading.Thread(target=ticket.release) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=2)
        assert not thread.is_alive()
    with pytest.raises(ValueError):
        with ticket:
            raise ValueError("fixture")
    assert calls == ["released"]


def test_async_release_wakes_the_first_waiter():
    gateway = AgentGateway(max_concurrency=1, queue_timeout=5)

    async def check():
        held = await gateway.admit_async()
        first = asyncio.create_task(gateway.admit_async("first"))
        await _wait_for_waiters(gateway, 1)
        second = asyncio.create_task(gateway.admit_async("second"))
        await _wait_for_waiters(gateway, 2)
        held.release()
        ticket = await asyncio.wait_for(first, 2)
        assert ticket.trace_id == "first"
        assert not second.done()
        ticket.release()
        (await asyncio.wait_for(second, 2)).release()
        assert gateway.concurrency_guard.available == 1
        assert gateway.queue.size == gateway.concurrency_guard.waiting == 0

    asyncio.run(check())


@pytest.mark.parametrize("cancel_control", [False, True])
def test_async_cancelled_waiter_does_not_release_the_occupied_slot(cancel_control):
    gateway = AgentGateway(max_concurrency=1)
    control = ExecutionControl(None, threading.Event())
    before = METRICS.sample("agent_gateway_admissions_total", outcome="cancelled") or 0

    async def check():
        with gateway.admit():
            with use_execution_control(control):
                task = asyncio.create_task(gateway.admit_async())
            await _wait_for_waiters(gateway, 1)
            if cancel_control:
                control.cancel_event.set()
            else:
                task.cancel()
            with pytest.raises(ExecutionCancelled if cancel_control else asyncio.CancelledError):
                await asyncio.wait_for(task, 2)
            assert gateway.queue.size == gateway.concurrency_guard.waiting == 0
            assert gateway.concurrency_guard.available == 0
        assert gateway.concurrency_guard.available == 1

    asyncio.run(check())
    assert METRICS.sample("agent_gateway_admissions_total", outcome="cancelled") == before + 1


def test_async_pre_cancelled_admission_consumes_nothing():
    gateway = AgentGateway(rate_limit=1, max_concurrency=1)
    control = ExecutionControl(None, threading.Event())
    control.cancel_event.set()
    with use_execution_control(control), pytest.raises(ExecutionCancelled):
        asyncio.run(gateway.admit_async())
    assert gateway.rate_limiter.current_rate == 0
    assert gateway.concurrency_guard.available == 1
    assert gateway.queue.size == 0


def test_async_cancellation_after_acquire_releases_the_slot(monkeypatch):
    gateway = AgentGateway(max_concurrency=1)
    control = ExecutionControl(None, threading.Event())
    original = gateway.concurrency_guard.acquire

    def acquire(*args, **kwargs):
        accepted = original(*args, **kwargs)
        if accepted:
            control.cancel_event.set()
        return accepted

    monkeypatch.setattr(gateway.concurrency_guard, "acquire", acquire)
    with use_execution_control(control), pytest.raises(ExecutionCancelled):
        asyncio.run(gateway.admit_async())
    assert gateway.concurrency_guard.available == 1
    assert gateway.queue.size == 0


@pytest.mark.parametrize("asynchronous", [False, True])
def test_queue_full_preserves_waiter_and_consumes_rate_token(asynchronous):
    gateway = AgentGateway(max_concurrency=1, max_queue=1)
    queued = gateway.queue.enqueue("held")
    before = METRICS.sample("agent_gateway_admissions_total", outcome="queue_full") or 0
    with pytest.raises(QueueFull):
        if asynchronous:
            asyncio.run(gateway.admit_async())
        else:
            with gateway.admit():
                pass
    assert gateway.queue.size == 1
    assert gateway.rate_limiter.current_rate == 1
    assert gateway.concurrency_guard.available == 1
    gateway.queue.release(queued)
    assert METRICS.sample("agent_gateway_admissions_total", outcome="queue_full") == before + 1


def test_async_overdue_waiter_cannot_take_a_freshly_released_slot():
    gateway = AgentGateway(max_concurrency=1, queue_timeout=0.02)
    before = METRICS.sample("agent_gateway_admissions_total", outcome="timeout") or 0

    async def check():
        held = await gateway.admit_async()
        task = asyncio.create_task(gateway.admit_async())
        await _wait_for_waiters(gateway, 1)
        # Delay the loop deliberately so release and timeout are ready together.
        time.sleep(0.04)
        held.release()
        with pytest.raises(QueueTimeout):
            await task
        assert gateway.queue.size == gateway.concurrency_guard.waiting == 0
        assert gateway.concurrency_guard.available == 1

    asyncio.run(check())
    assert METRICS.sample("agent_gateway_admissions_total", outcome="timeout") == before + 1


def test_async_waiter_retries_when_sync_admission_takes_its_wake_hint():
    gateway = AgentGateway(max_concurrency=1, queue_timeout=5)

    async def check():
        held = await gateway.admit_async()
        task = asyncio.create_task(gateway.admit_async())
        await _wait_for_waiters(gateway, 1)
        held.release()
        with gateway.admit():
            await _wait_for_waiters(gateway, 1)
            assert not task.done()
            assert gateway.concurrency_guard.available == 0
        (await asyncio.wait_for(task, 2)).release()
        assert gateway.concurrency_guard.available == 1
        assert gateway.queue.size == 0

    asyncio.run(check())


def test_async_rate_limit_records_rejection():
    gateway = AgentGateway(rate_limit=1, rate_window_seconds=60)
    before = METRICS.sample("agent_gateway_admissions_total", outcome="rate_limited") or 0

    async def check():
        (await gateway.admit_async()).release()
        with pytest.raises(RateLimitExceeded):
            await gateway.admit_async()

    asyncio.run(check())
    assert METRICS.sample("agent_gateway_admissions_total", outcome="rate_limited") == before + 1


@pytest.mark.parametrize("size", [0, -1, True, 1.5])
def test_request_queue_rejects_invalid_capacity(size):
    with pytest.raises(ValueError, match="max_size"):
        RequestQueue(max_size=size)


def test_async_ticket_construction_failure_cannot_leak_an_acquired_slot(monkeypatch):
    from agent.trigger import gateway as gateway_module

    gateway = AgentGateway(max_concurrency=1)

    def fail(*args, **kwargs):
        raise RuntimeError("fixture ticket failure")

    monkeypatch.setattr(gateway_module, "AdmissionTicket", fail)
    with pytest.raises(RuntimeError, match="fixture ticket failure"):
        asyncio.run(gateway.admit_async())
    assert gateway.concurrency_guard.available == 1
    assert gateway.queue.size == 0


@pytest.mark.parametrize("asynchronous", [False, True])
def test_metric_failure_cannot_change_admission_or_slot_cleanup(monkeypatch, asynchronous):
    gateway = AgentGateway(max_concurrency=1)

    def fail(*args, **kwargs):
        raise ValueError("fixture metric failure")

    monkeypatch.setattr(METRICS, "histogram", fail)
    if asynchronous:
        asyncio.run(gateway.admit_async()).release()
    else:
        with gateway.admit():
            assert gateway.concurrency_guard.available == 0
    assert gateway.concurrency_guard.available == 1
    assert gateway.queue.size == 0


def test_release_skips_a_waiter_whose_event_loop_closed():
    from agent.trigger.gateway import ConcurrencyGuard

    guard = ConcurrencyGuard(1)
    closed_loop = asyncio.new_event_loop()
    closed_loop.close()

    async def check():
        assert guard.acquire()
        live_event = asyncio.Event()
        with guard._lock:
            guard._waiters.append((closed_loop, asyncio.Event()))
            guard._waiters.append((asyncio.get_running_loop(), live_event))
        await asyncio.to_thread(guard.release)
        await asyncio.wait_for(live_event.wait(), 2)
        assert guard.available == 1
        assert guard.waiting == 0

    asyncio.run(check())


def test_rate_limiter_samples_time_under_lock_and_prunes_deque(monkeypatch):
    from collections import deque
    from agent.trigger.gateway import RateLimiter
    limiter = RateLimiter(max_requests=2, window_seconds=10)
    clock = [100.0]

    def now():
        assert limiter._lock.locked()
        return clock[0]

    monkeypatch.setattr(time, "monotonic", now)
    assert limiter.acquire()
    assert limiter.acquire()
    assert not limiter.acquire()
    assert isinstance(limiter._hits, deque)
    clock[0] = 110
    assert limiter.acquire()
    assert list(limiter._hits) == [110]


def test_per_user_concurrency_counts_queued_runs_and_does_not_block_other_users():
    from agent import UserLimitExceeded
    gateway = AgentGateway(max_concurrency=1, per_user_max_inflight=1)
    before = METRICS.sample("agent_gateway_admissions_total", outcome="user_concurrency") or 0

    async def run():
        held = await gateway.admit_async(subject="first")
        with pytest.raises(UserLimitExceeded) as admitted_rejection:
            await gateway.admit_async(subject="first")
        assert admitted_rejection.value.reason == "concurrency"
        queued = asyncio.create_task(gateway.admit_async(subject="second"))
        await _wait_for_waiters(gateway, 1)
        with pytest.raises(UserLimitExceeded) as caught:
            await gateway.admit_async(subject="second")
        assert caught.value.reason == "concurrency"
        assert caught.value.retry_after == 1
        assert gateway.snapshot_users()["inflight"] == 2
        held.release()
        ticket = await asyncio.wait_for(queued, 2)
        assert gateway.snapshot_users()["inflight"] == 1
        ticket.release()
        ticket.release()
        assert gateway.snapshot_users()["inflight"] == 0
        assert gateway.concurrency_guard.available == 1

    asyncio.run(run())
    assert METRICS.sample("agent_gateway_admissions_total", outcome="user_concurrency") == before + 2


def test_per_user_rate_window_rejection_keeps_other_accounts_independent(monkeypatch):
    from agent import UserLimitExceeded
    clock = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    gateway = AgentGateway(per_user_rate_limit=1, per_user_rate_window_seconds=10)
    before = METRICS.sample("agent_gateway_admissions_total", outcome="user_rate_limited") or 0
    with gateway.admit(subject="first"):
        pass
    clock[0] += 3
    with pytest.raises(UserLimitExceeded) as caught:
        with gateway.admit(subject="first"):
            pass
    assert caught.value.reason == "rate"
    assert caught.value.retry_after == 7
    with gateway.admit(subject="second"):
        pass
    clock[0] += 7
    with gateway.admit(subject="first"):
        pass
    assert gateway.snapshot_users()["inflight"] == 0
    assert METRICS.sample("agent_gateway_admissions_total", outcome="user_rate_limited") == before + 1


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("failure", ["rate", "full", "timeout", "construct", "cancel_after_acquire"])
def test_user_lease_is_released_on_every_admission_failure(monkeypatch, asynchronous, failure):
    from agent.trigger import gateway as module
    gateway = AgentGateway(max_concurrency=1, max_queue=1, queue_timeout=0.01,
                           per_user_max_inflight=1, per_user_rate_limit=10)
    control = ExecutionControl(None, threading.Event())
    queued = None
    occupied = False
    expected = RuntimeError
    if failure == "rate":
        monkeypatch.setattr(gateway.rate_limiter, "acquire", lambda: False)
        expected = RateLimitExceeded
    elif failure == "full":
        queued = gateway.queue.enqueue("other")
        expected = QueueFull
    elif failure == "timeout":
        occupied = gateway.concurrency_guard.acquire()
        expected = QueueTimeout
    elif failure == "construct":
        def fail(*args, **kwargs):
            raise RuntimeError("construction failed")
        monkeypatch.setattr(module, "AdmissionTicket" if asynchronous else "Admission", fail)
    else:
        original = gateway.concurrency_guard.acquire

        def acquire(*args, **kwargs):
            accepted = original(*args, **kwargs)
            if accepted:
                control.cancel_event.set()
            return accepted

        monkeypatch.setattr(gateway.concurrency_guard, "acquire", acquire)
        expected = ExecutionCancelled
    try:
        with use_execution_control(control), pytest.raises(expected):
            if asynchronous:
                asyncio.run(gateway.admit_async(subject="account"))
            else:
                with gateway.admit(subject="account"):
                    pytest.fail("admission should fail")
        assert gateway.snapshot_users()["inflight"] == 0
        assert "account" not in gateway._user_inflight
        assert len(gateway._user_hits["account"]) == 1
        assert gateway.concurrency_guard.available == (0 if occupied else 1)
        assert gateway.queue.size == (1 if queued else 0)
    finally:
        if occupied:
            gateway.concurrency_guard.release()
        if queued:
            gateway.queue.release(queued)


@pytest.mark.parametrize("cancel_control", [False, True])
def test_queued_user_lease_releases_on_task_or_control_cancellation(cancel_control):
    gateway = AgentGateway(max_concurrency=1, per_user_max_inflight=1)
    control = ExecutionControl(None, threading.Event())

    async def run():
        held = await gateway.admit_async(subject="holder")
        with use_execution_control(control):
            waiting = asyncio.create_task(gateway.admit_async(subject="waiter"))
        try:
            await _wait_for_waiters(gateway, 1)
            assert gateway.snapshot_users()["inflight"] == 2
            if cancel_control:
                control.cancel_event.set()
            else:
                waiting.cancel()
            with pytest.raises(ExecutionCancelled if cancel_control else asyncio.CancelledError):
                await asyncio.wait_for(waiting, 2)
            assert gateway.snapshot_users()["inflight"] == 1
            assert "waiter" not in gateway._user_inflight
            assert gateway.queue.size == 0
        finally:
            held.release()
        assert gateway.snapshot_users()["inflight"] == 0

    asyncio.run(run())


@pytest.mark.parametrize("asynchronous", [False, True])
def test_precancelled_subject_consumes_no_user_or_global_allowance(asynchronous):
    gateway = AgentGateway(per_user_max_inflight=1, per_user_rate_limit=1)
    control = ExecutionControl(None, threading.Event())
    control.cancel_event.set()
    with use_execution_control(control), pytest.raises(ExecutionCancelled):
        if asynchronous:
            asyncio.run(gateway.admit_async(subject="account"))
        else:
            with gateway.admit(subject="account"):
                pass
    assert gateway.snapshot_users() == {"tracked": 0, "inflight": 0}
    assert gateway.rate_limiter.current_rate == 0


def test_sync_user_lease_releases_when_body_raises_and_none_skips_tracking(monkeypatch):
    gateway = AgentGateway(per_user_max_inflight=1)
    with pytest.raises(RuntimeError):
        with gateway.admit(subject="account"):
            assert gateway.snapshot_users()["inflight"] == 1
            raise RuntimeError("body failed")
    assert gateway.snapshot_users()["inflight"] == 0

    def fail(subject):
        pytest.fail("subject=None must not enter user admission")

    monkeypatch.setattr(gateway, "_take_user_lease", fail)
    with gateway.admit():
        pass
    asyncio.run(gateway.admit_async()).release()


def test_saturated_user_table_fails_open_without_evicting_live_or_recent_accounts(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    gateway = AgentGateway(per_user_max_inflight=1, per_user_rate_limit=1,
                           per_user_rate_window_seconds=10, max_tracked_users=1)
    before = METRICS.sample("agent_gateway_user_table_saturated_total") or 0
    with gateway.admit(subject="first"):
        clock[0] += 11
        with gateway.admit(subject="untracked"):
            assert gateway.snapshot_users() == {"tracked": 1, "inflight": 1}
            assert "first" in gateway._user_hits
    with gateway.admit(subject="second"):
        assert "first" not in gateway._user_hits
        assert gateway.snapshot_users() == {"tracked": 1, "inflight": 1}
    with gateway.admit(subject="third"):
        assert "second" in gateway._user_hits
        assert gateway.snapshot_users() == {"tracked": 1, "inflight": 0}
    assert METRICS.sample("agent_gateway_user_table_saturated_total") == before + 2


def test_disabled_user_rate_limit_does_not_accumulate_unbounded_history():
    gateway = AgentGateway(rate_limit=1000, per_user_max_inflight=1)
    for _ in range(200):
        with gateway.admit(subject="account"):
            pass
    assert list(gateway._user_hits["account"]) == []
    assert gateway.snapshot_users()["inflight"] == 0


def test_sync_queued_user_lease_releases_on_control_cancellation(monkeypatch):
    gateway = AgentGateway(max_concurrency=1, per_user_max_inflight=1)
    control = ExecutionControl(None, threading.Event())
    enqueued = threading.Event()
    errors = []
    original = gateway.queue.enqueue

    def enqueue(trace_id):
        item = original(trace_id)
        enqueued.set()
        return item

    def wait():
        with use_execution_control(control):
            try:
                with gateway.admit(subject="waiter"):
                    errors.append("admitted")
            except ExecutionCancelled:
                errors.append("cancelled")

    with gateway.admit(subject="holder"):
        monkeypatch.setattr(gateway.queue, "enqueue", enqueue)
        thread = threading.Thread(target=wait)
        thread.start()
        try:
            assert enqueued.wait(2)
            control.cancel_event.set()
            thread.join(timeout=2)
            assert not thread.is_alive()
            assert errors == ["cancelled"]
            assert gateway.snapshot_users()["inflight"] == 1
            assert gateway.concurrency_guard.available == 0
            assert gateway.queue.size == 0
        finally:
            control.cancel_event.set()
            thread.join(timeout=2)
    assert gateway.snapshot_users()["inflight"] == 0
