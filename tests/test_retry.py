"""Tests for the provider-call deadline and retry policy."""

from __future__ import annotations

import os
import random
import subprocess
import sys

import pytest

from agent.retry import (
    PermanentLLMError,
    RetryPolicy,
    TransientLLMError,
    call_with_retry,
    client_kwargs,
    is_retryable,
    status_of,
)


class _StatusError(Exception):
    """A provider error carrying an HTTP status, the way openai's do."""

    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        super().__init__(f"HTTP {status_code}")


class _ResponseStatusError(Exception):
    """Same, but with the status nested on a ``response`` attribute."""

    class _Response:
        def __init__(self, status_code: int) -> None:
            self.status_code = status_code

    def __init__(self, status_code: int) -> None:
        self.response = self._Response(status_code)
        super().__init__(f"HTTP {status_code}")


class APITimeoutError(Exception):
    """Name-matched retryable error with no status at all."""


NO_JITTER = RetryPolicy(jitter=0.0, initial_backoff=0.0, max_attempts=3)


def _recorder():
    waits: list[float] = []
    return waits, waits.append


# -- classification ---------------------------------------------------------
def test_status_is_read_from_either_place_providers_put_it():
    assert status_of(_StatusError(429)) == 429
    assert status_of(_ResponseStatusError(503)) == 503
    assert status_of(APITimeoutError()) is None


def test_overload_and_transport_failures_are_retryable():
    for status in (408, 429, 500, 502, 503, 504):
        assert is_retryable(_StatusError(status)), status
    assert is_retryable(APITimeoutError())


def test_request_rejections_are_not_retryable():
    for status in (400, 401, 403, 404, 422):
        assert not is_retryable(_StatusError(status)), status


def test_unknown_exceptions_fail_closed_rather_than_hammering_the_provider():
    assert not is_retryable(ValueError("something else entirely"))


# -- call_with_retry --------------------------------------------------------
def test_a_successful_call_is_not_retried():
    calls = []

    def fn(timeout):
        calls.append(1)
        return "ok"

    assert call_with_retry(fn, policy=NO_JITTER, operation="chat", sleep=lambda _: None) == "ok"
    assert len(calls) == 1


def test_a_retryable_failure_is_retried_until_it_succeeds():
    attempts = []

    def fn(timeout):
        attempts.append(1)
        if len(attempts) < 3:
            raise _StatusError(503)
        return "ok"

    result = call_with_retry(fn, policy=NO_JITTER, operation="chat", sleep=lambda _: None)
    assert result == "ok"
    assert len(attempts) == 3


def test_exhausting_the_attempt_budget_raises_transient_with_the_cause_attached():
    attempts = []

    def fn(timeout):
        attempts.append(1)
        raise _StatusError(429)

    with pytest.raises(TransientLLMError) as excinfo:
        call_with_retry(fn, policy=NO_JITTER, operation="chat", sleep=lambda _: None)

    assert len(attempts) == NO_JITTER.max_attempts
    assert isinstance(excinfo.value.__cause__, _StatusError)


def test_a_rejected_request_is_never_retried():
    """Regression guard for the multiplicative-retry trap: a 400 (the shape
    BUGS.md #1 produced) must cost exactly one HTTP request, not three."""

    attempts = []

    def fn(timeout):
        attempts.append(1)
        raise _StatusError(400)

    with pytest.raises(PermanentLLMError):
        call_with_retry(fn, policy=NO_JITTER, operation="chat", sleep=lambda _: None)

    assert len(attempts) == 1


def test_backoff_grows_exponentially_and_is_capped():
    policy = RetryPolicy(
        jitter=0.0, initial_backoff=1.0, backoff_multiplier=2.0, max_backoff=4.0
    )
    assert policy.backoff_for(1) == 0.0
    assert policy.backoff_for(2) == 1.0
    assert policy.backoff_for(3) == 2.0
    assert policy.backoff_for(4) == 4.0
    assert policy.backoff_for(5) == 4.0  # capped


def test_jitter_stays_within_its_declared_fraction():
    policy = RetryPolicy(jitter=0.25, initial_backoff=4.0, backoff_multiplier=1.0)
    rng = random.Random(0)
    for _ in range(50):
        wait = policy.backoff_for(2, rng=rng)
        assert 3.0 <= wait <= 5.0


def test_waits_are_actually_slept_between_attempts():
    waits, record = _recorder()
    policy = RetryPolicy(jitter=0.0, initial_backoff=1.0, max_attempts=3)

    def fn(timeout):
        raise _StatusError(500)

    with pytest.raises(TransientLLMError):
        call_with_retry(fn, policy=policy, operation="chat", sleep=record)

    assert waits == [1.0, 2.0]


def test_the_total_deadline_stops_retrying_even_with_attempts_left():
    """A policy whose backoff alone would blow the deadline must give up at
    that point rather than sleeping past it."""

    policy = RetryPolicy(
        jitter=0.0,
        initial_backoff=100.0,
        max_backoff=100.0,
        max_attempts=5,
        total_deadline_seconds=10.0,
    )
    attempts = []

    def fn(timeout):
        attempts.append(1)
        raise _StatusError(503)

    with pytest.raises(TransientLLMError, match="total deadline"):
        call_with_retry(fn, policy=policy, operation="chat", sleep=lambda _: None)

    assert len(attempts) == 1


def test_invalid_policies_are_rejected_at_construction():
    with pytest.raises(ValueError):
        RetryPolicy(timeout_seconds=0)
    with pytest.raises(ValueError):
        RetryPolicy(max_attempts=0)
    with pytest.raises(ValueError):
        RetryPolicy(jitter=1.5)


# -- SDK wiring -------------------------------------------------------------
def test_client_kwargs_disables_the_sdks_own_retries():
    """Leaving the SDK's default of 2 in place would multiply against
    max_attempts (3 x 3 = 9 real requests for one logical call) and hide
    those attempts from this module's logging and total deadline."""

    kwargs = client_kwargs(RetryPolicy(timeout_seconds=42.0))
    assert kwargs == {"timeout": 42.0, "max_retries": 0}


# -- the demo's offline guarantee ------------------------------------------
def test_the_resilience_demo_never_reaches_the_network():
    """``examples/resilience_demo.py`` claims no request leaves the process,
    and constructs a real ``OpenAILLM`` to exercise its actual ``chat()``
    body rather than a copy of it. That combination is only safe while the
    client swap holds, so the claim is guarded here rather than trusted:
    the demo is run in a subprocess with ``connect``/``getaddrinfo``
    blocked, and must still complete.

    Run in a subprocess (matching ``test_mcp.py``'s optional-dependency
    check) because sealing the socket module is not something to do to the
    pytest process itself.
    """

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script = """
import sys
# Load the networking stack *first* -- ssl.SSLSocket subclasses
# socket.socket, so sealing it before import breaks the import itself.
import openai, ssl, socket
class Blocked(RuntimeError): pass
def boom(*a, **k):
    raise Blocked("the offline demo tried to reach the network")
socket.socket.connect = boom
socket.socket.connect_ex = boom
socket.create_connection = boom
socket.getaddrinfo = boom

import contextlib, importlib.util, io
spec = importlib.util.spec_from_file_location(
    "demo", "examples/resilience_demo.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
buffer = io.StringIO()
with contextlib.redirect_stdout(buffer):
    module.main()
assert "no circuit breaker exists" in buffer.getvalue()
print("OFFLINE_OK")
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=project_root,
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "OFFLINE_OK" in completed.stdout


class _HeaderError(_StatusError):
    def __init__(self, headers, status=429):
        from types import SimpleNamespace
        super().__init__(status)
        self.response = SimpleNamespace(headers=headers)


@pytest.mark.parametrize("headers,expected", [
    ({"Retry-After": "2.5"}, 2.5),
    ({"retry-after-ms": "250", "retry-after": "3"}, 0.25),
    ({"retry-after-ms": "bad", "retry-after": "3"}, 3),
    ({"retry-after-ms": "-1", "retry-after": "3"}, 3),
    ({"retry-after": "Thu, 01 Jan 1970 00:00:10 GMT"}, 5),
    ({"retry-after": "Thu, 01 Jan 1970 00:00:01 GMT"}, 0),
    ({"retry-after": "garbage"}, None), ({"retry-after": "-1"}, None),
    ({"retry-after": "inf"}, None), ({"retry-after": "nan"}, None),
    ({"retry-after-ms": "nan"}, None), ({}, None),
])
def test_retry_after_headers_are_validated_and_dates_use_injected_time(headers, expected):
    from agent.retry import retry_after_of
    assert retry_after_of(_HeaderError(headers), now=lambda: 5) == expected


def test_retry_wait_never_shortens_provider_header(monkeypatch):
    import agent.retry as retry
    clock, waits, attempts = [0.0], [], []
    monkeypatch.setattr(retry.time, "monotonic", lambda: clock[0])

    def sleep(seconds):
        waits.append(seconds)
        clock[0] += seconds

    def request(timeout):
        attempts.append(timeout)
        if len(attempts) == 1:
            raise _HeaderError({"retry-after": "3"})
        return "ok"

    assert call_with_retry(request, policy=NO_JITTER, operation="chat", sleep=sleep) == "ok"
    assert waits == [3.0]
    assert len(attempts) == 2


@pytest.mark.parametrize("header,deadline", [(61, 180), (5, 2)])
def test_retry_after_beyond_cap_or_budget_stops_without_sleeping(header, deadline):
    calls, waits = [], []

    def request(timeout):
        calls.append(timeout)
        raise _HeaderError({"retry-after": str(header)})

    with pytest.raises(TransientLLMError) as caught:
        call_with_retry(request, operation="chat", sleep=waits.append,
                        policy=RetryPolicy(total_deadline_seconds=deadline, jitter=0))
    assert len(calls) == 1
    assert waits == []
    assert caught.value.dispatched is True


@pytest.mark.parametrize("earlier_dispatch", [False, True])
def test_gate_rejection_reports_whether_an_earlier_attempt_dispatched(earlier_dispatch):
    from agent.provider_gate import ProviderGate, ProviderLimits, ProviderUnavailable, PermitOutcome
    from agent.metrics import MetricsRegistry
    gate = ProviderGate("react", ProviderLimits(breaker_failures=1), registry=MetricsRegistry())
    calls = []
    if not earlier_dispatch:
        permit = gate.acquire(1)
        permit.mark_dispatched()
        permit.complete(PermitOutcome.PROVIDER_FAILURE)

    def request(timeout):
        calls.append(timeout)
        raise _StatusError(503)

    with pytest.raises(ProviderUnavailable) as caught:
        call_with_retry(request, policy=NO_JITTER, operation="chat", gate=gate)
    assert caught.value.dispatched is earlier_dispatch
    assert len(calls) == int(earlier_dispatch)
    assert gate.snapshot()["inflight"] == 0


@pytest.mark.parametrize("worker_deadline", [False, True])
def test_attempt_timeout_is_recomputed_after_provider_admission(monkeypatch, worker_deadline):
    import threading
    from agent.execution_control import ExecutionControl, use_execution_control
    from agent.metrics import MetricsRegistry
    from agent.provider_gate import ProviderGate, ProviderLimits
    import agent.retry as retry
    clock, attempts, deadlines = [0.0], [], []
    monkeypatch.setattr(retry.time, "monotonic", lambda: clock[0])

    class WaitingGate(ProviderGate):
        def acquire(self, estimate, *, deadline=None):
            deadlines.append(deadline)
            clock[0] += 7
            return super().acquire(estimate, deadline=deadline)

    gate = WaitingGate("react", ProviderLimits(), clock=lambda: clock[0], registry=MetricsRegistry())
    control = ExecutionControl(10, threading.Event()) if worker_deadline else None
    policy = RetryPolicy(timeout_seconds=60, total_deadline_seconds=100 if worker_deadline else 10)
    with use_execution_control(control):
        assert call_with_retry(lambda timeout: attempts.append(timeout) or "ok",
                               policy=policy, operation="chat", gate=gate) == "ok"
    assert attempts == [3]
    assert deadlines == [10]
    assert gate.snapshot()["inflight"] == 0


def test_expired_budget_after_acquire_refunds_undispatched_permit(monkeypatch):
    from agent.metrics import MetricsRegistry
    from agent.provider_gate import ProviderGate, ProviderLimits
    import agent.retry as retry
    clock = [0.0]
    monkeypatch.setattr(retry.time, "monotonic", lambda: clock[0])

    class SlowReturnGate(ProviderGate):
        def acquire(self, estimate, *, deadline=None):
            permit = super().acquire(estimate, deadline=deadline)
            clock[0] = 10
            return permit

    gate = SlowReturnGate("react", ProviderLimits(tpm=100), clock=lambda: clock[0], registry=MetricsRegistry())
    with pytest.raises(TransientLLMError, match="total deadline") as caught:
        call_with_retry(lambda timeout: pytest.fail("dispatched after deadline"), operation="chat",
                        policy=RetryPolicy(total_deadline_seconds=10), gate=gate, estimated_tokens=20)
    assert caught.value.dispatched is False
    assert gate.snapshot()["tokens_available"] == 100
    assert gate.snapshot()["inflight"] == 0


def test_provider_retry_after_delays_other_callers_of_the_gate():
    from agent.metrics import MetricsRegistry
    from agent.provider_gate import ProviderGate, ProviderLimits, ProviderThrottled
    gate = ProviderGate("react", ProviderLimits(max_wait_seconds=0.01), registry=MetricsRegistry())

    def request(timeout):
        raise _HeaderError({"retry-after": "5"})

    with pytest.raises(TransientLLMError):
        call_with_retry(request, policy=RetryPolicy(max_attempts=1), operation="chat", gate=gate)
    with pytest.raises(ProviderThrottled) as caught:
        gate.acquire(1)
    assert caught.value.reason == "cooldown"
    assert caught.value.retry_after > 4


def test_cancelled_attempt_settles_known_usage_without_breaker_failure():
    from agent.execution_control import ExecutionCancelled
    from agent.llm import Usage
    from agent.metrics import MetricsRegistry
    from agent.provider_gate import ProviderGate, ProviderLimits
    gate = ProviderGate("react", ProviderLimits(tpm=100), clock=lambda: 0, registry=MetricsRegistry())

    def request(timeout):
        exc = ExecutionCancelled("cancelled")
        exc.usage = Usage(3, 2)
        raise exc

    with pytest.raises(ExecutionCancelled):
        call_with_retry(request, policy=NO_JITTER, operation="chat", gate=gate, estimated_tokens=20)
    assert gate.snapshot()["tokens_available"] == 95
    assert gate.snapshot()["inflight"] == 0
    assert gate.failures == 0


def test_gate_retry_after_cap_stops_retry_but_publishes_capped_cooldown():
    from agent.metrics import MetricsRegistry
    from agent.provider_gate import ProviderGate, ProviderLimits
    gate = ProviderGate("react", ProviderLimits(max_retry_after_seconds=1),
                        clock=lambda: 100, registry=MetricsRegistry())
    waits = []

    def request(timeout):
        raise _HeaderError({"retry-after": "2"})

    with pytest.raises(TransientLLMError, match="wait cap") as caught:
        call_with_retry(request, policy=NO_JITTER, operation="chat", gate=gate, sleep=waits.append)
    assert caught.value.dispatched is True
    assert waits == []
    assert gate.snapshot()["cooldown_remaining"] == 1
    assert gate.snapshot()["inflight"] == 0
    assert gate.failures == 0


def test_retry_after_supports_header_objects_with_only_get():
    from types import SimpleNamespace
    from agent.retry import retry_after_of

    class Headers:
        def get(self, name):
            return "500" if name == "retry-after-ms" else None

    exc = _StatusError(429)
    exc.response = SimpleNamespace(headers=Headers())
    assert retry_after_of(exc) == 0.5
