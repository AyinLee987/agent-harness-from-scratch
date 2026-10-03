"""Provider capacity must be owned and settled atomically across callers."""

from __future__ import annotations

import asyncio
import json
import threading

import pytest

from agent.execution_control import ExecutionCancelled, ExecutionControl, use_execution_control
from agent.metrics import MetricsRegistry
from agent.provider_gate import (
    BreakerState, PermitOutcome, ProviderGate, ProviderLimits,
    ProviderThrottled, ProviderUnavailable, rough_tokens,
)


class _Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def _gate(**limits):
    clock = _Clock()
    registry = MetricsRegistry()
    return ProviderGate("react", ProviderLimits(**limits), clock=clock, registry=registry), clock, registry


@pytest.mark.parametrize("field,value", [
    ("rpm", 0), ("tpm", -1), ("max_inflight", 1.5), ("rpm", True),
    ("breaker_failures", -1), ("default_output_tokens", 0),
    ("max_wait_seconds", float("inf")), ("breaker_open_seconds", float("nan")),
    ("max_retry_after_seconds", 0),
])
def test_limits_reject_invalid_fields(field, value):
    with pytest.raises(ValueError, match=field):
        ProviderLimits(**{field: value})


def test_rough_tokens_includes_tools_and_output():
    messages, tools = [{"role": "user", "content": "你好"}], [{"name": "search"}]
    assert rough_tokens(messages, tools, 10) == (
        len(json.dumps(messages, ensure_ascii=False)) // 3
        + len(json.dumps(tools, ensure_ascii=False)) // 3 + 10
    )
    assert rough_tokens([]) == 1


def test_full_inflight_slot_never_debits_available_buckets():
    gate, clock, _ = _gate(rpm=10, tpm=100, max_inflight=1, max_wait_seconds=0.01)
    permit = gate.acquire(20)
    before = gate.snapshot()
    with pytest.raises(ProviderThrottled, match="inflight"):
        gate.acquire(30)
    assert gate.snapshot() == before
    permit.complete(PermitOutcome.CANCELLED)
    assert gate.snapshot()["requests_available"] == 9
    assert gate.snapshot()["tokens_available"] == 100
    assert gate.snapshot()["inflight"] == 0


@pytest.mark.parametrize("usage,expected", [(10, 90), (150, -50), (None, 60)])
def test_dispatched_usage_refunds_or_keeps_debt_and_unknown_estimate(usage, expected):
    gate, _, _ = _gate(tpm=100)
    permit = gate.acquire(40)
    permit.mark_dispatched()
    permit.complete(PermitOutcome.SUCCESS, usage_tokens=usage)
    permit.complete(PermitOutcome.SUCCESS, usage_tokens=0)
    assert gate.snapshot()["tokens_available"] == expected
    assert gate.snapshot()["inflight"] == 0


def test_oversized_estimate_requires_full_bucket_and_creates_debt():
    gate, clock, _ = _gate(tpm=100, max_wait_seconds=0.01)
    permit = gate.acquire(120)
    permit.mark_dispatched()
    permit.complete(PermitOutcome.SUCCESS)
    assert gate.snapshot()["tokens_available"] == -20
    clock.advance(60)
    with pytest.raises(ProviderThrottled) as caught:
        gate.acquire(120)
    assert caught.value.reason == "tpm"
    clock.advance(12)
    gate.acquire(120).complete(PermitOutcome.CANCELLED)
    assert gate.snapshot()["tokens_available"] == 100


def test_passed_deadline_rejects_even_with_free_capacity():
    gate, clock, _ = _gate(rpm=1, tpm=100)
    before = gate.snapshot()
    with pytest.raises(ProviderThrottled) as caught:
        gate.acquire(10, deadline=clock())
    assert caught.value.dispatched is False
    assert gate.snapshot() == before


def test_breaker_counts_only_provider_failures_and_reopens_after_window():
    gate, clock, registry = _gate()
    for outcome in (PermitOutcome.THROTTLED, PermitOutcome.REJECTED, PermitOutcome.CANCELLED):
        permit = gate.acquire(1)
        permit.mark_dispatched()
        permit.complete(outcome)
    assert gate.failures == 0
    for _ in range(5):
        permit = gate.acquire(1)
        permit.mark_dispatched()
        permit.complete(PermitOutcome.PROVIDER_FAILURE)
    with pytest.raises(ProviderUnavailable) as caught:
        gate.acquire(1)
    assert caught.value.dispatched is False
    assert gate.snapshot()["inflight"] == 0
    assert registry.sample("agent_provider_breaker_transitions_total", tier="react", to="open") == 1
    clock.advance(30)
    gate.acquire(1).complete(PermitOutcome.CANCELLED)
    assert gate.state is BreakerState.CLOSED
    assert gate.failures == 0
    assert registry.sample("agent_provider_breaker_transitions_total", tier="react", to="closed") == 1


def test_late_failure_does_not_extend_open_window_and_success_resets_failures():
    gate, clock, _ = _gate(breaker_failures=1)
    first, late = gate.acquire(1), gate.acquire(1)
    first.mark_dispatched()
    late.mark_dispatched()
    first.complete(PermitOutcome.PROVIDER_FAILURE)
    opened_until = gate.opened_until
    clock.advance(2)
    late.complete(PermitOutcome.PROVIDER_FAILURE)
    assert gate.opened_until == opened_until
    clock.advance(30)
    permit = gate.acquire(1)
    permit.mark_dispatched()
    permit.complete(PermitOutcome.SUCCESS)
    assert gate.failures == 0


def test_disabled_breaker_never_counts_failures():
    gate, _, _ = _gate(breaker_failures=0)
    for _ in range(6):
        permit = gate.acquire(1)
        permit.mark_dispatched()
        permit.complete(PermitOutcome.PROVIDER_FAILURE)
    assert gate.failures == 0
    assert gate.state is BreakerState.CLOSED


def test_cooldown_clamps_and_never_shortens():
    gate, clock, _ = _gate(max_retry_after_seconds=10, max_wait_seconds=0.01)
    gate.note_retry_after(100)
    for value in (1, -1, 0, float("nan"), float("inf")):
        gate.note_retry_after(value)
    with pytest.raises(ProviderThrottled) as caught:
        gate.acquire(1)
    assert caught.value.reason == "cooldown"
    assert caught.value.retry_after == 10
    clock.advance(10)
    gate.acquire(1).complete(PermitOutcome.CANCELLED)


def test_sync_cancellation_while_waiting_debits_nothing(monkeypatch):
    gate, _, _ = _gate(rpm=10, tpm=100, max_inflight=1)
    held = gate.acquire(1)
    before = gate.snapshot()
    control = ExecutionControl(None, threading.Event())

    def cancel(self, seconds):
        self.cancel_event.set()
        self.check()

    monkeypatch.setattr(ExecutionControl, "wait", cancel)
    with use_execution_control(control), pytest.raises(ExecutionCancelled):
        gate.acquire(10)
    assert gate.snapshot() == before
    held.complete(PermitOutcome.CANCELLED)


def test_async_cancellation_while_waiting_debits_nothing():
    async def run():
        gate, _, _ = _gate(rpm=10, tpm=100, max_inflight=1)
        held = gate.acquire(1)
        before = gate.snapshot()
        task = asyncio.create_task(gate.acquire_async(10))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert gate.snapshot() == before
        held.complete(PermitOutcome.CANCELLED)
    asyncio.run(run())


@pytest.mark.parametrize("open_breaker", [False, True])
def test_waiter_rechecks_new_cooldown_or_breaker(monkeypatch, open_breaker):
    gate, clock, _ = _gate(max_inflight=1, max_wait_seconds=1, breaker_failures=1)
    held = gate.acquire(1)
    held.mark_dispatched()

    def change(seconds):
        clock.advance(seconds)
        held.complete(PermitOutcome.PROVIDER_FAILURE if open_breaker else PermitOutcome.SUCCESS)
        if not open_breaker:
            gate.note_retry_after(10)

    monkeypatch.setattr("agent.provider_gate.time.sleep", change)
    with pytest.raises(ProviderUnavailable if open_breaker else ProviderThrottled):
        gate.acquire(1)
    assert gate.snapshot()["inflight"] == 0


def test_metrics_failures_do_not_change_admission_or_settlement():
    class BrokenRegistry:
        def __getattr__(self, name):
            raise RuntimeError("metrics unavailable")
    gate = ProviderGate("react", ProviderLimits(breaker_failures=1), registry=BrokenRegistry())
    permit = gate.acquire(1)
    permit.mark_dispatched()
    permit.complete(PermitOutcome.PROVIDER_FAILURE)
    assert gate.snapshot()["inflight"] == 0
    assert gate.state is BreakerState.OPEN


@pytest.mark.parametrize("provider_name", ["OpenAILLM", "DeepSeekLLM", "BailianLLM"])
def test_provider_chat_uses_effective_cap_and_settles_usage(provider_name):
    from agent import llm as llm_module
    from test_provider_token_budget import _provider, _response
    gate, _, _ = _gate(tpm=10000)
    estimates = []
    acquire = gate.acquire

    def record(estimate, **kwargs):
        estimates.append(estimate)
        return acquire(estimate, **kwargs)

    gate.acquire = record
    requests = []
    model = _provider(getattr(llm_module, provider_name), lambda **kw: requests.append(kw) or _response())
    model._gate = gate
    assert model.chat_with_budget([], max_output_tokens=17).content == "done"
    assert requests[0]["max_tokens"] == 17
    assert estimates == [rough_tokens([], None, 17)]
    assert gate.snapshot()["tokens_available"] == 9985
    assert gate.snapshot()["inflight"] == 0


@pytest.mark.parametrize("provider_name", ["OpenAILLM", "DeepSeekLLM", "BailianLLM"])
@pytest.mark.parametrize("ending", ["success", "429", "503", "400", "unknown", "cancel", "close"])
def test_gated_sdk_stream_settles_usage_and_preserves_exception_contract(monkeypatch, provider_name, ending):
    from types import SimpleNamespace
    from agent import llm as llm_module
    from agent.retry import TransientLLMError
    from test_provider_token_budget import _AsyncClient, _Stream, _chunk, _install_async, _provider

    class StatusError(Exception):
        def __init__(self, status):
            self.status_code = status
            self.response = SimpleNamespace(headers={"retry-after": "2"})

    failure = StatusError(int(ending)) if ending.isdigit() else RuntimeError("fixture") if ending == "unknown" else None
    stream = _Stream([
        _chunk(usage=SimpleNamespace(prompt_tokens=8, completion_tokens=2), choices=False),
        _chunk("answer", finish="stop"),
    ], failure=failure)
    client = _AsyncClient(stream)
    _install_async(monkeypatch, client)
    gate, _, _ = _gate(tpm=10000)
    model = _provider(getattr(llm_module, provider_name))
    model._gate = gate
    outcomes = []
    original = gate._on_outcome

    def record(outcome):
        outcomes.append(outcome)
        return original(outcome)

    gate._on_outcome = record

    async def run():
        generator = model.astream([])
        assert (await anext(generator))["type"] == "usage"
        if ending == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await generator.athrow(asyncio.CancelledError())
        elif ending == "close":
            await generator.aclose()
        elif failure is not None:
            expected = TransientLLMError if ending in ("429", "503") else type(failure)
            with pytest.raises(expected) as caught:
                _ = [event async for event in generator]
            if ending in ("429", "503"):
                assert caught.value.dispatched is True
                assert caught.value.__cause__ is failure
            else:
                assert caught.value is failure
        else:
            events = [event async for event in generator]
            assert events[-1]["type"] == "finish"

    asyncio.run(run())
    assert client.closed and stream.closed
    assert gate.snapshot()["tokens_available"] == 9990
    assert gate.snapshot()["inflight"] == 0
    assert gate.failures == int(ending == "503")
    assert outcomes == [{
        "success": PermitOutcome.SUCCESS, "429": PermitOutcome.THROTTLED,
        "503": PermitOutcome.PROVIDER_FAILURE, "400": PermitOutcome.REJECTED,
    }.get(ending, PermitOutcome.CANCELLED)]
    assert gate.snapshot()["cooldown_remaining"] == (2 if ending in ("429", "503") else 0)


def test_gated_sdk_stream_rejection_never_creates_provider_request(monkeypatch):
    from agent.llm import OpenAILLM
    from test_provider_token_budget import _AsyncClient, _Stream, _install_async, _provider
    client = _AsyncClient(_Stream([]))
    _install_async(monkeypatch, client)
    gate, _, _ = _gate(max_wait_seconds=0.01)
    gate.note_retry_after(10)
    model = _provider(OpenAILLM)
    model._gate = gate

    async def run():
        with pytest.raises(ProviderThrottled) as caught:
            _ = [event async for event in model.astream([])]
        assert caught.value.dispatched is False

    asyncio.run(run())
    assert client.requests == []
    assert client.closed
    assert gate.snapshot()["inflight"] == 0


def test_custom_chat_stream_fallback_takes_only_one_permit():
    from agent.llm import OpenAILLM
    from test_provider_token_budget import _provider, _response

    class CustomChat(OpenAILLM):
        def chat(self, messages, tools=None):
            return super().chat(messages, tools=tools)

    model = _provider(CustomChat, lambda **kwargs: _response())
    gate, _, _ = _gate(rpm=1, max_inflight=1)
    model._gate = gate

    async def run():
        return [event async for event in model.astream([])]

    assert asyncio.run(run())[0]["data"] == "done"
    assert gate.snapshot()["requests_available"] == 0
    assert gate.snapshot()["inflight"] == 0


def test_concurrent_completion_releases_exactly_one_slot_and_one_refund():
    from concurrent.futures import ThreadPoolExecutor
    gate, _, _ = _gate(rpm=10, tpm=100)
    permit = gate.acquire(30)
    permit.mark_dispatched()
    with ThreadPoolExecutor(max_workers=4) as pool:
        completions = [pool.submit(permit.complete, PermitOutcome.SUCCESS, usage_tokens=10)
                       for _ in range(8)]
        for completion in completions:
            completion.result(timeout=2)
    assert gate.snapshot()["tokens_available"] == 90
    assert gate.snapshot()["requests_available"] == 9
    assert gate.snapshot()["inflight"] == 0


def test_success_breaks_the_consecutive_provider_failure_streak():
    gate, _, _ = _gate(breaker_failures=2)
    for outcome in (PermitOutcome.PROVIDER_FAILURE, PermitOutcome.SUCCESS, PermitOutcome.PROVIDER_FAILURE):
        permit = gate.acquire(1)
        permit.mark_dispatched()
        permit.complete(outcome)
    assert gate.state is BreakerState.CLOSED
    assert gate.failures == 1


def test_request_bucket_refills_one_minute_capacity_without_rolling_window(monkeypatch):
    gate, clock, _ = _gate(rpm=60, breaker_failures=0)
    for _ in range(60):
        permit = gate.acquire(1)
        permit.mark_dispatched()
        permit.complete(PermitOutcome.SUCCESS)
    assert gate.snapshot()["requests_available"] == 0
    waits = []

    def wait(seconds):
        waits.append(seconds)
        clock.advance(seconds)

    monkeypatch.setattr("agent.provider_gate.time.sleep", wait)
    permit = gate.acquire(1)
    assert sum(waits) == 1
    assert gate.snapshot()["requests_available"] == 0
    permit.complete(PermitOutcome.CANCELLED)


def test_embedding_does_not_take_a_provider_chat_permit():
    from types import SimpleNamespace
    from agent.llm import OpenAILLM
    from test_provider_token_budget import _provider
    model = _provider(OpenAILLM)
    gate, _, _ = _gate(max_wait_seconds=0.01)
    gate.note_retry_after(10)
    model._gate = gate
    model.embed_model = "fixture-embedding"
    model._client.embeddings = SimpleNamespace(create=lambda **kwargs: SimpleNamespace(
        data=[SimpleNamespace(embedding=[0.1, 0.2])],
    ))
    assert model.embed("hello") == [0.1, 0.2]
    assert gate.snapshot()["inflight"] == 0
