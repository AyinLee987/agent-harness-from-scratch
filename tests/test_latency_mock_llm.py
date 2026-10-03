"""Measure simulated waits without depending on a provider or long test delays."""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

from agent import LatencyMockLLM, MockLLM
from agent import llm as llm_module
from agent.execution_control import ExecutionCancelled, ExecutionControl, use_execution_control
from agent.trigger.react_loop import _streams
from app import server


@pytest.mark.parametrize("kwargs", [
    {"min_ms": -1}, {"min_ms": 10, "max_ms": 9}, {"token_delay_ms": -1},
    {"min_ms": True}, {"max_ms": 0.5},
])
def test_invalid_latency_settings_fail_at_construction(kwargs):
    with pytest.raises(ValueError):
        LatencyMockLLM(**kwargs)


def test_seeded_waits_stay_in_bounds_and_preserve_mock_answers(monkeypatch):
    waits = []
    monkeypatch.setattr(llm_module.time, "sleep", waits.append)
    messages = [{"role": "user", "content": "hello"}]
    first = LatencyMockLLM(min_ms=2, max_ms=8, seed=17)
    second = LatencyMockLLM(min_ms=2, max_ms=8, seed=17)
    for model in (first, second):
        for _ in range(10):
            assert model.chat(messages) == MockLLM().chat(messages)
    assert waits[:10] == waits[10:]
    assert all(0.002 <= wait <= 0.008 for wait in waits)
    assert len(set(waits)) > 1


def test_chat_cancellation_interrupts_latency_wait():
    cancelled = threading.Event()
    entered = threading.Event()
    control = ExecutionControl(None, cancelled)
    errors = []

    def call():
        with use_execution_control(control):
            entered.set()
            try:
                LatencyMockLLM(min_ms=10000, max_ms=10000).chat([])
            except ExecutionCancelled as exc:
                errors.append(exc)

    thread = threading.Thread(target=call)
    thread.start()
    try:
        assert entered.wait(1)
        cancelled.set()
        thread.join(timeout=2)
        assert not thread.is_alive()
        assert len(errors) == 1
    finally:
        cancelled.set()
        thread.join(timeout=2)


@pytest.mark.parametrize("use_budget", [False, True])
def test_native_stream_delivers_pieces_usage_and_finish_with_async_waits(use_budget):
    model = LatencyMockLLM(min_ms=5, max_ms=5, token_delay_ms=1, seed=1)
    assert _streams(model)
    assert model.model == "mock-latency"
    messages = [{"role": "user", "content": "hello"}]

    async def check():
        started = time.perf_counter()
        stream = model.astream_with_budget(messages, max_output_tokens=100) if use_budget else model.astream(messages)
        advancing = asyncio.create_task(anext(stream))
        await asyncio.sleep(0)
        assert not advancing.done()
        first = await advancing
        assert time.perf_counter() - started >= 0.004
        return [first] + [event async for event in stream]

    events = asyncio.run(check())
    assert all(event["type"] == "text" for event in events[:-2])
    assert all(1 <= len(event["data"]) <= 4 for event in events[:-2])
    assert "".join(event["data"] for event in events[:-2]) == MockLLM().chat(messages).content
    assert events[-2]["type"] == "usage"
    assert events[-2]["data"]["prompt_tokens"] > 0
    assert events[-1] == {"type": "finish", "data": {"reason": "stop"}}


def test_native_stream_preserves_tool_calls_and_cancels_during_first_wait():
    tools = [{"type": "function", "function": {"name": "calculator"}}]
    messages = [{"role": "user", "content": "calculate 2 + 2"}]

    async def check():
        model = LatencyMockLLM(min_ms=0, max_ms=0)
        events = [event async for event in model.astream(messages, tools)]
        assert [event["type"] for event in events] == ["tool_call", "usage", "finish"]
        assert events[0]["data"]["arguments"] == {"expression": "2 + 2"}
        assert events[-1]["data"]["reason"] == "tool_calls"
        stream = LatencyMockLLM(min_ms=10000, max_ms=10000).astream_with_budget([], max_output_tokens=100)
        task = asyncio.create_task(anext(stream))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await stream.aclose()

    asyncio.run(check())


def test_provider_configuration_uses_latency_environment_only_when_selected(monkeypatch):
    for name, value in (("MIN_MS", "3"), ("MAX_MS", "7"), ("TOKEN_DELAY_MS", "0"), ("SEED", "12")):
        monkeypatch.setenv("MOCK_LLM_" + name, value)
    model = server._llm_for(SimpleNamespace(provider="mock_latency"))
    assert isinstance(model, LatencyMockLLM)
    assert (model.min_ms, model.max_ms, model.token_delay_ms) == (3, 7, 0)
    assert model._latency() == LatencyMockLLM(min_ms=3, max_ms=7, seed=12)._latency()
    monkeypatch.setenv("MOCK_LLM_MIN_MS", "invalid")
    assert type(server._llm_for(SimpleNamespace(provider="mock"))) is MockLLM
    with pytest.raises(ValueError):
        server._llm_for(SimpleNamespace(provider="mock_latency"))
