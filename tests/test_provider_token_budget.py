"""Exercise provider request parameters and stream cleanup without a network."""

from __future__ import annotations

import asyncio
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from agent.llm import BailianLLM, DeepSeekLLM, LLMResponse, OpenAILLM, Usage
from agent.retry import RetryPolicy
from agent.token_budget import TokenBudget, budget_scope, budgeted_chat


def _provider(cls, create=None, configured=None):
    llm = cls.__new__(cls)
    llm._client = SimpleNamespace(
        api_key="offline-key", base_url="https://example.invalid/v1",
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
    )
    llm.model = "fixture-model"
    llm.temperature = 0
    llm.max_output_tokens = configured
    llm.retry_policy = RetryPolicy(max_attempts=1)
    return llm


def _response():
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="done", tool_calls=[], reasoning_content=None))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )


@pytest.mark.parametrize("cls", [OpenAILLM, DeepSeekLLM, BailianLLM])
def test_provider_sends_per_request_output_cap_and_restores_ordinary_call(cls):
    requests = []
    llm = _provider(cls, lambda **kw: (requests.append(kw), _response())[1])
    llm.chat_with_budget([], max_output_tokens=37)
    llm.chat([])
    assert requests[0]["max_tokens"] == 37
    assert "max_tokens" not in requests[1]
    assert llm.max_output_tokens is None


def test_request_cap_does_not_increase_configured_provider_maximum():
    requests = []
    llm = _provider(OpenAILLM, lambda **kw: (requests.append(kw), _response())[1], configured=100)
    llm.chat_with_budget([], max_output_tokens=250)
    llm.chat_with_budget([], max_output_tokens=25)
    llm.chat([])
    assert [r["max_tokens"] for r in requests] == [100, 25, 100]
    assert llm.max_output_tokens == 100


def test_adaptive_reservation_sends_reduced_cap_to_native_provider_request():
    requests = []
    llm = _provider(DeepSeekLLM, lambda **kw: (requests.append(kw), _response())[1], configured=1024)
    llm.estimate_input_tokens = lambda messages, tools=None: 757
    budget = TokenBudget(6000, initial_tokens=4443)
    with budget_scope(budget):
        budgeted_chat(llm, [])
    assert requests[0]["max_tokens"] == 800
    assert llm.max_output_tokens == 1024
    assert budget.total_tokens == 4458
    assert budget.snapshot()["reserved_tokens"] == 0


def test_budget_method_preserves_existing_chat_override_and_parallel_caps():
    barrier = threading.Barrier(2)
    requests = []

    class Wrapped(OpenAILLM):
        def chat(self, messages, tools=None):
            barrier.wait(timeout=2)
            return super().chat(messages, tools=tools)

    llm = _provider(Wrapped, lambda **kw: (requests.append(kw), _response())[1])
    with ThreadPoolExecutor(max_workers=2) as pool:
        calls = [pool.submit(llm.chat_with_budget, [], max_output_tokens=n) for n in (17, 29)]
        for call in calls:
            assert call.result(timeout=2).content == "done"
    assert sorted(r["max_tokens"] for r in requests) == [17, 29]
    assert llm.max_output_tokens is None


def _chunk(text=None, *, usage=None, choices=True, finish=None, calls=None):
    return SimpleNamespace(
        usage=usage,
        choices=[SimpleNamespace(delta=SimpleNamespace(content=text, tool_calls=calls), finish_reason=finish)] if choices else [],
    )


class _Stream:
    def __init__(self, chunks, failure=None):
        self.chunks = iter(chunks)
        self.failure = failure
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self.chunks)
        except StopIteration:
            if self.failure:
                raise self.failure
            raise StopAsyncIteration

    async def close(self):
        self.closed = True


class _AsyncClient:
    def __init__(self, stream, failure=None):
        self.stream = stream
        self.failure = failure
        self.closed = False
        self.requests = []
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **kwargs):
        self.requests.append(kwargs)
        if self.failure:
            raise self.failure
        return self.stream

    async def close(self):
        self.closed = True


def _install_async(monkeypatch, client):
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(AsyncOpenAI=lambda **kw: client))


@pytest.mark.parametrize("cls", [OpenAILLM, DeepSeekLLM, BailianLLM])
@pytest.mark.parametrize("usage_only", [False, True])
def test_stream_sends_cap_handles_both_final_usage_shapes_and_closes_client(monkeypatch, cls, usage_only):
    stream = _Stream([
        _chunk("hello", finish="stop" if usage_only else None),
        _chunk(usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20), choices=not usage_only, finish="stop"),
    ])
    client = _AsyncClient(stream)
    _install_async(monkeypatch, client)
    llm = _provider(cls)

    async def consume():
        return [event async for event in llm.astream_with_budget([], max_output_tokens=73)]

    events = asyncio.run(consume())
    assert events == [
        {"type": "text", "data": "hello"},
        {"type": "usage", "data": {"prompt_tokens": 100, "completion_tokens": 20, "estimated": False}},
        {"type": "finish", "data": {"reason": "stop"}},
    ]
    assert client.requests[0]["max_tokens"] == 73
    assert client.requests[0]["stream_options"] == {"include_usage": True}
    assert stream.closed and client.closed
    assert llm.max_output_tokens is None


@pytest.mark.parametrize("failure_point", ["create", "iterate", "close_early", "cancel"])
def test_stream_cleanup_covers_errors_early_close_and_cancellation(monkeypatch, failure_point):
    failure = RuntimeError("offline failure")
    stream = _Stream([_chunk("partial")], failure=failure if failure_point == "iterate" else None)
    client = _AsyncClient(stream, failure=failure if failure_point == "create" else None)
    _install_async(monkeypatch, client)
    llm = _provider(DeepSeekLLM)

    async def consume():
        generator = llm.astream_with_budget([], max_output_tokens=73)
        if failure_point == "close_early":
            assert (await anext(generator))["data"] == "partial"
            await generator.aclose()
        elif failure_point == "cancel":
            assert (await anext(generator))["data"] == "partial"
            with pytest.raises(asyncio.CancelledError):
                await generator.athrow(asyncio.CancelledError())
        else:
            with pytest.raises(RuntimeError, match="offline failure"):
                async for _ in generator:
                    pass
    asyncio.run(consume())
    assert client.closed
    assert stream.closed or failure_point == "create"


def test_stream_assembles_tool_arguments_before_emitting_and_preserves_bad_json(monkeypatch):
    def fragment(arguments, name=None, call_id=None):
        return SimpleNamespace(index=0, id=call_id, function=SimpleNamespace(name=name, arguments=arguments))

    stream = _Stream([
        _chunk(calls=[fragment('{"q":', "lookup", "call-1")]),
        _chunk(calls=[fragment('"word"')], finish="tool_calls"),
        _chunk(usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5), choices=False),
    ])
    client = _AsyncClient(stream)
    _install_async(monkeypatch, client)

    async def consume():
        return [event async for event in _provider(DeepSeekLLM).astream_with_budget([], max_output_tokens=73)]

    events = asyncio.run(consume())
    assert events[0] == {"type": "tool_call", "data": {"id": "call-1", "name": "lookup", "arguments": '{"q":"word"'}}
    assert events[1]["type"] == "usage"


def test_stream_cap_does_not_leak_into_calls_made_between_yielded_chunks(monkeypatch):
    stream = _Stream([_chunk("first"), _chunk("second")])
    client = _AsyncClient(stream)
    _install_async(monkeypatch, client)
    requests = []
    llm = _provider(OpenAILLM, lambda **kw: (requests.append(kw), _response())[1])

    async def consume():
        generator = llm.astream_with_budget([], max_output_tokens=73)
        assert (await anext(generator))["data"] == "first"
        llm.chat([])
        assert (await anext(generator))["data"] == "second"
        llm.chat_with_budget([], max_output_tokens=23)
        await generator.aclose()
        llm.chat([])

    asyncio.run(consume())
    assert "max_tokens" not in requests[0]
    assert requests[1]["max_tokens"] == 23
    assert "max_tokens" not in requests[2]
    assert client.requests[0]["max_tokens"] == 73


def test_inherited_stream_does_not_replace_a_custom_chat_backend_with_sdk_traffic(monkeypatch):
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(
        AsyncOpenAI=lambda **kwargs: pytest.fail("custom backend must be preserved")
    ))

    class CustomBackend(OpenAILLM):
        def chat(self, messages, tools=None):
            return LLMResponse(content="custom backend", usage=Usage(10, 5))

    async def consume():
        return [event async for event in _provider(CustomBackend).astream_with_budget([], max_output_tokens=73)]

    assert asyncio.run(consume()) == [
        {"type": "text", "data": "custom backend"},
        {"type": "usage", "data": {"prompt_tokens": 10, "completion_tokens": 5, "estimated": False}},
    ]


@pytest.mark.parametrize("limit", [0, -1, 1.5, True])
def test_invalid_request_output_cap_fails_before_sending(limit):
    llm = _provider(OpenAILLM, lambda **kwargs: pytest.fail("must not send"))
    with pytest.raises(ValueError):
        llm.chat_with_budget([], max_output_tokens=limit)
