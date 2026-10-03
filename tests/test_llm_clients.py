"""Keep SDK ownership and telemetry independent of requests and cancellation."""

from __future__ import annotations

import asyncio
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from agent import llm as llm_module
from agent import retry
from agent.execution_control import DeadlineExceeded
from agent.llm import BailianLLM, DeepSeekLLM, OpenAILLM
from agent.llm_clients import LLMClientPool, get_default_client_pool, set_default_client_pool
from agent.metrics import METRICS
from agent.retry import PermanentLLMError, RetryPolicy, call_with_retry
from test_provider_token_budget import _AsyncClient, _Stream, _chunk, _provider, _response


OPTIONS = dict(api_key="offline", base_url=None, timeout=10, max_retries=0)


class _Client:
    def __init__(self, **kwargs):
        self.options = kwargs
        self.api_key = kwargs["api_key"]
        self.base_url = kwargs.get("base_url") or "https://example.invalid/v1"
        self.closed = 0
        self.on_main_thread = threading.current_thread() is threading.main_thread()

    def close(self):
        self.closed += 1


class _AsyncSDK(_Client):
    async def close(self):
        super().close()


@pytest.fixture
def sdk(monkeypatch):
    module = SimpleNamespace(OpenAI=_Client, AsyncOpenAI=_AsyncSDK)
    monkeypatch.setitem(sys.modules, "openai", module)
    previous = get_default_client_pool()
    set_default_client_pool(None)
    yield module
    set_default_client_pool(previous)


def test_sync_keys_concurrent_misses_and_closed_pool(sdk):
    loop = asyncio.new_event_loop()
    pool = LLMClientPool(loop)
    try:
        with ThreadPoolExecutor(4) as executor:
            clients = list(executor.map(lambda _: pool.sync_client(**OPTIONS), range(12)))
        assert all(client is clients[0] for client in clients)
        assert pool.sync_client(**dict(OPTIONS, base_url="", timeout=10.0)) is clients[0]
        others = [pool.sync_client(**dict(OPTIONS, **change)) for change in (
            {"api_key": "other"}, {"base_url": "https://other.invalid"},
            {"timeout": 20}, {"max_retries": 1},
        )]
        assert len({id(client) for client in [clients[0]] + others}) == 5
        pool.close()
        pool.close()
        assert all(client.closed == 1 for client in [clients[0]] + others)
        assert pool.sync_client(**OPTIONS) is None
    finally:
        pool.close()
        loop.close()


def test_async_keys_foreign_loop_and_deferred_sync_close(sdk):
    async def check():
        pool = LLMClientPool(asyncio.get_running_loop())
        sync = pool.sync_client(**OPTIONS)
        clients = await asyncio.gather(*(pool.async_client(**OPTIONS) for _ in range(12)))
        assert all(client is clients[0] for client in clients)
        assert not clients[0].on_main_thread
        other = await pool.async_client(**dict(OPTIONS, timeout=20))
        assert other is not clients[0]
        assert await asyncio.to_thread(lambda: asyncio.run(pool.async_client(**OPTIONS))) is None
        await pool.aclose(close_sync=False)
        assert clients[0].closed == other.closed == 1
        assert sync.closed == 0
        assert await pool.async_client(**OPTIONS) is None
        await pool.aclose()
        await pool.aclose()
        assert sync.closed == 1 and clients[0].closed == 1

    asyncio.run(check())


@pytest.mark.parametrize("close_during_build", [False, True])
def test_cancelled_constructor_is_cached_and_closed_even_during_shutdown(sdk, close_during_build):
    entered, allowed = threading.Event(), threading.Event()
    built = []

    class Slow(_AsyncSDK):
        def __init__(self, **kwargs):
            entered.set()
            assert allowed.wait(3)
            super().__init__(**kwargs)
            built.append(self)

    sdk.AsyncOpenAI = Slow

    async def check():
        pool = LLMClientPool(asyncio.get_running_loop())
        task = asyncio.create_task(pool.async_client(**OPTIONS))
        closing = None
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            if close_during_build:
                closing = asyncio.create_task(pool.aclose())
                await asyncio.sleep(0)
                assert not closing.done()
        finally:
            allowed.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        if closing is None:
            assert await pool.async_client(**OPTIONS) is built[0]
            await pool.aclose()
        else:
            await closing
        assert len(built) == 1 and built[0].closed == 1

    asyncio.run(check())


def test_one_client_close_failure_does_not_skip_others(sdk):
    class Failing(_AsyncSDK):
        async def close(self):
            await super().close()
            if self.api_key == "offline":
                raise OSError("fixture close")

    sdk.AsyncOpenAI = Failing

    async def check():
        pool = LLMClientPool(asyncio.get_running_loop())
        first = await pool.async_client(**OPTIONS)
        second = await pool.async_client(**dict(OPTIONS, api_key="second"))
        sync = pool.sync_client(**OPTIONS)
        await pool.aclose()
        assert first.closed == second.closed == sync.closed == 1

    asyncio.run(check())


@pytest.mark.parametrize("cls", [OpenAILLM, DeepSeekLLM, BailianLLM])
def test_providers_delegate_ownership_to_default_pool_and_fall_back_after_close(sdk, monkeypatch, cls):
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline")
    monkeypatch.setenv("BAILIAN_API_KEY", "offline")
    loop = asyncio.new_event_loop()
    pool = LLMClientPool(loop)
    set_default_client_pool(pool)
    try:
        first, second = cls(), cls()
        assert first._client is second._client
        first.close()
        assert second._client.closed == 0
        pool.close()
        assert second._client.closed == 1
        late = cls()
        assert late._client is not first._client
        late.close()
        assert late._client.closed == 1
    finally:
        pool.close()
        loop.close()


def _sample(name, **labels):
    return METRICS.sample(name, **labels) or 0


@pytest.mark.parametrize("closed", [False, True])
def test_stream_on_foreign_or_closed_pool_falls_back_to_owned_client(sdk, closed):
    owner = asyncio.new_event_loop()
    pool = LLMClientPool(owner)
    stream = _Stream([_chunk("answer", finish="stop")])
    client = _AsyncClient(stream)
    sdk.AsyncOpenAI = lambda **kwargs: client
    llm = _provider(OpenAILLM)
    llm._client_pool, llm._client_pooled = pool, True
    if closed:
        pool.close()

    async def consume():
        events = [event async for event in llm.astream([])]
        assert events[-1]["data"]["reason"] == "stop"

    try:
        if closed:
            owner.run_until_complete(consume())
        else:
            asyncio.run(consume())
        assert stream.closed and client.closed
        assert not pool._async
    finally:
        owner.run_until_complete(pool.aclose())
        owner.close()


@pytest.mark.parametrize("ending,outcome", [("finish", "ok"), ("error", "error"), ("cancel", "cancelled")])
def test_pooled_stream_closes_stream_only_and_records_final_usage(sdk, ending, outcome):
    stream = _Stream([
        _chunk("hello"),
        _chunk(usage=SimpleNamespace(prompt_tokens=8, completion_tokens=1), choices=False),
        _chunk(usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2), finish="stop"),
    ], failure=RuntimeError("fixture") if ending == "error" else None)
    client = _AsyncClient(stream)
    sdk.AsyncOpenAI = lambda **kwargs: client
    counts = {kind: _sample("agent_llm_tokens_total", kind=kind) for kind in ("prompt", "completion")}
    first = _sample("agent_llm_stream_first_token_seconds")
    duration = _sample("agent_llm_stream_seconds", outcome=outcome)

    async def check():
        pool = LLMClientPool(asyncio.get_running_loop())
        llm = _provider(OpenAILLM)
        llm._client_pool, llm._client_pooled = pool, True
        generator = llm.astream([])
        if ending == "cancel":
            assert (await anext(generator))["type"] == "text"
            await generator.aclose()
        elif ending == "error":
            with pytest.raises(RuntimeError, match="fixture"):
                _ = [event async for event in generator]
        else:
            events = [event async for event in generator]
            assert events[-1] == {"type": "finish", "data": {"reason": "stop"}}
        assert stream.closed and not client.closed
        await pool.aclose()
        assert client.closed

    asyncio.run(check())
    assert _sample("agent_llm_stream_first_token_seconds") == first + 1
    assert _sample("agent_llm_stream_seconds", outcome=outcome) == duration + 1
    for kind, amount in (("prompt", 10), ("completion", 2)):
        assert _sample("agent_llm_tokens_total", kind=kind) == counts[kind] + (0 if ending == "cancel" else amount)


@pytest.mark.parametrize("cls", [OpenAILLM, DeepSeekLLM, BailianLLM])
def test_chat_tokens_and_retry_attempt_outcomes_are_recorded(cls):
    prompt = _sample("agent_llm_tokens_total", kind="prompt")
    completion = _sample("agent_llm_tokens_total", kind="completion")
    count = _sample("agent_llm_attempts_total", operation="chat", outcome="ok")
    assert _provider(cls, lambda **kwargs: _response()).chat([]).content == "done"
    assert _sample("agent_llm_tokens_total", kind="prompt") == prompt + 10
    assert _sample("agent_llm_tokens_total", kind="completion") == completion + 5
    assert _sample("agent_llm_attempts_total", operation="chat", outcome="ok") == count + 1


def test_retry_metrics_preserve_failures_and_only_count_dispatched_attempts():
    class Unavailable(Exception):
        status_code = 503

    outcomes = ("retryable_error", "permanent_error", "deadline")
    before = {outcome: _sample("agent_llm_attempts_total", operation="fixture", outcome=outcome) for outcome in outcomes}
    sequence = iter([Unavailable(), ValueError("rejected")])

    def fail(timeout):
        raise next(sequence)

    with pytest.raises(PermanentLLMError):
        call_with_retry(fail, policy=RetryPolicy(max_attempts=2, initial_backoff=0), operation="fixture")

    def deadline(timeout):
        raise DeadlineExceeded("fixture")

    with pytest.raises(DeadlineExceeded):
        call_with_retry(deadline, policy=RetryPolicy(), operation="fixture")
    for outcome in outcomes:
        assert _sample("agent_llm_attempts_total", operation="fixture", outcome=outcome) == before[outcome] + 1


def test_metric_failures_do_not_change_provider_or_retry_results(monkeypatch):
    class Broken:
        def counter(self, *args, **kwargs):
            raise RuntimeError("fixture metric")

        histogram = counter

    monkeypatch.setattr(retry, "METRICS", Broken())
    monkeypatch.setattr(llm_module, "METRICS", Broken())
    assert _provider(OpenAILLM, lambda **kwargs: _response()).chat([]).content == "done"
