"""A truncated model preamble must not become a successful final answer."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from agent import ReActAgent, ToolRegistry, tool
from agent.llm import DeepSeekLLM, OpenAILLM
from agent.trigger.events import RUN_COMPLETED
from app import server
from app.config import AgentConfig, ModelConfig, ModelsConfig

_BUILD_LLM = server._build_llm
from test_provider_token_budget import _AsyncClient, _Stream, _chunk, _install_async, _provider


PREAMBLE = "I'll dispatch both analyst Workers in parallel now."


def test_truncated_stream_preamble_is_not_a_successful_answer(monkeypatch):
    calls = []

    @tool
    def spawn_subagent(role: str, task: str) -> str:
        """Record a Worker dispatch without external effects."""
        calls.append((role, task))
        return "worker-id"

    fragment = SimpleNamespace(
        index=0, id="spawn-a",
        function=SimpleNamespace(name="spawn_subagent", arguments='{"role":"analyst","task":"'),
    )
    stream = _Stream([
        _chunk(PREAMBLE),
        _chunk(calls=[fragment]),
        _chunk(finish="length"),
        _chunk(usage=SimpleNamespace(prompt_tokens=100, completion_tokens=256), choices=False),
    ])
    client = _AsyncClient(stream)
    _install_async(monkeypatch, client)
    llm = _provider(DeepSeekLLM)
    agent = ReActAgent(llm=llm, tools=ToolRegistry([spawn_subagent]), max_tokens=10000)

    async def collect():
        return [event async for event in agent.aiter_run("Dispatch both analyst Workers")]

    events = asyncio.run(collect())
    result = next(event.data["result"] for event in events if event.kind == RUN_COMPLETED)
    assert not result.success
    assert result.stop_reason == "llm_output_truncated"
    assert result.tokens == 356
    assert calls == []
    assert stream.closed and client.closed


@pytest.mark.parametrize("provider", [OpenAILLM, DeepSeekLLM])
def test_truncated_sync_tool_call_is_not_executed(provider):
    calls = []

    @tool
    def write_record(value: str) -> str:
        """Record a local test side effect."""
        calls.append(value)
        return "written"

    response = SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="length", message=SimpleNamespace(
            content=PREAMBLE, reasoning_content=None,
            tool_calls=[SimpleNamespace(id="write", function=SimpleNamespace(
                name="write_record", arguments='{"value":"partial"}',
            ))],
        ))],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=256),
    )
    llm = _provider(provider, lambda **kwargs: response, configured=4096)
    agent = ReActAgent(llm=llm, tools=ToolRegistry([write_record]), max_tokens=10000)

    result = agent.run("Write one record")

    assert not result.success
    assert result.stop_reason == "llm_output_truncated"
    assert result.tokens == 356
    assert calls == []


@pytest.mark.parametrize("terminal,expected", [
    (None, "llm_incomplete_response"),
    ("content_filter", "llm_content_filtered"),
])
def test_abnormal_native_stream_never_reports_success(monkeypatch, terminal, expected):
    stream = _Stream([
        _chunk("Partial response", finish=terminal),
        _chunk(usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20), choices=False),
    ])
    _install_async(monkeypatch, _AsyncClient(stream))
    agent = ReActAgent(llm=_provider(OpenAILLM), tools=ToolRegistry([]), max_tokens=10000)

    async def collect():
        return [event async for event in agent.aiter_run("hello")]

    events = asyncio.run(collect())
    result = next(event.data["result"] for event in events if event.kind == RUN_COMPLETED)
    assert not result.success and result.stop_reason == expected
    assert result.tokens == 120


def test_stream_error_is_visible_and_does_not_emit_truncated_final_answer(monkeypatch):
    from agent import MockLLM
    stream = _Stream([
        _chunk(PREAMBLE, finish="length"),
        _chunk(usage=SimpleNamespace(prompt_tokens=100, completion_tokens=256), choices=False),
    ])
    _install_async(monkeypatch, _AsyncClient(stream))
    monkeypatch.setattr(server, "_build_llm", lambda: _provider(DeepSeekLLM))
    monkeypatch.setattr(server, "_build_fast_llm", MockLLM)
    monkeypatch.setattr(server, "CONFIG", AgentConfig())
    monkeypatch.setattr(server, "RAG_PIPELINE", None)

    async def collect():
        response = await server.stream("Dispatch two analyst Workers")
        return "".join([chunk async for chunk in response.body_iterator])

    rendered = asyncio.run(collect())
    assert "event: error" in rendered
    done = next(json.loads(line[6:]) for line in rendered.splitlines()
                if line.startswith("data: ") and '"subagents"' in line)
    assert done["success"] is False
    assert done["stop_reason"] == "llm_output_truncated"
    assert done["subagents"] == []
    assert "event: answer" not in rendered


def test_configured_output_budget_allows_two_real_worker_dispatches(monkeypatch):
    from agent import MockLLM
    requests = []
    clients = []

    def fragment(index, name, arguments):
        return SimpleNamespace(index=index, id=f"call-{len(requests)}-{index}",
                               function=SimpleNamespace(name=name, arguments=json.dumps(arguments)))

    class Client(_AsyncClient):
        async def create(self, **kwargs):
            requests.append(kwargs)
            assert kwargs["max_tokens"] == 4096
            messages = kwargs["messages"]
            spawned = [json.loads(m["content"])["task_id"] for m in messages
                       if m["role"] == "tool" and m.get("name") == "spawn_subagent"]
            waited = any(m["role"] == "tool" and m.get("name") == "wait_subagents" for m in messages)
            if not spawned:
                chunks = [_chunk(PREAMBLE), _chunk(calls=[
                    fragment(0, "spawn_subagent", {"role": "analyst", "task": "What is 2 + 2?"}),
                    fragment(1, "spawn_subagent", {"role": "analyst", "task": "What is 3 + 3?"}),
                ], finish="tool_calls")]
            elif not waited:
                assert len(set(spawned)) == 2
                chunks = [_chunk(calls=[fragment(0, "wait_subagents", {
                    "task_ids": spawned, "timeout_seconds": 5.0,
                })], finish="tool_calls")]
            else:
                chunks = [_chunk("Both analyst results have been collected.", finish="stop")]
            chunks.append(_chunk(usage=SimpleNamespace(prompt_tokens=100, completion_tokens=600), choices=False))
            self.stream = _Stream(chunks)
            return self.stream

    def client_factory(**kwargs):
        client = Client(None)
        clients.append(client)
        return client

    import sys
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(AsyncOpenAI=client_factory))
    monkeypatch.setattr(server, "DeepSeekLLM", lambda **kwargs: _provider(
        DeepSeekLLM, configured=kwargs["max_output_tokens"],
    ))
    monkeypatch.setattr(server, "_build_llm", _BUILD_LLM)
    monkeypatch.setattr(server, "_build_fast_llm", MockLLM)
    monkeypatch.setattr(server, "_build_worker_llm", MockLLM)
    monkeypatch.setattr(server, "CONFIG", AgentConfig(models=ModelsConfig(react=ModelConfig(provider="deepseek"))))
    monkeypatch.setattr(server, "RAG_PIPELINE", None)

    async def collect():
        response = await server.stream("Dispatch two analyst Workers and collect both results")
        return "".join([chunk async for chunk in response.body_iterator])

    rendered = asyncio.run(collect())
    done = next(json.loads(line[6:]) for line in rendered.splitlines()
                if line.startswith("data: ") and '"subagents"' in line)
    assert done["success"] is True
    assert len(done["subagents"]) == 2
    assert all(child["agent_name"] == "analyst" and child["success"] for child in done["subagents"])
    assert len(requests) == 3
    assert all(client.closed and client.stream.closed for client in clients)


@pytest.mark.parametrize("value", [0, -1, True, 1.5, None])
def test_invalid_configured_output_limit_is_rejected(value):
    with pytest.raises(ValueError, match="max_output_tokens"):
        ModelConfig(max_output_tokens=value)
