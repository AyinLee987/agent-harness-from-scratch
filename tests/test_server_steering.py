"""Exercise real route concurrency while the shared loop owns in-flight work."""

from __future__ import annotations

import asyncio
import copy
import json
import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from agent import InMemoryCheckpointStore, InMemorySessionStore, LLMResponse, MockLLM, ToolCall, ToolRegistry, Usage, tool
from agent.async_utils import run_in_thread
from agent.auth import current_user
from agent.jobs.models import SuspendRun
from agent.state.checkpoints import RunCheckpoint
from agent.state.steering import InMemorySteeringStore
from agent.trigger.router import Route, RunPlan
from agent.trigger.events import RunEvent, THINK_COMPLETED, TOOL_COMPLETED, TOOL_STARTED
from app import server
from app.config import AgentConfig


class _RecordingStore(InMemorySteeringStore):
    request_run_id = None

    def register(self, request_run_id, user_id=None):
        super().register(request_run_id, user_id)
        self.request_run_id = request_run_id


class _BlockedAnswer(MockLLM):
    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.messages = []

    def chat(self, messages, tools=None):
        self.messages.append(copy.deepcopy(messages))
        if len(self.messages) == 1:
            self.entered.set()
            assert self.release.wait(5), "Test must release the pending model response."
            return LLMResponse(content="Old draft", usage=Usage(3, 4))
        users = [item["content"] for item in messages if item["role"] == "user"]
        return LLMResponse(content="Revised: " + " | ".join(users), usage=Usage(3, 4))

    async def astream(self, messages, tools=None):
        response = await run_in_thread(self.chat, messages, tools)
        yield {"type": "text", "data": response.content}
        yield {"type": "usage", "data": {"prompt_tokens": 3, "completion_tokens": 4}}


@pytest.fixture
def steering_server(monkeypatch):
    config = AgentConfig()
    monkeypatch.setattr(server, "CONFIG", replace(
        config, leader=replace(config.leader, max_steps=4),
        router=replace(config.router, act_on_direct=True, direct_max_steps=1),
    ))
    monkeypatch.setattr(server, "STEERING_STORE", _RecordingStore())
    monkeypatch.setattr(server, "CHECKPOINT_STORE", InMemoryCheckpointStore())
    monkeypatch.setattr(server, "SESSION_STORE", InMemorySessionStore())
    monkeypatch.setattr(server, "REGISTRY", ToolRegistry([]))
    for name in ("GATEWAY", "RAG_PIPELINE", "MEMORY_MANAGER", "JOB_RUNNER", "SKILL_REPOSITORY", "SANDBOX_MANAGER"):
        monkeypatch.setattr(server, name, None)
    model = _BlockedAnswer()
    monkeypatch.setattr(server, "_build_llm", lambda: model)
    monkeypatch.setattr(server, "_build_fast_llm", MockLLM)
    monkeypatch.setattr(server, "_build_worker_llm", MockLLM)
    token = current_user.set(None)
    try:
        yield model
    finally:
        model.release.set()
        current_user.reset(token)


def _event(frame):
    name, data = frame.strip().split("\n", 1)
    return name.removeprefix("event: "), json.loads(data.removeprefix("data: "))


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("direct", [False, True])
def test_supplement_during_generation_reaches_next_model_once(steering_server, monkeypatch, streaming, direct):
    model = steering_server
    routed = []

    def plan(task):
        routed.append(task)
        return RunPlan(Route.DIRECT if direct else Route.REACT, task, task, False)

    monkeypatch.setattr(server, "_plan_run", plan)

    async def scenario():
        events = []
        if streaming:
            response = await server.stream("Original requirement")
            name, data = _event(await response.body_iterator.__anext__())
            assert name == "request_started"
            assert routed == []
            request_run_id = data["request_run_id"]

            async def consume():
                async for frame in response.body_iterator:
                    events.append(_event(frame))
                return next(data for name, data in events if name == "done")

            running = asyncio.create_task(consume())
        else:
            running = asyncio.create_task(server.run(server.RunRequest(task="Original requirement")))
        assert await asyncio.to_thread(model.entered.wait, 2)
        request_run_id = server.STEERING_STORE.request_run_id
        payload = server.SteerRequest(submission_id="addition-one", text="Use a concise table")
        first = await server.steer_run(request_run_id, payload)
        repeated = await server.steer_run(request_run_id, payload)
        assert first == repeated
        assert first["status"] == "queued"
        assert len(model.messages) == 1
        model.release.set()
        result = await asyncio.wait_for(running, 3)
        result = result if isinstance(result, dict) else result.model_dump()
        assert result["success"]
        assert result["request_run_id"] == request_run_id
        assert result["steps"] == 2
        assert result["tokens"] == 14
        assert len(model.messages) == 2
        assert "Original requirement" in str(model.messages[1])
        assert sum("Use a concise table" in item["content"] for item in model.messages[1] if item["role"] == "user") == 1
        assert [item["status"] for item in result["steering"]["items"]] == ["submitted"]
        if streaming:
            assert any(name == "answer_superseded" for name, _ in events)
            assert next(data["text"] for name, data in events if name == "answer").startswith("Revised:")
            assert any(name == "steer_submitted" for name, _ in events)
        with pytest.raises(HTTPException) as closed:
            await server.steer_run(request_run_id, server.SteerRequest(submission_id="late", text="Too late"))
        assert closed.value.status_code == 409
        assert (await server.steer_run(request_run_id, payload))["status"] == "submitted"

    asyncio.run(scenario())


@pytest.mark.parametrize("direct", [False, True])
def test_steering_cannot_reset_exhausted_request_steps(steering_server, monkeypatch, direct):
    model = steering_server
    monkeypatch.setattr(server, "_plan_run", lambda task: RunPlan(Route.DIRECT if direct else Route.REACT, task, task, False))

    async def scenario():
        running = asyncio.create_task(server.run(server.RunRequest(task="Original requirement", max_steps=1)))
        assert await asyncio.to_thread(model.entered.wait, 2)
        request_run_id = server.STEERING_STORE.request_run_id
        await server.steer_run(request_run_id, server.SteerRequest(submission_id="addition", text="New requirement"))
        model.release.set()
        result = await asyncio.wait_for(running, 3)
        assert not result.success
        assert result.steps == 1
        assert result.tokens == 7
        assert len(model.messages) == 1
        assert result.steering["items"][0]["status"] == "unprocessed"

    asyncio.run(scenario())


def test_steer_endpoints_isolate_owners_and_validate_reused_ids(steering_server):
    server.STEERING_STORE.register("private", "owner")

    async def scenario():
        for identity in (None, SimpleNamespace(user_id="other")):
            token = current_user.set(identity)
            try:
                with pytest.raises(HTTPException) as missing:
                    await server.steer_status("private")
                assert missing.value.status_code == 404
                with pytest.raises(HTTPException) as missing:
                    await server.steer_run("private", server.SteerRequest(submission_id="one", text="private"))
                assert missing.value.status_code == 404
            finally:
                current_user.reset(token)
        token = current_user.set(SimpleNamespace(user_id="owner"))
        try:
            await server.steer_run("private", server.SteerRequest(submission_id="one", text="first"))
            with pytest.raises(HTTPException) as conflict:
                await server.steer_run("private", server.SteerRequest(submission_id="one", text="changed"))
            assert conflict.value.status_code == 422
            assert len((await server.steer_status("private"))["items"]) == 1
        finally:
            current_user.reset(token)

    asyncio.run(scenario())


def test_suspended_request_keeps_steering_and_completed_tools_on_resume(steering_server, monkeypatch):
    effects = []
    waiting = []

    @tool
    def perform_once() -> str:
        """Record the effect once."""
        effects.append("done")
        return "saved"

    @tool
    def wait_once() -> str:
        """Wait on background work."""
        waiting.append("wait")
        if len(waiting) == 1:
            raise SuspendRun(["job"])
        return "ready"

    class Suspends(MockLLM):
        def chat(self, messages, tools=None):
            if not any(item["role"] == "tool" for item in messages):
                return LLMResponse(tool_calls=[ToolCall("effect", "perform_once", {}), ToolCall("wait", "wait_once", {})], usage=Usage(2, 3))
            users = [item["content"] for item in messages if item["role"] == "user"]
            return LLMResponse(content=" | ".join(users), usage=Usage(2, 3))

    monkeypatch.setattr(server, "REGISTRY", ToolRegistry([perform_once, wait_once]))
    monkeypatch.setattr(server, "_build_llm", Suspends)
    monkeypatch.setattr(server, "_plan_run", lambda task: RunPlan(Route.REACT, task, task, False))

    async def scenario():
        suspended = await server.run(server.RunRequest(task="Original requirement"))
        assert suspended.stop_reason == server.SUSPENDED_STOP_REASON
        assert suspended.request_run_id == suspended.run_id
        request_run_id = suspended.request_run_id
        await server.steer_run(request_run_id, server.SteerRequest(submission_id="during-suspension", text="Preserve the saved action"))
        restored = await server.resume_run(suspended.run_id)
        assert restored.success
        assert restored.request_run_id == request_run_id
        assert "Preserve the saved action" in restored.answer
        assert effects == ["done"]
        assert len(waiting) == 2
        assert restored.steps == 2
        assert restored.tokens == 10
        assert restored.steering["items"][0]["status"] == "submitted"
        calls = restored.trajectory[0]["tool_calls"]
        assert len(calls) == 2 and all(item["observation"] for item in calls)

    asyncio.run(scenario())


@pytest.mark.parametrize("operation", ["dismiss", "legacy_resume"])
def test_unresumable_request_no_longer_accepts_steering(steering_server, operation):
    server.CHECKPOINT_STORE.save(RunCheckpoint(run_id="stopped", task="Original requirement", checkpoint={}))
    server.STEERING_STORE.register("stopped")
    server.STEERING_STORE.enqueue("stopped", "pending", "New requirement")

    async def scenario():
        if operation == "dismiss":
            assert (await server.dismiss_run("stopped"))["dismissed"]
        else:
            with pytest.raises(HTTPException) as legacy:
                await server.resume_run("stopped")
            assert legacy.value.status_code == 409
        with pytest.raises(HTTPException) as closed:
            await server.steer_run("stopped", server.SteerRequest(submission_id="late", text="Too late"))
        assert closed.value.status_code == 409
        snapshot = await server.steer_status("stopped")
        assert snapshot["items"][0]["status"] == "unprocessed"

    asyncio.run(scenario())


def test_stream_preserves_tool_identity_and_actual_start_boundary(steering_server):
    call = {"id": "spawn-one", "name": "spawn_subagent", "arguments": {"task": "Original work"}}

    class ToolEvents:
        async def aiter_run(self, task):
            yield RunEvent(THINK_COMPLETED, {"step": 2, "tool_calls": [call], "instruction_version": 3})
            yield RunEvent(TOOL_STARTED, {"step": 2, **call})
            yield RunEvent(TOOL_COMPLETED, {"step": 2, "id": call["id"], "name": call["name"], "observation": "worker started"})

    async def scenario():
        return [item async for item in server._stream_leader_steps(task="Original work", agent=ToolEvents())]

    events = asyncio.run(scenario())
    assert [name for name, _ in events] == ["tool_call", "act_start", "tool_started", "tool_result"]
    assert events[0][1]["instruction_version"] == 3
    assert events[0][1]["tool"]["id"] == "spawn-one"
    assert events[2][1] == {"step": 2, **call}
    assert events[3][1]["id"] == "spawn-one"
