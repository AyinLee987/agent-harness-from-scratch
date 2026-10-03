"""Limit failures need a persisted outcome to review, not a fabricated final answer."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import pytest

from agent import InMemoryCheckpointStore, InMemorySessionStore, LLMResponse, MockLLM, ToolRegistry, Usage
from agent.auth import current_user
from agent.execution_control import ExecutionCancelled
from agent.experience.outcomes import is_limit_stop, limit_feedback_message
from agent.experience.repository import InMemoryExperienceRepository
from agent.experience.service import ExperienceService
from agent.memory.context import SessionContextProvider
from agent.state.checkpoints import RunCheckpoint
from agent.state.context import ExecutionContext
from agent.trigger.router import Route, RunPlan
from app import server
from app.config import AgentConfig, RouterConfig
from app.experience import FeedbackRequest
from agent.token_budget import TokenBudget

def _resumable(checkpoint):
    """Add the root ledger the server stores with every resumable checkpoint."""
    return {**checkpoint, server.ROOT_BUDGET_CHECKPOINT_KEY: TokenBudget(100_000).snapshot()}


PRIVATE_FRAGMENT = "PRIVATE_PARTIAL_MODEL_REASONING_NOT_AN_ANSWER"


class _TruncatedLLM(MockLLM):
    def chat(self, messages, tools=None):
        return LLMResponse(content=PRIVATE_FRAGMENT, finish_reason="length", usage=Usage(1, 1))


class _TruncatedStreamLLM(_TruncatedLLM):
    async def astream(self, messages, tools=None):
        yield {"type": "text", "data": PRIVATE_FRAGMENT}
        yield {"type": "finish", "data": {"reason": "length"}}
        yield {"type": "usage", "data": {"prompt_tokens": 1, "completion_tokens": 1}}


@pytest.fixture
def limit_server(monkeypatch):
    monkeypatch.setattr(server, "CONFIG", replace(AgentConfig(), router=RouterConfig(enabled=False)))
    monkeypatch.setattr(server, "SESSION_STORE", InMemorySessionStore())
    monkeypatch.setattr(server, "CHECKPOINT_STORE", InMemoryCheckpointStore())
    monkeypatch.setattr(server, "REGISTRY", ToolRegistry([]))
    monkeypatch.setattr(server, "EXPERIENCE_SERVICE", ExperienceService(InMemoryExperienceRepository()))
    for name in ("RAG_PIPELINE", "MEMORY_MANAGER", "JOB_RUNNER", "GATEWAY", "SKILL_REPOSITORY", "SANDBOX_MANAGER"):
        monkeypatch.setattr(server, name, None)
    monkeypatch.setattr(server, "_build_llm", _TruncatedLLM)
    monkeypatch.setattr(server, "_build_fast_llm", MockLLM)
    monkeypatch.setattr(server, "_build_worker_llm", MockLLM)
    token = current_user.set(None)
    try:
        yield
    finally:
        current_user.reset(token)


def _configure_limit(monkeypatch, kind, *, direct=False):
    config = server.CONFIG
    monkeypatch.setattr(server, "CONFIG", replace(
        config, leader=replace(config.leader, max_steps=0 if kind == "steps" else 10,
                               max_tokens=1 if kind == "tokens" else 100000),
        router=replace(config.router, enabled=direct, act_on_direct=direct,
                       direct_max_steps=0 if kind == "steps" else 3),
    ))
    monkeypatch.setattr(server, "_plan_run", lambda task: RunPlan(
        Route.DIRECT if direct else Route.REACT, task, task, False,
    ))


async def _stream(conversation_id="conversation"):
    response = await server.stream("Original question", conversation_id=conversation_id)
    rendered = "".join([chunk async for chunk in response.body_iterator])
    events = []
    for frame in rendered.split("\n\n"):
        if frame.startswith("event: "):
            name, body = frame.split("\n", 1)
            events.append((name[7:], json.loads(body.removeprefix("data: "))))
    return events


def _check_outcome(result, *, kind, conversation_id="conversation", question_id=None):
    assert not result["success"]
    reason = result["stop_reason"]
    assert is_limit_stop(reason)
    assert ("max_steps" in reason if kind == "steps" else
            "max_tokens" in reason or reason.startswith("budget:") if kind == "tokens" else
            reason == "llm_output_truncated")
    messages = server.SESSION_STORE.load_messages(conversation_id)
    answer = next(message for message in messages if message["id"] == result["assistant_message_id"])
    assert answer["role"] == "assistant"
    assert answer["completed"] is False
    assert answer["feedback_eligible"] is True
    assert answer["message_kind"] == "run_outcome"
    assert answer["stop_reason"] == reason
    assert answer["content"] == result["feedback_message"] == limit_feedback_message(reason)
    assert answer["in_reply_to"] == result["user_message_id"]
    if question_id is not None:
        assert answer["in_reply_to"] == question_id
    assert PRIVATE_FRAGMENT not in json.dumps(messages)
    feedback = asyncio.run(server.app.state.experience_api.record_feedback(
        conversation_id, answer["id"], FeedbackRequest(vote="down", reason="Run stopped at its limit."),
    ))["feedback"]
    assert feedback["answer"] == answer["content"]
    assert feedback["stop_reason"] == reason
    assert feedback["source_complete"] is False
    return answer


@pytest.mark.parametrize("kind", ["steps", "tokens", "length"])
@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
def test_limit_stop_has_feedback_identity_without_becoming_a_success(limit_server, monkeypatch, kind, direct, streaming):
    _configure_limit(monkeypatch, kind, direct=direct)
    if streaming:
        events = asyncio.run(_stream())
        assert not any(name == "answer" for name, _ in events)
        result = next(data for name, data in events if name == "done")
        assert any(name == "error" for name, _ in events)
    else:
        result = asyncio.run(server.run(server.RunRequest(
            task="Original question", conversation_id="conversation",
        ))).model_dump()
    _check_outcome(result, kind=kind)
    assert len(server.SESSION_STORE.load_messages("conversation")) == 2


@pytest.mark.parametrize("kind", ["steps", "tokens", "length"])
@pytest.mark.parametrize("recorded", [False, True])
def test_resumed_limit_stop_uses_the_exact_original_question(limit_server, monkeypatch, kind, recorded):
    _configure_limit(monkeypatch, kind)
    provider = SessionContextProvider(server.SESSION_STORE, "conversation")
    question_id = None
    if recorded:
        question_id = provider.record_user_message("Original question", request_run_id="limit-resume")
        provider.record_user_message("Unrelated later question", request_run_id="another-run")
    context = ExecutionContext(
        max_steps=0 if kind == "steps" else 10,
        max_tokens=1 if kind == "tokens" else 100000,
        messages=[{"role": "user", "content": "Original question"}],
    )
    server.CHECKPOINT_STORE.save(RunCheckpoint(
        run_id="limit-resume", task="Original question", checkpoint=_resumable(context.checkpoint()),
        conversation_id="conversation", user_message_recorded=recorded,
    ))
    result = asyncio.run(server.resume_run("limit-resume")).model_dump()
    _check_outcome(result, kind=kind, question_id=question_id)
    assert server.CHECKPOINT_STORE.load("limit-resume") is None


def test_resumed_limit_stop_does_not_guess_a_legacy_unlinked_question(limit_server):
    provider = SessionContextProvider(server.SESSION_STORE, "conversation")
    provider.record_user_message("A nearby question with no run link")
    context = ExecutionContext(max_steps=0)
    server.CHECKPOINT_STORE.save(RunCheckpoint(
        run_id="legacy-limit", task="Original question", checkpoint=_resumable(context.checkpoint()),
        conversation_id="conversation", user_message_recorded=True,
    ))
    result = asyncio.run(server.resume_run("legacy-limit"))
    assert is_limit_stop(result.stop_reason)
    assert result.assistant_message_id is None
    assert result.feedback_message is None
    assert len(server.SESSION_STORE.load_messages("conversation")) == 1


@pytest.mark.parametrize("path", ["run", "stream", "resume"])
def test_limit_stop_without_conversation_does_not_invent_a_feedback_identity(limit_server, path):
    if path == "run":
        result = asyncio.run(server.run(server.RunRequest(task="Original question"))).model_dump()
    elif path == "stream":
        result = next(data for name, data in asyncio.run(_stream(None)) if name == "done")
    else:
        server.CHECKPOINT_STORE.save(RunCheckpoint(
            run_id="stateless-limit", task="Original question", checkpoint=_resumable(ExecutionContext(max_steps=0).checkpoint()),
        ))
        result = asyncio.run(server.resume_run("stateless-limit")).model_dump()
    assert not result["success"]
    assert result["assistant_message_id"] is None
    assert result["feedback_message"] is None


@pytest.mark.parametrize("direct", [False, True])
def test_partial_native_stream_text_is_not_the_saved_feedback_case(limit_server, monkeypatch, direct):
    _configure_limit(monkeypatch, "length", direct=direct)
    monkeypatch.setattr(server, "_build_llm", _TruncatedStreamLLM)
    events = asyncio.run(_stream())
    assert any(name == "text" for name, _ in events)
    result = next(data for name, data in events if name == "done")
    _check_outcome(result, kind="length")


@pytest.mark.parametrize("streaming", [False, True])
def test_next_turn_receives_only_the_limit_receipt_not_private_partial_text(limit_server, monkeypatch, streaming):
    _configure_limit(monkeypatch, "length")
    if streaming:
        asyncio.run(_stream())
    else:
        asyncio.run(server.run(server.RunRequest(task="Original question", conversation_id="conversation")))

    class FollowupLLM(MockLLM):
        def chat(self, messages, tools=None):
            transcript = json.dumps(messages)
            assert PRIVATE_FRAGMENT not in transcript
            assert limit_feedback_message("llm_output_truncated").splitlines()[0] in transcript
            return LLMResponse(content="A new complete answer.", finish_reason="stop", usage=Usage(1, 1))

    monkeypatch.setattr(server, "_build_llm", FollowupLLM)
    result = asyncio.run(server.run(server.RunRequest(task="Try again briefly.", conversation_id="conversation")))
    assert result.success
    assert result.answer == "A new complete answer."


@pytest.mark.parametrize("streaming", [False, True])
def test_failed_limit_receipt_write_never_announces_a_feedback_identity(limit_server, monkeypatch, streaming):
    class BrokenStore(InMemorySessionStore):
        def append_message(self, conversation_id, message):
            if message.get("message_kind") == "run_outcome":
                raise OSError("Outcome write failed.")
            return super().append_message(conversation_id, message)

    monkeypatch.setattr(server, "SESSION_STORE", BrokenStore())
    frames = []

    async def execute_stream():
        response = await server.stream("Original question", conversation_id="conversation")
        async for chunk in response.body_iterator:
            frames.append(chunk)

    with pytest.raises(OSError, match="Outcome write failed"):
        if streaming:
            asyncio.run(execute_stream())
        else:
            asyncio.run(server.run(server.RunRequest(task="Original question", conversation_id="conversation")))
    assert not any(frame.startswith("event: done") for frame in frames)
    assert [message["role"] for message in server.SESSION_STORE.load_messages("conversation")] == ["user"]


@pytest.mark.parametrize("reason", ["suspended_on_jobs", "cancelled", "timed_out", "context_integrity", "llm_content_filtered", "llm_unavailable"])
def test_unrelated_failures_cannot_be_saved_as_limit_feedback(limit_server, reason):
    provider = SessionContextProvider(server.SESSION_STORE, "conversation")
    question_id = provider.record_user_message("Question")
    assert server._record_limit_feedback(provider, question_id, reason) == (None, None)
    assert len(server.SESSION_STORE.load_messages("conversation")) == 1


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("cancelled", [False, True])
def test_nonlimit_incomplete_runs_keep_feedback_disabled(limit_server, monkeypatch, direct, streaming, cancelled):
    _configure_limit(monkeypatch, "length", direct=direct)

    class IncompleteLLM(MockLLM):
        def chat(self, messages, tools=None):
            if cancelled:
                raise ExecutionCancelled("Cancelled test run.")
            return LLMResponse(content=PRIVATE_FRAGMENT, finish_reason="content_filter", usage=Usage(1, 1))

    monkeypatch.setattr(server, "_build_llm", IncompleteLLM)
    if streaming:
        result = next(data for name, data in asyncio.run(_stream()) if name == "done")
    else:
        result = asyncio.run(server.run(server.RunRequest(task="Original question", conversation_id="conversation"))).model_dump()
    assert not result["success"]
    assert result["stop_reason"] == ("cancelled" if cancelled else "llm_content_filtered")
    assert result["assistant_message_id"] is None
    assert result["feedback_message"] is None
    assert not any(message.get("feedback_eligible") for message in server.SESSION_STORE.load_messages("conversation"))
