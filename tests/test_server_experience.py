"""Feedback must refer to a saved answer and reviewed lessons must stay scoped."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import pytest
from fastapi import HTTPException

from agent import InMemoryCheckpointStore, InMemorySessionStore, LLMResponse, MockLLM, ToolRegistry, Usage
from agent.auth import User, current_user
from agent.experience.models import LessonRecord
from agent.experience.repository import InMemoryExperienceRepository
from agent.experience.service import ExperienceService
from agent.memory.context import SessionContextProvider
from agent.state.checkpoints import RunCheckpoint
from agent.trigger.router import Route, RunPlan
from app import server
from app.config import AgentConfig, RouterConfig
from app.experience import (
    FeedbackDeleteRequest, FeedbackRequest, LessonDeleteRequest,
    LessonPublishRequest, LessonVerifyRequest,
)
from agent.token_budget import TokenBudget

def _resumable(checkpoint):
    """Add the root ledger the server stores with every resumable checkpoint."""
    return {**checkpoint, server.ROOT_BUDGET_CHECKPOINT_KEY: TokenBudget(100_000).snapshot()}


class _AnswerLLM(MockLLM):
    def chat(self, messages, tools=None):
        combined = "\n".join(str(message.get("content") or "") for message in messages)
        answer = "saw-reviewed-lesson" if "LESSON_TEST_MARKER" in combined else "A saved answer."
        return LLMResponse(content=answer, usage=Usage(1, 1))


@pytest.fixture
def experience_server(monkeypatch):
    service = ExperienceService(InMemoryExperienceRepository())
    monkeypatch.setattr(server, "EXPERIENCE_SERVICE", service)
    monkeypatch.setattr(server, "SESSION_STORE", InMemorySessionStore())
    monkeypatch.setattr(server, "CHECKPOINT_STORE", InMemoryCheckpointStore())
    monkeypatch.setattr(server, "CONFIG", replace(AgentConfig(), router=RouterConfig(enabled=False)))
    monkeypatch.setattr(server, "REGISTRY", ToolRegistry([]))
    for name in ("RAG_PIPELINE", "MEMORY_MANAGER", "JOB_RUNNER", "GATEWAY", "SKILL_REPOSITORY", "SANDBOX_MANAGER"):
        monkeypatch.setattr(server, name, None)
    monkeypatch.setattr(server, "_build_llm", _AnswerLLM)
    monkeypatch.setattr(server, "_build_fast_llm", MockLLM)
    monkeypatch.setattr(server, "_build_worker_llm", MockLLM)
    token = current_user.set(None)
    try:
        yield service, server.app.state.experience_api
    finally:
        current_user.reset(token)


async def _stream(task="Question", conversation_id="conversation", **kwargs):
    response = await server.stream(task, conversation_id=conversation_id, **kwargs)
    text = "".join([chunk async for chunk in response.body_iterator])
    events = {}
    for frame in text.split("\n\n"):
        if frame.startswith("event: "):
            name, body = frame.split("\n", 1)
            events[name[7:]] = json.loads(body.removeprefix("data: "))
    return events


def _saved_pair(conversation_id="conversation"):
    return SessionContextProvider(server.SESSION_STORE, conversation_id).record_turn("Actual question", "Actual answer")


def _feedback(api):
    _, answer_id = _saved_pair()
    return asyncio.run(api.record_feedback("conversation", answer_id, FeedbackRequest(vote="down", reason="Needs correction")))["feedback"]


def _lesson(service, api, *, publish=True):
    feedback = _feedback(api)
    lesson = service.repository.create_lesson(LessonRecord(
        namespace=feedback["namespace"], subject_id=feedback["subject_id"],
        feedback_id=feedback["feedback_id"], feedback_revision=feedback["revision"],
        source_digest=feedback["source_digest"], content="LESSON_TEST_MARKER: Use the checked output format.",
        conditions="Only when the user requests this output format.", scenario="json_output",
    ))
    if not publish:
        return lesson
    verified = asyncio.run(api.verify_lesson(lesson.lesson_id, LessonVerifyRequest(
        expected_version=lesson.version, verdict="PASS", note="Compared the requirement and exact source.",
        confirm_source=True, confirm_scope=True,
    )))["lesson"]
    return asyncio.run(api.publish_lesson(lesson.lesson_id, LessonPublishRequest(
        expected_version=verified["version"], review_note="Approved only for the stated conditions.",
    )))["lesson"]


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("direct", [False, True])
def test_completed_answers_return_persisted_message_ids(experience_server, monkeypatch, streaming, direct):
    if direct:
        monkeypatch.setattr(server, "CONFIG", replace(server.CONFIG, router=RouterConfig(enabled=True, act_on_direct=True)))
        monkeypatch.setattr(server, "_plan_run", lambda task: RunPlan(Route.DIRECT, task, task, False))
    if streaming:
        result = asyncio.run(_stream())["done"]
    else:
        result = asyncio.run(server.run(server.RunRequest(task="Question", conversation_id="conversation"))).model_dump()
    messages = server.SESSION_STORE.load_messages("conversation")
    assert result["user_message_id"] == messages[0]["id"]
    assert result["assistant_message_id"] == messages[1]["id"]
    assert messages[1]["in_reply_to"] == messages[0]["id"]
    assert messages[1]["completed"] is True


def test_stateless_answers_have_no_feedback_identity(experience_server):
    result = asyncio.run(server.run(server.RunRequest(task="Question")))
    assert result.user_message_id is None
    assert result.assistant_message_id is None


def test_voting_reads_server_evidence_and_never_constructs_a_model(experience_server, monkeypatch):
    service, api = experience_server
    def forbidden():
        raise AssertionError("Voting must not invoke a model.")
    monkeypatch.setattr(server, "_build_fast_llm", forbidden)
    user_id, answer_id = _saved_pair()
    # A later user message must not be mistaken for this answer's question.
    server.SESSION_STORE.append_message("conversation", {"role": "user", "content": "Unrelated later question"})
    saved = asyncio.run(api.record_feedback("conversation", answer_id, FeedbackRequest(vote="up")))["feedback"]
    assert saved["task"] == "Actual question"
    assert saved["answer"] == "Actual answer"
    assert saved["user_message_id"] == user_id
    repeated = asyncio.run(api.record_feedback("conversation", answer_id, FeedbackRequest(vote="up")))["feedback"]
    assert repeated["feedback_id"] == saved["feedback_id"]
    assert repeated["revision"] == saved["revision"]
    assert len(asyncio.run(api.list_feedback())["feedback"]) == 1


@pytest.mark.parametrize("message", [
    {"role": "assistant", "content": "Legacy answer"},
    {"role": "assistant", "content": "Partial answer", "completed": False, "in_reply_to": "question"},
    {"role": "assistant", "content": "Wrong link", "completed": True, "in_reply_to": "missing"},
])
def test_feedback_does_not_guess_a_question_for_unlinked_or_incomplete_answers(experience_server, message):
    _, api = experience_server
    server.SESSION_STORE.append_message("conversation", {"id": "question", "role": "user", "content": "Question"})
    answer_id = server.SESSION_STORE.append_message("conversation", message)
    with pytest.raises(HTTPException) as error:
        asyncio.run(api.record_feedback("conversation", answer_id, FeedbackRequest(vote="down")))
    assert error.value.status_code == 409


def test_feedback_is_scoped_and_unknown_ids_do_not_construct_a_model(experience_server, monkeypatch):
    _, api = experience_server
    feedback = _feedback(api)
    def forbidden():
        raise AssertionError("Unauthorized reflection must not build a model.")
    monkeypatch.setattr(server, "_build_fast_llm", forbidden)
    token = current_user.set(User("other-user", "other", "unused"))
    try:
        assert asyncio.run(api.list_feedback())["feedback"] == []
        assert asyncio.run(api.list_lessons())["lessons"] == []
        with pytest.raises(HTTPException) as error:
            asyncio.run(api.reflect(feedback["feedback_id"]))
        assert error.value.status_code == 404
        with pytest.raises(HTTPException) as error:
            asyncio.run(api.record_feedback("conversation", feedback["assistant_message_id"], FeedbackRequest(vote="up")))
        assert error.value.status_code == 404
    finally:
        current_user.reset(token)


def test_withdrawing_feedback_retires_published_lesson_and_stale_edit_conflicts(experience_server):
    service, api = experience_server
    lesson = _lesson(service, api)
    feedback = asyncio.run(api.list_feedback())["feedback"][0]
    changed = asyncio.run(api.record_feedback("conversation", feedback["assistant_message_id"], FeedbackRequest(
        vote="withdrawn", expected_revision=feedback["revision"],
    )))["feedback"]
    assert changed["revision"] > feedback["revision"]
    assert asyncio.run(api.list_lessons())["lessons"][0]["status"] == "retired"
    with pytest.raises(HTTPException) as error:
        asyncio.run(api.record_feedback("conversation", feedback["assistant_message_id"], FeedbackRequest(
            vote="up", expected_revision=feedback["revision"],
        )))
    assert error.value.status_code == 409


@pytest.mark.parametrize("streaming", [False, True])
def test_selected_lessons_bypass_direct_and_reach_model_context(experience_server, monkeypatch, streaming):
    service, api = experience_server
    lesson = _lesson(service, api)
    monkeypatch.setattr(server, "CONFIG", replace(server.CONFIG, router=RouterConfig(enabled=True, act_on_direct=True)))
    monkeypatch.setattr(server, "_plan_run", lambda task: RunPlan(Route.DIRECT, task, task, False))
    if streaming:
        events = asyncio.run(_stream(
            lesson_ids=lesson["lesson_id"], lesson_scenario="json_output",
            lesson_versions=json.dumps({lesson["lesson_id"]: lesson["version"]}),
        ))
        assert events["answer"]["text"] == "saw-reviewed-lesson"
        assert events["routing"]["phase"] == "experience_context"
    else:
        result = asyncio.run(server.run(server.RunRequest(
            task="Question", lesson_ids=[lesson["lesson_id"]], lesson_scenario="json_output",
            lesson_versions={lesson["lesson_id"]: lesson["version"]},
        )))
        assert result.answer == "saw-reviewed-lesson"
        assert result.routing["phase"] == "experience_context"


def test_resume_rebuilds_selected_lessons_and_links_the_original_stream_question(experience_server):
    service, api = experience_server
    lesson = _lesson(service, api)
    provider = SessionContextProvider(server.SESSION_STORE, "resume-conversation")
    question_id = provider.record_user_message("Original task", request_run_id="resume-experience")
    provider.record_user_message("A later unrelated task", request_run_id="unrelated")
    orchestrator, leader = server._build_leader_runtime(
        extra_context_providers=server._experience_providers(
            [lesson["lesson_id"]], "json_output", {lesson["lesson_id"]: lesson["version"]},
        ), attach_rag=False,
    )
    try:
        context = leader._loop._prepare_context("Original task", None)
        server.CHECKPOINT_STORE.save(RunCheckpoint(
            run_id="resume-experience", task="Original task", checkpoint=_resumable(context.checkpoint()),
            conversation_id="resume-conversation", user_message_recorded=True,
        ))
    finally:
        orchestrator.close()
    result = asyncio.run(server.resume_run("resume-experience"))
    assert result.success
    assert result.answer == "saw-reviewed-lesson"
    assert result.user_message_id == question_id
    answer = server.SESSION_STORE.load_messages("resume-conversation")[-1]
    assert result.assistant_message_id == answer["id"]
    assert answer["in_reply_to"] == question_id


def test_disabled_experience_is_explicit_and_plain_answers_still_work(experience_server, monkeypatch):
    _, api = experience_server
    monkeypatch.setattr(server, "EXPERIENCE_SERVICE", None)
    with pytest.raises(HTTPException) as error:
        asyncio.run(api.list_feedback())
    assert error.value.status_code == 503
    with pytest.raises(HTTPException) as error:
        asyncio.run(server.run(server.RunRequest(
            task="Question", lesson_ids=["lesson"], lesson_versions={"lesson": 1},
        )))
    assert error.value.status_code == 503
    assert asyncio.run(server.run(server.RunRequest(task="Question"))).success


def test_reflection_is_explicit_one_call_and_returns_only_a_draft(experience_server, monkeypatch):
    _, api = experience_server
    feedback = _feedback(api)
    calls = []

    class Proposer(MockLLM):
        def chat(self, messages, tools=None):
            calls.append((messages, tools))
            return LLMResponse(content=json.dumps({
                "content": "Check the requested output format before returning an answer.",
                "conditions": "Only for the format explicitly requested by the current user.",
                "scenario": "output_format",
            }), usage=Usage(1, 1))

    monkeypatch.setattr(server, "_build_fast_llm", Proposer)
    assert asyncio.run(api.list_lessons())["lessons"] == []
    lesson = asyncio.run(api.reflect(feedback["feedback_id"]))["lesson"]
    assert lesson["status"] == "draft"
    assert lesson["verification"]["verdict"] == "UNVERIFIED"
    assert len(calls) == 1 and calls[0][1] == []
    repeated = asyncio.run(api.reflect(feedback["feedback_id"]))["lesson"]
    assert repeated["lesson_id"] == lesson["lesson_id"]
    assert len(calls) == 1
    with pytest.raises(HTTPException) as error:
        asyncio.run(api.publish_lesson(lesson["lesson_id"], LessonPublishRequest(
            expected_version=lesson["version"], review_note="Not yet verified.",
        )))
    assert error.value.status_code == 409


def test_resume_preserves_checkpoint_if_selected_experience_was_withdrawn(experience_server, monkeypatch):
    service, api = experience_server
    lesson = _lesson(service, api)
    orchestrator, leader = server._build_leader_runtime(
        extra_context_providers=server._experience_providers(
            [lesson["lesson_id"]], "json_output", {lesson["lesson_id"]: lesson["version"]},
        ), attach_rag=False,
    )
    try:
        context = leader._loop._prepare_context("Original task", None)
        server.CHECKPOINT_STORE.save(RunCheckpoint(
            run_id="withdrawn-experience", task="Original task", checkpoint=_resumable(context.checkpoint()),
        ))
    finally:
        orchestrator.close()
    feedback = asyncio.run(api.list_feedback())["feedback"][0]
    asyncio.run(api.record_feedback("conversation", feedback["assistant_message_id"], FeedbackRequest(
        vote="withdrawn", expected_revision=feedback["revision"],
    )))

    class NoModelCall(MockLLM):
        def chat(self, messages, tools=None):
            raise AssertionError("A stale checkpoint must fail before calling a model.")

    monkeypatch.setattr(server, "_build_llm", NoModelCall)
    result = asyncio.run(server.resume_run("withdrawn-experience"))
    assert not result.success
    assert result.stop_reason == "context_integrity"
    assert result.resume_available
    stored = server.CHECKPOINT_STORE.load("withdrawn-experience")
    assert stored is not None and stored.claim_owner is None
    assert stored.checkpoint == _resumable(context.checkpoint())


def test_selected_lessons_require_an_explicit_scenario_before_execution(experience_server):
    with pytest.raises(HTTPException) as error:
        asyncio.run(server.run(server.RunRequest(
            task="Question", lesson_ids=["lesson"], lesson_versions={"lesson": 1},
        )))
    assert error.value.status_code == 422


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("versions", [{}, {"other": 1}, {"lesson": 0}, {"lesson": -1}])
def test_selected_lessons_require_an_exact_positive_version_map(experience_server, monkeypatch, streaming, versions):
    def forbidden(*args, **kwargs):
        raise AssertionError("Invalid selection must fail before model setup.")
    monkeypatch.setattr(server, "_build_llm", forbidden)
    monkeypatch.setattr(server, "_build_fast_llm", forbidden)
    with pytest.raises(HTTPException) as error:
        if streaming:
            asyncio.run(server.stream(
                "Question", lesson_ids="lesson", lesson_scenario="json_output",
                lesson_versions=json.dumps(versions),
            ))
        else:
            asyncio.run(server.run(server.RunRequest(
                task="Question", lesson_ids=["lesson"], lesson_scenario="json_output",
                lesson_versions=versions,
            )))
    assert error.value.status_code == 422


@pytest.mark.parametrize("versions", ["[]", "null", "", '{"lesson":1,"lesson":2}', '{"lesson":true}', '{"lesson":"1"}'])
def test_stream_rejects_malformed_or_noninteger_lesson_versions(experience_server, versions):
    with pytest.raises(HTTPException) as error:
        asyncio.run(server.stream(
            "Question", lesson_ids="lesson", lesson_scenario="json_output", lesson_versions=versions,
        ))
    assert error.value.status_code == 422


@pytest.mark.parametrize("streaming", [False, True])
def test_selected_version_mismatch_stops_before_model_call(experience_server, monkeypatch, streaming):
    service, api = experience_server
    lesson = _lesson(service, api)

    class NoModelCall(MockLLM):
        def chat(self, messages, tools=None):
            raise AssertionError("An unapproved lesson version must not reach the model.")

    monkeypatch.setattr(server, "_build_llm", NoModelCall)
    versions = {lesson["lesson_id"]: lesson["version"] + 1}
    if streaming:
        events = asyncio.run(_stream(
            lesson_ids=lesson["lesson_id"], lesson_scenario="json_output", lesson_versions=json.dumps(versions),
        ))
        result = events["done"]
    else:
        result = asyncio.run(server.run(server.RunRequest(
            task="Question", lesson_ids=[lesson["lesson_id"]], lesson_scenario="json_output", lesson_versions=versions,
        ))).model_dump()
    assert not result["success"]
    assert result["stop_reason"] == "context_integrity"


def test_versions_cannot_select_an_unlisted_lesson(experience_server):
    with pytest.raises(HTTPException) as error:
        asyncio.run(server.run(server.RunRequest(task="Question", lesson_versions={"lesson": 1})))
    assert error.value.status_code == 422


def test_startup_opens_durable_experience_store_and_honors_disable(monkeypatch, tmp_path):
    monkeypatch.setenv("EXPERIENCE_DB_PATH", str(tmp_path / "experience.sqlite"))
    monkeypatch.delenv("ENABLE_EXPERIENCE_MEMORY", raising=False)
    service = server._start_experience()
    try:
        assert (tmp_path / "experience.sqlite").exists()
    finally:
        service.repository.close()
    monkeypatch.setenv("ENABLE_EXPERIENCE_MEMORY", "0")
    assert server._start_experience() is None


@pytest.mark.parametrize("status", ["draft", "published", "retired"])
def test_delete_lesson_keeps_feedback_and_original_conversation(experience_server, status):
    service, api = experience_server
    created = _lesson(service, api, publish=status == "published")
    lesson = created if isinstance(created, dict) else created.to_dict()
    if status == "retired":
        lesson = service.retire_lesson(
            lesson["lesson_id"], namespace=lesson["namespace"], subject_id=lesson["subject_id"],
            expected_version=lesson["version"],
        ).to_dict()
    messages = server.SESSION_STORE.load_messages("conversation")
    feedback = asyncio.run(api.list_feedback())["feedback"]
    result = asyncio.run(api.delete_lesson(
        lesson["lesson_id"], LessonDeleteRequest(expected_version=lesson["version"]),
    ))
    assert result == {"deleted": True, "lesson_id": lesson["lesson_id"]}
    assert asyncio.run(api.list_lessons())["lessons"] == []
    assert asyncio.run(api.list_feedback())["feedback"] == feedback
    assert server.SESSION_STORE.load_messages("conversation") == messages
    with pytest.raises(HTTPException) as error:
        asyncio.run(api.delete_lesson(
            lesson["lesson_id"], LessonDeleteRequest(expected_version=lesson["version"]),
        ))
    assert error.value.status_code == 404


def test_delete_feedback_cascades_its_lessons_but_keeps_other_cases_and_chat(experience_server):
    service, api = experience_server
    lesson = _lesson(service, api)
    other = _lesson(service, api)
    feedback = service.repository.get_feedback(
        lesson["feedback_id"], namespace=lesson["namespace"], subject_id=lesson["subject_id"],
    )
    messages = server.SESSION_STORE.load_messages("conversation")
    result = asyncio.run(api.delete_feedback(
        feedback.feedback_id, FeedbackDeleteRequest(expected_revision=feedback.revision),
    ))
    assert result == {
        "deleted": True, "feedback_id": feedback.feedback_id,
        "deleted_lesson_ids": [lesson["lesson_id"]],
    }
    assert [row["feedback_id"] for row in asyncio.run(api.list_feedback())["feedback"]] == [other["feedback_id"]]
    assert [row["lesson_id"] for row in asyncio.run(api.list_lessons())["lessons"]] == [other["lesson_id"]]
    assert server.SESSION_STORE.load_messages("conversation") == messages
    with pytest.raises(HTTPException) as error:
        asyncio.run(api.delete_feedback(
            feedback.feedback_id, FeedbackDeleteRequest(expected_revision=feedback.revision),
        ))
    assert error.value.status_code == 404


@pytest.mark.parametrize("kind", ["feedback", "lesson"])
def test_deletion_rejects_other_accounts_without_removing_records(experience_server, kind):
    service, api = experience_server
    lesson = _lesson(service, api)
    feedback = asyncio.run(api.list_feedback())["feedback"][0]
    token = current_user.set(User("other-user", "other", "unused"))
    try:
        with pytest.raises(HTTPException) as error:
            if kind == "feedback":
                asyncio.run(api.delete_feedback(
                    feedback["feedback_id"], FeedbackDeleteRequest(expected_revision=feedback["revision"]),
                ))
            else:
                asyncio.run(api.delete_lesson(
                    lesson["lesson_id"], LessonDeleteRequest(expected_version=lesson["version"]),
                ))
        assert error.value.status_code == 404
    finally:
        current_user.reset(token)
    assert asyncio.run(api.list_feedback())["feedback"] == [feedback]
    assert asyncio.run(api.list_lessons())["lessons"] == [lesson]


@pytest.mark.parametrize("kind", ["feedback", "lesson"])
def test_deletion_requires_the_observed_current_version(experience_server, kind):
    service, api = experience_server
    lesson = _lesson(service, api)
    feedback = asyncio.run(api.list_feedback())["feedback"][0]
    with pytest.raises(HTTPException) as error:
        if kind == "feedback":
            asyncio.run(api.delete_feedback(
                feedback["feedback_id"], FeedbackDeleteRequest(expected_revision=feedback["revision"] + 1),
            ))
        else:
            asyncio.run(api.delete_lesson(
                lesson["lesson_id"], LessonDeleteRequest(expected_version=lesson["version"] + 1),
            ))
    assert error.value.status_code == 409
    assert asyncio.run(api.list_feedback())["feedback"] == [feedback]
    assert asyncio.run(api.list_lessons())["lessons"] == [lesson]


@pytest.mark.parametrize("kind", ["feedback", "lesson"])
def test_deleted_experience_cannot_reach_a_new_model_call(experience_server, monkeypatch, kind):
    service, api = experience_server
    lesson = _lesson(service, api)
    feedback = asyncio.run(api.list_feedback())["feedback"][0]
    if kind == "feedback":
        asyncio.run(api.delete_feedback(
            feedback["feedback_id"], FeedbackDeleteRequest(expected_revision=feedback["revision"]),
        ))
    else:
        asyncio.run(api.delete_lesson(
            lesson["lesson_id"], LessonDeleteRequest(expected_version=lesson["version"]),
        ))

    class NoModelCall(MockLLM):
        def chat(self, messages, tools=None):
            raise AssertionError("Deleted experience must be rejected before calling a model.")

    monkeypatch.setattr(server, "_build_llm", NoModelCall)
    result = asyncio.run(server.run(server.RunRequest(
        task="Question", lesson_ids=[lesson["lesson_id"]], lesson_scenario="json_output",
        lesson_versions={lesson["lesson_id"]: lesson["version"]},
    )))
    assert not result.success
    assert result.stop_reason == "context_integrity"


def test_deletion_is_unavailable_when_experience_is_disabled(experience_server, monkeypatch):
    _, api = experience_server
    monkeypatch.setattr(server, "EXPERIENCE_SERVICE", None)
    for operation in (
        lambda: api.delete_feedback("feedback", FeedbackDeleteRequest(expected_revision=1)),
        lambda: api.delete_lesson("lesson", LessonDeleteRequest(expected_version=1)),
    ):
        with pytest.raises(HTTPException) as error:
            asyncio.run(operation())
        assert error.value.status_code == 503


@pytest.mark.parametrize("request_class, field", [
    (FeedbackDeleteRequest, "expected_revision"),
    (LessonDeleteRequest, "expected_version"),
])
@pytest.mark.parametrize("value", [None, 0, -1, True, "1", 1.0])
def test_delete_request_requires_a_strict_positive_integer(request_class, field, value):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        request_class(**{field: value})


def test_delete_routes_are_registered():
    routes = {(route.path, method) for route in server.app.routes for method in getattr(route, "methods", ())}
    assert ("/api/experience/feedback/{feedback_id}", "DELETE") in routes
    assert ("/api/experience/lessons/{lesson_id}", "DELETE") in routes
