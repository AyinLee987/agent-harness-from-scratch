"""A persisted failure is reviewable evidence, but never a complete final answer."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import pytest
from fastapi import HTTPException

from agent import InMemorySessionStore, LLMResponse, MockLLM, Usage
from agent.auth import current_user
from agent.experience.models import (
    ExperienceConflictError, ExperienceValidationError, FeedbackRecord, LessonStatus,
)
from agent.experience.outcomes import is_limit_stop, limit_feedback_message
from agent.experience.repository import InMemoryExperienceRepository, SQLiteExperienceRepository
from agent.experience.service import ExperienceService
from app.experience import ExperienceAPI, FeedbackRequest


SCOPE = {"namespace": "failure-tests", "subject_id": "alice"}
LIMIT = "budget: max_tokens (1000) reached"


@pytest.fixture
def api():
    store = InMemorySessionStore()
    service = ExperienceService(InMemoryExperienceRepository())

    def forbidden():
        pytest.fail("Voting on failure must not construct a model.")

    api = ExperienceAPI(
        get_service=lambda: service, get_session_store=lambda: store,
        get_scope=lambda: SCOPE, build_llm=forbidden,
    )
    token = current_user.set(None)
    try:
        yield api, store, service
    finally:
        current_user.reset(token)


def saved_failure(store, reason=LIMIT, **overrides):
    question_id = store.append_message("conversation", {"role": "user", "content": "Explain transactions."})
    values = {
        "role": "assistant", "content": limit_feedback_message(reason), "in_reply_to": question_id,
        "completed": False, "feedback_eligible": True, "stop_reason": reason,
        "message_kind": "run_outcome",
    }
    values.update(overrides)
    return store.append_message("conversation", values)


@pytest.mark.parametrize("reason", [LIMIT, "budget", "budget: shared allowance exhausted", "max_steps", "max_tokens", "llm_output_truncated"])
def test_persisted_limit_outcome_accepts_feedback_without_claiming_completion(api, reason):
    handler, store, _ = api
    message_id = saved_failure(store, reason)
    record = asyncio.run(handler.record_feedback(
        "conversation", message_id, FeedbackRequest(vote="down", reason="No completed answer."),
    ))["feedback"]
    assert record["stop_reason"] == reason
    assert record["source_complete"] is False
    assert record["answer"] == limit_feedback_message(reason)
    assert store.load_messages("conversation")[-1]["completed"] is False


@pytest.mark.parametrize("overrides", [
    {"feedback_eligible": False}, {"feedback_eligible": "true"}, {"message_kind": "answer"},
    {"in_reply_to": "unknown"}, {"completed": True}, {"stop_reason": "cancelled"},
    {"stop_reason": "suspended"}, {"stop_reason": "context_integrity"},
    {"content": "Internal reasoning must not become a feedback source."},
])
def test_arbitrary_partial_or_forged_outcome_cannot_become_a_feedback_source(api, overrides):
    handler, store, _ = api
    message_id = saved_failure(store, **overrides)
    with pytest.raises(HTTPException) as caught:
        asyncio.run(handler.record_feedback("conversation", message_id, FeedbackRequest(vote="down")))
    assert caught.value.status_code == 409


def test_failure_feedback_is_bound_to_its_original_question_and_revision(api):
    handler, store, service = api
    message_id = saved_failure(store)
    store.append_message("conversation", {"role": "user", "content": "An unrelated newer question."})
    record = asyncio.run(handler.record_feedback(
        "conversation", message_id, FeedbackRequest(vote="down", expected_revision=0),
    ))["feedback"]
    assert record["task"] == "Explain transactions."
    withdrawn = asyncio.run(handler.record_feedback(
        "conversation", message_id, FeedbackRequest(vote="withdrawn", expected_revision=record["revision"]),
    ))["feedback"]
    assert withdrawn["revision"] == 2
    assert withdrawn["stop_reason"] == LIMIT
    assert len(service.repository.list_feedback(**SCOPE)) == 1


class DraftModel(MockLLM):
    def __init__(self):
        super().__init__()
        self.messages = []

    def chat(self, messages, tools=None):
        self.messages = messages
        return LLMResponse(content=json.dumps({
            "content": "Check remaining output capacity before a long answer.",
            "conditions": "Only a hypothesis until checked against a complete rerun.",
            "scenario": "budget_limits",
        }), usage=Usage(1, 1))


def test_failure_reason_reaches_reflection_but_a_status_notice_cannot_be_published(api):
    handler, store, service = api
    message_id = saved_failure(store)
    feedback = asyncio.run(handler.record_feedback(
        "conversation", message_id, FeedbackRequest(vote="down"),
    ))["feedback"]
    llm = DraftModel()
    lesson = service.reflect(feedback["feedback_id"], **SCOPE, llm=llm)
    evidence = json.loads(llm.messages[1]["content"])
    assert evidence["stop_reason"] == LIMIT
    assert evidence["source_complete"] is False
    assert lesson.status == LessonStatus.DRAFT
    checked = service.verify_lesson(lesson.lesson_id, **SCOPE, expected_version=1, mode="json")
    assert checked.verification["case_verdict"] == "UNVERIFIED"
    service.verify_lesson(
        lesson.lesson_id, **SCOPE, expected_version=1, mode="manual", verdict="PASS",
        note="The status confirms a limit, not a tested repair.", confirm_source=True, confirm_scope=True,
    )
    with pytest.raises(ExperienceConflictError):
        service.publish_lesson(lesson.lesson_id, **SCOPE, expected_version=1, review_note="Attempt publication.")


def test_old_feedback_payloads_default_to_a_finished_answer():
    assert FeedbackRecord.from_dict({"feedback_id": "legacy"}).stop_reason == "finished"


def test_vote_payload_cannot_relabel_a_server_recorded_failure_as_finished(api):
    handler, store, _ = api
    message_id = saved_failure(store)
    request = FeedbackRequest.model_validate({"vote": "down", "stop_reason": "finished", "completed": True})
    feedback = asyncio.run(handler.record_feedback("conversation", message_id, request))["feedback"]
    assert feedback["stop_reason"] == LIMIT
    assert feedback["source_complete"] is False


def test_service_binds_stop_reason_into_the_source_digest():
    service = ExperienceService(InMemoryExperienceRepository())
    values = dict(
        **SCOPE, conversation_id="conversation", user_message_id="question", task="Question",
        answer="Status", vote="down", assistant_message_id="answer",
    )
    first = service.record_feedback(**values)
    other = ExperienceService(InMemoryExperienceRepository()).record_feedback(**values, stop_reason=LIMIT)
    assert first.source_digest != other.source_digest
    assert first.source_complete is True
    assert other.source_complete is False


@pytest.mark.parametrize("sqlite", [False, True])
def test_repository_retains_failure_reason_as_immutable_source_metadata(tmp_path, sqlite):
    path = str(tmp_path / "outcome.db")
    repository = SQLiteExperienceRepository(path) if sqlite else InMemoryExperienceRepository()
    try:
        record = FeedbackRecord(
            **SCOPE, conversation_id="conversation", user_message_id="question",
            assistant_message_id="answer", task="Question", answer=limit_feedback_message(LIMIT),
            source_digest="digest", source_complete=False, stop_reason=LIMIT,
        )
        saved = repository.record_feedback(record)
        changed = repository.record_feedback(replace(
            saved, stop_reason="finished", source_complete=True, reason="Updated note",
        ), expected_revision=1)
        assert changed.stop_reason == LIMIT
        assert changed.source_complete is False
        if sqlite:
            repository.close()
            repository = SQLiteExperienceRepository(path)
        assert repository.get_feedback(saved.feedback_id, **SCOPE).stop_reason == LIMIT
    finally:
        repository.close()


@pytest.mark.parametrize("reason", ["finished", "cancelled", "suspended", "context_integrity", "not_budget", "", None])
def test_only_terminal_limits_receive_outcome_records(reason):
    assert not is_limit_stop(reason)
    with pytest.raises(ValueError):
        limit_feedback_message(reason)


@pytest.mark.parametrize("reason,complete", [(LIMIT, True), ("cancelled", False), ("", False)])
def test_repository_does_not_accept_complete_limit_evidence_or_unapproved_failure_types(reason, complete):
    repository = InMemoryExperienceRepository()
    with pytest.raises(ExperienceValidationError):
        repository.record_feedback(FeedbackRecord(
            **SCOPE, conversation_id="conversation", user_message_id="question",
            assistant_message_id="answer", source_digest="digest",
            stop_reason=reason, source_complete=complete,
        ))
