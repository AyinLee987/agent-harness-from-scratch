"""A vote is evidence to review, never permission to publish a generated rule."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from agent import LLMResponse, MockLLM, ToolCall, Usage
from agent.experience import (
    ExperienceConflictError, ExperienceNotFoundError, ExperienceService,
    ExperienceValidationError, InMemoryExperienceRepository, LessonStatus,
    SQLiteExperienceRepository,
)
from agent.experience.service import redact_excerpt


SCOPE = {"namespace": "test", "subject_id": "user:alice"}
FENCE = chr(96) * 3
DRAFT = {
    "content": "Return raw JSON when machine-readable JSON is explicitly requested.",
    "conditions": "Only for explicit JSON output; this does not verify field values.",
    "scenario": "json_output",
}


class DraftLLM(MockLLM):
    def __init__(self, raw=None, hook=None):
        super().__init__()
        self.raw = json.dumps(DRAFT) if raw is None else raw
        self.hook = hook
        self.calls = []

    def chat(self, messages, tools=None):
        self.calls.append((messages, tools))
        if self.hook:
            self.hook()
        return LLMResponse(content=self.raw, usage=Usage(100, 80))


@pytest.fixture
def service():
    return ExperienceService(InMemoryExperienceRepository())


def case(service, **changes):
    values = dict(
        **SCOPE, conversation_id="conversation", user_message_id="question",
        assistant_message_id="answer", task="Return only JSON.",
        answer=FENCE + 'json\n{"ok": true}\n' + FENCE, vote="down",
        reason="Formatting did not follow the request.", correction="Remove the fence.",
        expected_revision=0,
    )
    values.update(changes)
    return service.record_feedback(**values)


def draft(service, **changes):
    feedback = case(service, **changes)
    lesson = service.reflect(feedback.feedback_id, **SCOPE, llm=DraftLLM())
    return feedback, lesson


def approve(service, lesson):
    return service.verify_lesson(
        lesson.lesson_id, **SCOPE, expected_version=lesson.version, mode="manual",
        verdict="PASS", note="The visible source supports only the explicit JSON-format condition.",
        confirm_source=True, confirm_scope=True,
    )


def test_recording_feedback_only_saves_evidence(service):
    feedback = case(service)
    assert feedback.revision == 1
    assert feedback.source_complete
    assert service.repository.list_lessons(**SCOPE) == []
    assert case(service).feedback_id == feedback.feedback_id
    assert case(service).revision == 1


def test_reflection_makes_one_tool_free_call_and_remains_an_unverified_draft(service):
    feedback = case(service)
    llm = DraftLLM()
    lesson = service.reflect(feedback.feedback_id, **SCOPE, llm=llm)
    repeated = service.reflect(feedback.feedback_id, **SCOPE, llm=llm)
    assert repeated.lesson_id == lesson.lesson_id
    assert len(llm.calls) == 1
    messages, tools = llm.calls[0]
    assert tools == []
    checks = json.loads(messages[1]["content"])["case_checks"]
    assert checks["case_verdict"] == "UNVERIFIED"
    assert lesson.status == LessonStatus.DRAFT
    assert lesson.verification["verdict"] == "UNVERIFIED"


@pytest.mark.parametrize("raw", [
    "not JSON",
    '{"content":"one","content":"two","conditions":"scope","scenario":"test"}',
    json.dumps({**DRAFT, "status": "published"}),
    json.dumps({**DRAFT, "confidence": 1}),
    json.dumps({**DRAFT, "content": ""}),
    json.dumps({**DRAFT, "scenario": "not a label"}),
    json.dumps({**DRAFT, "content": "x" * 1501}),
])
def test_malformed_model_drafts_are_not_saved(service, raw):
    feedback = case(service)
    with pytest.raises(ExperienceValidationError):
        service.reflect(feedback.feedback_id, **SCOPE, llm=DraftLLM(raw))
    assert service.repository.list_lessons(**SCOPE) == []


def test_reflection_tool_requests_are_rejected_without_execution(service):
    class ToolLLM(MockLLM):
        def chat(self, messages, tools=None):
            return LLMResponse(tool_calls=[
                ToolCall(id="request", name="write_file", arguments={"path": "out"})
            ])

    feedback = case(service)
    with pytest.raises(ExperienceValidationError, match="tool"):
        service.reflect(feedback.feedback_id, **SCOPE, llm=ToolLLM())
    assert service.repository.list_lessons(**SCOPE) == []


def test_withdrawal_during_model_call_cannot_commit_a_stale_lesson(service):
    feedback = case(service)
    llm = DraftLLM(hook=lambda: case(service, vote="withdrawn", expected_revision=1))
    with pytest.raises(ExperienceConflictError):
        service.reflect(feedback.feedback_id, **SCOPE, llm=llm)
    assert service.repository.list_lessons(**SCOPE) == []


def test_duplicate_inflight_reflection_does_not_spend_another_model_call(service):
    feedback = case(service)
    entered = threading.Event()
    released = threading.Event()

    def block():
        entered.set()
        assert released.wait(timeout=5)

    llm = DraftLLM(hook=block)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(service.reflect, feedback.feedback_id, **SCOPE, llm=llm)
        try:
            assert entered.wait(timeout=5)
            with pytest.raises(ExperienceConflictError, match="already"):
                service.reflect(feedback.feedback_id, **SCOPE, llm=llm)
        finally:
            released.set()
        lesson = future.result(timeout=5)
    assert len(llm.calls) == 1
    assert lesson.status == LessonStatus.DRAFT


def test_failed_reflection_releases_its_capacity(service):
    feedback = case(service)
    with pytest.raises(ExperienceValidationError):
        service.reflect(feedback.feedback_id, **SCOPE, llm=DraftLLM("invalid"))
    assert service.reflect(feedback.feedback_id, **SCOPE, llm=DraftLLM()).status == LessonStatus.DRAFT


def test_redacted_evidence_is_not_sent_or_publishable(service):
    secret = "sk-supersecretcredential123456789"
    feedback = case(
        service, task="Check api_key=" + secret,
        correction="Contact person@example.org for context.",
    )
    assert secret not in json.dumps(feedback.to_dict())
    assert "person@example.org" not in feedback.correction
    assert not feedback.source_complete
    llm = DraftLLM()
    lesson = service.reflect(feedback.feedback_id, **SCOPE, llm=llm)
    assert secret not in json.dumps(llm.calls)
    approve(service, lesson)
    with pytest.raises(ExperienceConflictError):
        service.publish_lesson(
            lesson.lesson_id, **SCOPE, expected_version=1, review_note="Reviewed the visible excerpt.",
        )


def test_long_answer_is_minimized_and_marked_incomplete(service):
    feedback = case(service, answer="x" * 7000)
    assert not feedback.source_complete
    assert feedback.answer.endswith("[Excerpt truncated]")
    assert len(feedback.answer) < 7000


@pytest.mark.parametrize("answer, expected", [
    ('{"ok": true}', "PASS"),
    (FENCE + 'json\n{"ok": true}\n' + FENCE, "FAIL"),
    ('{"value": NaN}', "FAIL"),
    ('{"value": 1, "value": 2}', "FAIL"),
])
def test_json_parser_only_diagnoses_original_answer_not_the_lesson(service, answer, expected):
    _, lesson = draft(service, answer=answer)
    checked = service.verify_lesson(
        lesson.lesson_id, **SCOPE, expected_version=1, mode="json",
    )
    assert checked.verification["case_verdict"] == expected
    assert checked.verification["verdict"] == "UNVERIFIED"
    with pytest.raises(ExperienceConflictError):
        service.publish_lesson(
            lesson.lesson_id, **SCOPE, expected_version=1, review_note="JSON parsed.",
        )


def test_json_does_not_grade_a_redacted_source(service):
    _, lesson = draft(service, answer='{"email":"person@example.org"}')
    checked = service.verify_lesson(lesson.lesson_id, **SCOPE, expected_version=1, mode="json")
    assert checked.verification["case_verdict"] == "UNVERIFIED"


@pytest.mark.parametrize("changes", [
    {"note": ""}, {"confirm_source": False}, {"confirm_scope": False},
])
def test_manual_pass_requires_reason_and_two_explicit_confirmations(service, changes):
    _, lesson = draft(service)
    review = dict(
        expected_version=1, mode="manual", verdict="PASS", note="Checked evidence and limitations.",
        confirm_source=True, confirm_scope=True,
    )
    review.update(changes)
    with pytest.raises(ExperienceValidationError):
        service.verify_lesson(lesson.lesson_id, **SCOPE, **review)


def test_approval_publication_and_editing_are_separate_versioned_actions(service):
    _, lesson = draft(service)
    checked = approve(service, lesson)
    assert checked.status == LessonStatus.DRAFT
    published = service.publish_lesson(
        lesson.lesson_id, **SCOPE, expected_version=1, review_note="Publish the scoped formatting lesson.",
    )
    assert published.status == LessonStatus.PUBLISHED
    edited = service.edit_lesson(
        lesson.lesson_id, **SCOPE, expected_version=1,
        content="Return raw JSON only when requested.", conditions=lesson.conditions,
        scenario=lesson.scenario,
    )
    assert edited.version == 2
    assert edited.status == LessonStatus.DRAFT
    assert edited.verification["verdict"] == "UNVERIFIED"
    with pytest.raises(ExperienceConflictError):
        service.publish_lesson(
            lesson.lesson_id, **SCOPE, expected_version=1, review_note="Stale approval.",
        )


def test_other_user_cannot_reflect_or_review_an_existing_id(service):
    feedback, lesson = draft(service)
    foreign = {**SCOPE, "subject_id": "user:bob"}
    llm = DraftLLM()
    with pytest.raises(ExperienceNotFoundError):
        service.reflect(feedback.feedback_id, **foreign, llm=llm)
    assert not llm.calls
    with pytest.raises(ExperienceNotFoundError):
        service.verify_lesson(lesson.lesson_id, **foreign, expected_version=1, mode="json")


def test_redaction_preserves_ordinary_json():
    assert redact_excerpt('{"ok": true}', 100) == ('{"ok": true}', True)


@pytest.mark.parametrize("raw", [None, "invalid"])
def test_factory_client_is_closed_on_success_and_failure(service, raw):
    class OwnedLLM(DraftLLM):
        closed = False

        def close(self):
            self.closed = True

    feedback = case(service)
    llm = OwnedLLM(raw)
    if raw:
        with pytest.raises(ExperienceValidationError):
            service.reflect(feedback.feedback_id, **SCOPE, llm_factory=lambda: llm)
    else:
        service.reflect(feedback.feedback_id, **SCOPE, llm_factory=lambda: llm)
    assert llm.closed


def test_cached_lesson_does_not_construct_a_model_client(service):
    feedback, lesson = draft(service)

    def forbidden():
        pytest.fail("A cached draft must not need a model client.")

    assert service.reflect(feedback.feedback_id, **SCOPE, llm_factory=forbidden).lesson_id == lesson.lesson_id


def test_caller_owned_model_is_not_closed(service):
    class SharedLLM(DraftLLM):
        def close(self):
            pytest.fail("The service does not own this model.")

    feedback = case(service)
    service.reflect(feedback.feedback_id, **SCOPE, llm=SharedLLM())


def test_provider_close_releases_the_underlying_sync_client():
    from agent import OpenAILLM

    class Client:
        closed = False

        def close(self):
            self.closed = True

    llm = object.__new__(OpenAILLM)
    llm._client = Client()
    llm.close()
    assert llm._client.closed


@pytest.fixture(params=["memory", "sqlite"])
def deleting_service(request, tmp_path):
    repository = (
        InMemoryExperienceRepository() if request.param == "memory"
        else SQLiteExperienceRepository(str(tmp_path / "service-delete.db"))
    )
    yield ExperienceService(repository)
    repository.close()


@pytest.mark.parametrize("status", [LessonStatus.DRAFT, LessonStatus.PUBLISHED, LessonStatus.RETIRED])
def test_deleting_a_lesson_allows_explicit_reflection_to_create_a_new_draft(deleting_service, status):
    service = deleting_service
    feedback, lesson = draft(service)
    if status is LessonStatus.PUBLISHED:
        approve(service, lesson)
        lesson = service.publish_lesson(
            lesson.lesson_id, **SCOPE, expected_version=1, review_note="Publish the scoped lesson.",
        )
    elif status is LessonStatus.RETIRED:
        lesson = service.retire_lesson(lesson.lesson_id, **SCOPE, expected_version=1)
    assert service.delete_lesson(lesson.lesson_id, **SCOPE, expected_version=lesson.version) is None
    assert service.repository.get_feedback(feedback.feedback_id, **SCOPE) == feedback
    model = DraftLLM()
    recreated = service.reflect(feedback.feedback_id, **SCOPE, llm=model)
    assert len(model.calls) == 1
    assert recreated.lesson_id != lesson.lesson_id
    assert recreated.version == 1
    assert recreated.status is LessonStatus.DRAFT
    assert recreated.verification["verdict"] == "UNVERIFIED"
    with pytest.raises(ExperienceNotFoundError):
        service.verify_lesson(lesson.lesson_id, **SCOPE, expected_version=lesson.version, mode="json")


def test_service_feedback_deletion_removes_all_derived_revisions(deleting_service):
    service = deleting_service
    feedback, first = draft(service)
    changed = case(service, reason="More precise feedback", expected_revision=1)
    second = service.reflect(feedback.feedback_id, **SCOPE, llm=DraftLLM())
    assert service.delete_feedback(feedback.feedback_id, **SCOPE, expected_revision=changed.revision) == sorted([
        first.lesson_id, second.lesson_id,
    ])
    assert service.repository.list_feedback(**SCOPE) == []
    assert service.repository.list_lessons(**SCOPE) == []


@pytest.mark.parametrize("replace_feedback", [False, True])
def test_feedback_deleted_during_reflection_cannot_commit_its_generated_lesson(deleting_service, replace_feedback):
    service = deleting_service
    feedback = case(service)
    replacements = []

    def delete_source():
        assert service.delete_feedback(feedback.feedback_id, **SCOPE, expected_revision=1) == []
        if replace_feedback:
            replacements.append(case(service))

    with pytest.raises(ExperienceNotFoundError):
        service.reflect(feedback.feedback_id, **SCOPE, llm=DraftLLM(hook=delete_source))
    assert service.repository.list_lessons(**SCOPE) == []
    replacement = replacements[0] if replacements else case(service)
    assert replacement.feedback_id != feedback.feedback_id
    recreated = service.reflect(replacement.feedback_id, **SCOPE, llm=DraftLLM())
    assert recreated.feedback_id == replacement.feedback_id
    assert recreated.status is LessonStatus.DRAFT


def test_service_delete_enforces_scope_and_revision(deleting_service):
    service = deleting_service
    feedback, lesson = draft(service)
    foreign = {**SCOPE, "subject_id": "user:bob"}
    with pytest.raises(ExperienceNotFoundError):
        service.delete_feedback(feedback.feedback_id, **foreign, expected_revision=1)
    with pytest.raises(ExperienceNotFoundError):
        service.delete_lesson(lesson.lesson_id, **foreign, expected_version=1)
    with pytest.raises(ExperienceConflictError):
        service.delete_feedback(feedback.feedback_id, **SCOPE, expected_revision=2)
    with pytest.raises(ExperienceConflictError):
        service.delete_lesson(lesson.lesson_id, **SCOPE, expected_version=2)
    assert service.repository.get_feedback(feedback.feedback_id, **SCOPE) == feedback
    assert service.repository.get_lesson(lesson.lesson_id, **SCOPE) == lesson
