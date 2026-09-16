"""Feedback edits cannot leave stale reviewed experience active."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier
from typing import Any, Dict

import pytest

from agent.experience import (
    ExperienceConflictError,
    ExperienceNotFoundError,
    ExperienceValidationError,
    FeedbackRecord,
    FeedbackVote,
    InMemoryExperienceRepository,
    LessonRecord,
    LessonStatus,
    SQLiteExperienceRepository,
)


SCOPE = {"namespace": "project", "subject_id": "alice"}


@pytest.fixture(params=["memory", "sqlite"])
def repository(request, tmp_path):
    repo = InMemoryExperienceRepository() if request.param == "memory" else SQLiteExperienceRepository(str(tmp_path / "experience.db"))
    yield repo
    repo.close()


def _feedback(**changes: Any) -> FeedbackRecord:
    values = dict(SCOPE, conversation_id="conversation", user_message_id="question", assistant_message_id="answer", vote=FeedbackVote.DOWN, reason="Incorrect format", correction="Return raw JSON.", task="Return JSON", answer="```json\n{}\n```", source_digest="digest", source_complete=True)
    values.update(changes)
    return FeedbackRecord(**values)


def _lesson(feedback: FeedbackRecord, **changes: Any) -> LessonRecord:
    values = dict(SCOPE, feedback_id=feedback.feedback_id, feedback_revision=feedback.revision, content="Return JSON without a Markdown fence.", conditions="Only when the user requests directly parseable JSON.", scenario="json_output", source_digest=feedback.source_digest)
    values.update(changes)
    return LessonRecord(**values)


def _report(lesson: LessonRecord, **changes: Any) -> Dict[str, Any]:
    values = {"verdict": "PASS", "lesson_version": lesson.version, "feedback_revision": lesson.feedback_revision, "source_digest": lesson.source_digest, "method": "manual", "checks": [{"name": "Evidence and scope reviewed", "verdict": "PASS", "required": True}]}
    values.update(changes)
    return values


def _verified(repository, **feedback_changes: Any):
    feedback = repository.record_feedback(_feedback(**feedback_changes), expected_revision=0)
    lesson = repository.create_lesson(_lesson(feedback))
    lesson = repository.set_verification(lesson.lesson_id, **SCOPE, expected_version=lesson.version, report=_report(lesson))
    return feedback, lesson


def _publish(repository, lesson: LessonRecord):
    return repository.publish_lesson(lesson.lesson_id, **SCOPE, expected_version=lesson.version, review_note="Checked against the requested format.", reviewed_by="alice")


def test_model_roundtrip_preserves_enums_and_ignores_future_fields():
    feedback = _feedback()
    restored = FeedbackRecord.from_dict(dict(feedback.to_dict(), future_field=True))
    assert restored == feedback
    assert restored.vote is FeedbackVote.DOWN
    lesson = _lesson(feedback)
    restored_lesson = LessonRecord.from_dict(dict(lesson.to_dict(), future_field=True))
    assert restored_lesson == lesson
    assert restored_lesson.status is LessonStatus.DRAFT
    restored_lesson.verification["verdict"] = "PASS"
    assert lesson.verification["verdict"] == "UNVERIFIED"


def test_repeated_feedback_is_one_record_and_does_not_invalidate_review(repository):
    feedback, lesson = _verified(repository)
    _publish(repository, lesson)
    retry = repository.record_feedback(_feedback(), expected_revision=0)
    assert retry.feedback_id == feedback.feedback_id
    assert retry.revision == 1
    assert len(repository.list_feedback(**SCOPE)) == 1
    assert repository.get_lesson(lesson.lesson_id, **SCOPE).status is LessonStatus.PUBLISHED


def test_feedback_updates_preserve_source_snapshot_and_increment_revision(repository):
    feedback = repository.record_feedback(_feedback())
    changed = replace(feedback, reason="Updated explanation", task="Untrusted replacement", answer="Changed answer")
    updated = repository.record_feedback(changed, expected_revision=1)
    assert updated.revision == 2
    assert updated.reason == "Updated explanation"
    assert updated.task == feedback.task
    assert updated.answer == feedback.answer
    assert updated.created_at == feedback.created_at
    with pytest.raises(ExperienceConflictError):
        repository.record_feedback(replace(feedback, vote=FeedbackVote.UP), expected_revision=1)


def test_mutating_returned_objects_cannot_change_stored_state(repository):
    feedback = repository.record_feedback(_feedback())
    feedback.reason = "not saved"
    assert repository.get_feedback(feedback.feedback_id, **SCOPE).reason != "not saved"
    lesson = repository.create_lesson(_lesson(feedback))
    lesson.verification["verdict"] = "PASS"
    assert repository.get_lesson(lesson.lesson_id, **SCOPE).verification["verdict"] == "UNVERIFIED"


def test_one_lesson_per_feedback_revision_is_idempotent(repository):
    feedback = repository.record_feedback(_feedback())
    assert repository.get_lesson_for_feedback(feedback.feedback_id, 1, **SCOPE) is None
    first = repository.create_lesson(_lesson(feedback))
    second = repository.create_lesson(_lesson(feedback, content="Do not overwrite an existing draft."))
    assert first == second
    assert len(repository.list_lessons(**SCOPE)) == 1
    assert repository.get_lesson_for_feedback(feedback.feedback_id, 1, **SCOPE) == first
    assert repository.get_lesson_for_feedback(feedback.feedback_id, 2, **SCOPE) is None
    assert repository.get_lesson_for_feedback(feedback.feedback_id, 1, namespace="other", subject_id="alice") is None


def test_create_always_starts_unverified_and_unpublished(repository):
    feedback = repository.record_feedback(_feedback())
    draft = repository.create_lesson(_lesson(feedback, status=LessonStatus.PUBLISHED, version=99, verification={"verdict": "PASS"}, reviewed_by="attacker", review_note="fake"))
    assert draft.status is LessonStatus.DRAFT
    assert draft.version == 1
    assert draft.verification["verdict"] == "UNVERIFIED"
    assert draft.reviewed_by == ""
    with pytest.raises(ExperienceConflictError):
        _publish(repository, draft)


@pytest.mark.parametrize("changed_scope", [{"namespace": "other", "subject_id": "alice"}, {"namespace": "project", "subject_id": "bob"}])
def test_foreign_scope_records_are_not_found(repository, changed_scope):
    feedback, lesson = _verified(repository)
    with pytest.raises(ExperienceNotFoundError):
        repository.get_feedback(feedback.feedback_id, **changed_scope)
    with pytest.raises(ExperienceNotFoundError):
        repository.get_lesson(lesson.lesson_id, **changed_scope)
    with pytest.raises(ExperienceNotFoundError):
        repository.publish_lesson(lesson.lesson_id, **changed_scope, expected_version=1, review_note="Reviewed", reviewed_by="bob")
    with pytest.raises(ExperienceNotFoundError):
        repository.create_lesson(replace(lesson, **changed_scope))
    assert repository.list_feedback(**changed_scope) == []
    assert repository.list_lessons(**changed_scope) == []


def test_feedback_identity_is_scoped_and_cannot_be_reassigned(repository):
    first = repository.record_feedback(_feedback())
    second = repository.record_feedback(_feedback(subject_id="bob"))
    assert first.feedback_id != second.feedback_id
    with pytest.raises(ExperienceConflictError):
        repository.record_feedback(replace(first, conversation_id="other"))


@pytest.mark.parametrize("change", [{"vote": FeedbackVote.WITHDRAWN}, {"vote": FeedbackVote.UP}, {"reason": "Wrong root cause"}, {"correction": "Different correction"}])
def test_changed_feedback_atomically_retires_lessons_and_rejects_stale_work(repository, change):
    feedback, lesson = _verified(repository)
    _publish(repository, lesson)
    updated = repository.record_feedback(replace(feedback, **change), expected_revision=1)
    assert updated.revision == 2
    retired = repository.get_lesson(lesson.lesson_id, **SCOPE)
    assert retired.status is LessonStatus.RETIRED
    assert repository.list_lessons(**SCOPE, status=LessonStatus.PUBLISHED) == []
    with pytest.raises(ExperienceConflictError):
        _publish(repository, lesson)
    with pytest.raises(ExperienceConflictError):
        repository.set_verification(lesson.lesson_id, **SCOPE, expected_version=lesson.version, report=_report(lesson))
    with pytest.raises(ExperienceConflictError):
        repository.update_lesson(lesson.lesson_id, **SCOPE, expected_version=retired.version, content="Stale content", conditions="Any task", scenario="general")
    with pytest.raises(ExperienceConflictError):
        repository.create_lesson(_lesson(feedback))
    if updated.vote is FeedbackVote.WITHDRAWN:
        with pytest.raises(ExperienceConflictError):
            repository.create_lesson(_lesson(updated))
    else:
        assert repository.create_lesson(_lesson(updated)).feedback_revision == 2


def test_editing_a_published_lesson_resets_review_and_old_report_cannot_publish(repository):
    feedback, lesson = _verified(repository)
    _publish(repository, lesson)
    edited = repository.update_lesson(lesson.lesson_id, **SCOPE, expected_version=1, content="Check schema too.", conditions=lesson.conditions, scenario=lesson.scenario)
    assert edited.version == 2
    assert edited.status is LessonStatus.DRAFT
    assert edited.verification["verdict"] == "UNVERIFIED"
    assert edited.reviewed_by == edited.review_note == ""
    with pytest.raises(ExperienceConflictError):
        repository.set_verification(edited.lesson_id, **SCOPE, expected_version=2, report=_report(lesson))
    with pytest.raises(ExperienceConflictError):
        _publish(repository, edited)
    repository.set_verification(edited.lesson_id, **SCOPE, expected_version=2, report=_report(edited))
    assert _publish(repository, edited).status is LessonStatus.PUBLISHED


@pytest.mark.parametrize("report_change", [
    {"checks": []},
    {"verdict": "UNVERIFIED"},
    {"verdict": "FAIL"},
    {"checks": [{"name": "Only optional", "required": False, "verdict": "PASS"}]},
    {"checks": [{"name": "Counterexample", "required": True, "verdict": "FAIL"}]},
    {"checks": [{"name": "Missing evidence", "required": True, "verdict": "UNVERIFIED"}]},
])
def test_publication_requires_nonempty_passing_required_checks(repository, report_change):
    feedback, lesson = _verified(repository)
    repository.set_verification(lesson.lesson_id, **SCOPE, expected_version=1, report=_report(lesson, **report_change))
    with pytest.raises(ExperienceConflictError):
        _publish(repository, lesson)


def test_incomplete_source_cannot_be_published(repository):
    feedback, lesson = _verified(repository, source_complete=False)
    with pytest.raises(ExperienceConflictError):
        _publish(repository, lesson)


def test_stale_source_digest_and_verification_revision_are_rejected(repository):
    feedback = repository.record_feedback(_feedback())
    with pytest.raises(ExperienceConflictError):
        repository.create_lesson(_lesson(feedback, source_digest="other-digest"))
    lesson = repository.create_lesson(_lesson(feedback))
    with pytest.raises(ExperienceConflictError):
        repository.set_verification(lesson.lesson_id, **SCOPE, expected_version=1, report=_report(lesson, feedback_revision=2))
    with pytest.raises(ExperienceConflictError):
        repository.set_verification(lesson.lesson_id, **SCOPE, expected_version=1, report=_report(lesson, source_digest="other-digest"))


def test_published_verification_is_immutable_until_content_edit(repository):
    feedback, lesson = _verified(repository)
    published = _publish(repository, lesson)
    with pytest.raises(ExperienceConflictError):
        repository.set_verification(lesson.lesson_id, **SCOPE, expected_version=published.version, report=_report(published, verdict="FAIL"))


def test_retired_lesson_cannot_be_resurrected(repository):
    feedback, lesson = _verified(repository)
    retired = repository.retire_lesson(lesson.lesson_id, **SCOPE, expected_version=lesson.version)
    with pytest.raises(ExperienceConflictError):
        _publish(repository, retired)
    with pytest.raises(ExperienceConflictError):
        repository.update_lesson(retired.lesson_id, **SCOPE, expected_version=retired.version, content=retired.content, conditions=retired.conditions, scenario=retired.scenario)
    assert repository.create_lesson(_lesson(feedback)).status is LessonStatus.RETIRED


@pytest.mark.parametrize("field,length", [("content", 4001), ("conditions", 2001), ("scenario", 81)])
def test_lesson_size_limits_are_enforced(repository, field, length):
    feedback = repository.record_feedback(_feedback())
    with pytest.raises(ExperienceValidationError):
        repository.create_lesson(_lesson(feedback, **{field: "x" * length}))


@pytest.mark.parametrize("field", ["reason", "correction"])
def test_feedback_note_size_limits_are_enforced(repository, field):
    with pytest.raises(ExperienceValidationError):
        repository.record_feedback(_feedback(**{field: "x" * 2001}))


def test_review_notes_and_listing_limits_are_bounded(repository):
    feedback, lesson = _verified(repository)
    for note in ("", "x" * 2001):
        with pytest.raises(ExperienceValidationError):
            repository.publish_lesson(lesson.lesson_id, **SCOPE, expected_version=1, review_note=note, reviewed_by="alice")
    for limit in (0, 501, True):
        with pytest.raises(ExperienceValidationError):
            repository.list_feedback(**SCOPE, limit=limit)
        with pytest.raises(ExperienceValidationError):
            repository.list_lessons(**SCOPE, limit=limit)


def test_sqlite_restart_preserves_feedback_and_verification(tmp_path):
    path = str(tmp_path / "restart.db")
    repository = SQLiteExperienceRepository(path)
    feedback, lesson = _verified(repository)
    published = _publish(repository, lesson)
    repository.close()
    restored = SQLiteExperienceRepository(path)
    try:
        assert restored.get_feedback(feedback.feedback_id, **SCOPE) == feedback
        assert restored.get_lesson(lesson.lesson_id, **SCOPE) == published
    finally:
        restored.close()


def test_two_sqlite_instances_cannot_publish_after_concurrent_withdrawal(tmp_path):
    path = str(tmp_path / "race.db")
    first, second = SQLiteExperienceRepository(path), SQLiteExperienceRepository(path)
    try:
        feedback, lesson = _verified(first)
        barrier = Barrier(2)

        def publish():
            barrier.wait()
            try:
                _publish(first, lesson)
            except ExperienceConflictError:
                pass

        def withdraw():
            barrier.wait()
            second.record_feedback(replace(feedback, vote=FeedbackVote.WITHDRAWN), expected_revision=1)

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(publish), executor.submit(withdraw)]
            for future in futures:
                future.result(timeout=15)
        assert first.get_feedback(feedback.feedback_id, **SCOPE).vote is FeedbackVote.WITHDRAWN
        assert second.get_lesson(lesson.lesson_id, **SCOPE).status is LessonStatus.RETIRED
    finally:
        first.close()
        second.close()


def test_two_sqlite_instances_cannot_lose_a_concurrent_lesson_edit(tmp_path):
    path = str(tmp_path / "edit-race.db")
    first, second = SQLiteExperienceRepository(path), SQLiteExperienceRepository(path)
    try:
        feedback, lesson = _verified(first)
        barrier = Barrier(2)

        def edit(repository, content):
            barrier.wait()
            try:
                return repository.update_lesson(lesson.lesson_id, **SCOPE, expected_version=1, content=content, conditions=lesson.conditions, scenario=lesson.scenario)
            except ExperienceConflictError:
                return None

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(edit, first, "First edit"), executor.submit(edit, second, "Second edit")]
            results = [future.result(timeout=15) for future in futures]
        assert sum(result is not None for result in results) == 1
        current = first.get_lesson(lesson.lesson_id, **SCOPE)
        assert current.version == 2
        assert current.verification["verdict"] == "UNVERIFIED"
    finally:
        first.close()
        second.close()


def test_two_sqlite_instances_share_feedback_and_lesson_idempotency(tmp_path):
    path = str(tmp_path / "idempotency.db")
    first, second = SQLiteExperienceRepository(path), SQLiteExperienceRepository(path)
    try:
        barrier = Barrier(2)

        def create(repository):
            barrier.wait()
            feedback = repository.record_feedback(_feedback(), expected_revision=0)
            return repository.create_lesson(_lesson(feedback))

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(create, first), executor.submit(create, second)]
            lessons = [future.result(timeout=15) for future in futures]
        assert lessons[0].lesson_id == lessons[1].lesson_id
        assert len(first.list_feedback(**SCOPE)) == 1
        assert len(first.list_lessons(**SCOPE)) == 1
    finally:
        first.close()
        second.close()
