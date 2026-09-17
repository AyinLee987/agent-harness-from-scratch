"""Make feedback changes and lesson publication atomic at the storage boundary."""

from __future__ import annotations

import copy
import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Protocol, Tuple

from .models import (
    ExperienceConflictError,
    ExperienceNotFoundError,
    ExperienceValidationError,
    FeedbackRecord,
    FeedbackVote,
    LessonRecord,
    LessonStatus,
    VerificationVerdict,
    unverified_report,
    utc_timestamp,
)
from .outcomes import is_limit_stop


class ExperienceRepository(Protocol):
    def record_feedback(self, record: FeedbackRecord, *, expected_revision: Optional[int] = None) -> FeedbackRecord: ...

    def get_feedback(self, feedback_id: str, *, namespace: str, subject_id: str) -> FeedbackRecord: ...

    def list_feedback(self, *, namespace: str, subject_id: str, conversation_id: Optional[str] = None, limit: int = 100) -> List[FeedbackRecord]: ...

    def delete_feedback(
        self, feedback_id: str, *, namespace: str, subject_id: str, expected_revision: int,
    ) -> List[str]: ...

    def create_lesson(self, record: LessonRecord) -> LessonRecord: ...

    def get_lesson(self, lesson_id: str, *, namespace: str, subject_id: str) -> LessonRecord: ...

    def get_lesson_for_feedback(self, feedback_id: str, feedback_revision: int, *, namespace: str, subject_id: str) -> Optional[LessonRecord]: ...

    def list_lessons(self, *, namespace: str, subject_id: str, status: Optional[LessonStatus] = None, limit: int = 100) -> List[LessonRecord]: ...

    def update_lesson(self, lesson_id: str, *, namespace: str, subject_id: str, expected_version: int, content: str, conditions: str, scenario: str) -> LessonRecord: ...

    def set_verification(self, lesson_id: str, *, namespace: str, subject_id: str, expected_version: int, report: Dict[str, Any]) -> LessonRecord: ...

    def publish_lesson(self, lesson_id: str, *, namespace: str, subject_id: str, expected_version: int, review_note: str, reviewed_by: str) -> LessonRecord: ...

    def retire_lesson(self, lesson_id: str, *, namespace: str, subject_id: str, expected_version: int) -> LessonRecord: ...

    def delete_lesson(
        self, lesson_id: str, *, namespace: str, subject_id: str, expected_version: int,
    ) -> None: ...

    def close(self) -> None: ...


def _text(value: str, name: str, maximum: int, *, required: bool = False) -> None:
    if not isinstance(value, str) or len(value) > maximum or (required and not value.strip()):
        raise ExperienceValidationError(f"{name} must be {'nonempty ' if required else ''}text of at most {maximum} characters.")


def _scope(namespace: str, subject_id: str) -> None:
    _text(namespace, "namespace", 256, required=True)
    _text(subject_id, "subject_id", 256, required=True)


def _positive_version(value: int, name: str) -> None:
    if type(value) is not int or value < 1:
        raise ExperienceValidationError(f"{name} must be a positive integer.")


def _limit(value: int) -> int:
    if type(value) is not int or not 1 <= value <= 500:
        raise ExperienceValidationError("limit must be between 1 and 500.")
    return value


def _validate_feedback(record: FeedbackRecord) -> None:
    _scope(record.namespace, record.subject_id)
    for name in ("feedback_id", "conversation_id", "user_message_id", "assistant_message_id", "source_digest"):
        _text(getattr(record, name), name, 256, required=True)
    _text(record.reason, "reason", 2000)
    _text(record.correction, "correction", 2000)
    _text(record.task, "task", 100000)
    _text(record.answer, "answer", 100000)
    if type(record.source_complete) is not bool:
        raise ExperienceValidationError("source_complete must be a boolean.")
    _text(record.stop_reason, "stop_reason", 2000, required=True)
    if record.stop_reason != "finished":
        if not is_limit_stop(record.stop_reason) or record.source_complete:
            raise ExperienceValidationError("Limit feedback must retain its incomplete execution status.")
    try:
        record.vote = FeedbackVote(record.vote)
    except (TypeError, ValueError) as exc:
        raise ExperienceValidationError("Invalid feedback vote.") from exc


def _validate_lesson(record: LessonRecord) -> None:
    _scope(record.namespace, record.subject_id)
    for name in ("lesson_id", "feedback_id", "source_digest"):
        _text(getattr(record, name), name, 256, required=True)
    _positive_version(record.feedback_revision, "feedback_revision")
    _text(record.content, "content", 4000, required=True)
    _text(record.conditions, "conditions", 2000, required=True)
    _text(record.scenario, "scenario", 80, required=True)


def _feedback_change(existing: Optional[FeedbackRecord], incoming: FeedbackRecord, expected_revision: Optional[int]) -> Tuple[FeedbackRecord, bool]:
    record = copy.deepcopy(incoming)
    _validate_feedback(record)
    if expected_revision is not None and (type(expected_revision) is not int or expected_revision < 0):
        raise ExperienceValidationError("expected_revision must be a nonnegative integer.")
    if existing is None:
        if expected_revision not in (None, 0):
            raise ExperienceConflictError("Feedback no longer matches the expected revision.")
        record.revision = 1
        record.created_at = record.updated_at = utc_timestamp()
        return record, True
    if (existing.conversation_id, existing.user_message_id) != (record.conversation_id, record.user_message_id):
        raise ExperienceConflictError("Feedback cannot be reassigned to another message.")
    if (existing.vote, existing.reason, existing.correction) == (record.vote, record.reason, record.correction):
        return copy.deepcopy(existing), False
    if expected_revision is not None and existing.revision != expected_revision:
        raise ExperienceConflictError("Feedback changed; reload before editing it.")
    updated = copy.deepcopy(existing)
    updated.vote, updated.reason, updated.correction = record.vote, record.reason, record.correction
    updated.revision += 1
    updated.updated_at = utc_timestamp()
    return updated, True


def _source(lesson: LessonRecord, feedback: FeedbackRecord) -> None:
    if feedback.vote == FeedbackVote.WITHDRAWN:
        raise ExperienceConflictError("The source feedback was withdrawn.")
    if (lesson.namespace, lesson.subject_id, lesson.feedback_id, lesson.feedback_revision, lesson.source_digest) != (
        feedback.namespace, feedback.subject_id, feedback.feedback_id, feedback.revision, feedback.source_digest
    ):
        raise ExperienceConflictError("The lesson's source feedback changed; create a new draft.")


def _new_lesson(record: LessonRecord, feedback: FeedbackRecord) -> LessonRecord:
    draft = copy.deepcopy(record)
    _validate_lesson(draft)
    _source(draft, feedback)
    draft.version = 1
    draft.status = LessonStatus.DRAFT
    draft.verification = unverified_report()
    draft.review_note = draft.reviewed_by = ""
    draft.created_at = draft.updated_at = utc_timestamp()
    return draft


def _current(lesson: LessonRecord, feedback: FeedbackRecord, expected_version: int) -> None:
    _positive_version(expected_version, "expected_version")
    if lesson.version != expected_version:
        raise ExperienceConflictError("The lesson changed; reload before reviewing it.")
    if lesson.status == LessonStatus.RETIRED:
        raise ExperienceConflictError("Retired lessons cannot be reactivated.")
    _source(lesson, feedback)


def _edit(lesson: LessonRecord, feedback: FeedbackRecord, expected_version: int, content: str, conditions: str, scenario: str) -> LessonRecord:
    _current(lesson, feedback, expected_version)
    updated = copy.deepcopy(lesson)
    updated.content, updated.conditions, updated.scenario = content, conditions, scenario
    _validate_lesson(updated)
    updated.version += 1
    updated.status = LessonStatus.DRAFT
    updated.verification = unverified_report()
    updated.review_note = updated.reviewed_by = ""
    updated.updated_at = utc_timestamp()
    return updated


def _verification(lesson: LessonRecord, feedback: FeedbackRecord, expected_version: int, report: Dict[str, Any]) -> LessonRecord:
    _current(lesson, feedback, expected_version)
    if lesson.status != LessonStatus.DRAFT:
        raise ExperienceConflictError("Only draft lessons can be verified.")
    if not isinstance(report, dict):
        raise ExperienceValidationError("A verification report must be an object.")
    report = copy.deepcopy(report)
    if type(report.get("lesson_version")) is not int or report["lesson_version"] != lesson.version:
        raise ExperienceConflictError("Verification does not match the lesson version.")
    if type(report.get("feedback_revision")) is not int or report["feedback_revision"] != feedback.revision:
        raise ExperienceConflictError("Verification does not match the feedback revision.")
    if report.get("source_digest") != feedback.source_digest:
        raise ExperienceConflictError("Verification does not match the source evidence.")
    try:
        report["verdict"] = VerificationVerdict(report.get("verdict")).value
    except (TypeError, ValueError) as exc:
        raise ExperienceValidationError("Invalid verification verdict.") from exc
    _text(report.get("method"), "verification method", 80, required=True)
    checks = report.get("checks")
    if not isinstance(checks, list) or len(checks) > 50:
        raise ExperienceValidationError("Verification checks must be a list of at most 50 items.")
    for check in checks:
        if not isinstance(check, dict) or type(check.get("required")) is not bool:
            raise ExperienceValidationError("Each check must declare whether it is required.")
        _text(check.get("name"), "check name", 200, required=True)
        try:
            check["verdict"] = VerificationVerdict(check.get("verdict")).value
        except (TypeError, ValueError) as exc:
            raise ExperienceValidationError("Invalid check verdict.") from exc
    try:
        serialized = json.dumps(report, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ExperienceValidationError("Verification must contain JSON-compatible values.") from exc
    if len(serialized) > 32000:
        raise ExperienceValidationError("Verification report is too large.")
    updated = copy.deepcopy(lesson)
    updated.verification = report
    updated.updated_at = utc_timestamp()
    return updated


def _publish(lesson: LessonRecord, feedback: FeedbackRecord, expected_version: int, review_note: str, reviewed_by: str) -> LessonRecord:
    _current(lesson, feedback, expected_version)
    _text(review_note, "review_note", 2000, required=True)
    _text(reviewed_by, "reviewed_by", 256, required=True)
    report = lesson.verification
    checks = report.get("checks", [])
    required = [item for item in checks if item.get("required") is True]
    if (not feedback.source_complete or feedback.stop_reason != "finished"
            or report.get("verdict") != VerificationVerdict.PASS.value
            or report.get("lesson_version") != lesson.version
            or report.get("feedback_revision") != feedback.revision
            or report.get("source_digest") != feedback.source_digest
            or not required or any(item.get("verdict") != VerificationVerdict.PASS.value for item in required)):
        raise ExperienceConflictError("Publication requires complete source evidence and bound, passing required checks.")
    if lesson.status == LessonStatus.PUBLISHED:
        return copy.deepcopy(lesson)
    updated = copy.deepcopy(lesson)
    updated.status = LessonStatus.PUBLISHED
    updated.review_note, updated.reviewed_by = review_note, reviewed_by
    updated.updated_at = utc_timestamp()
    return updated


def _retire(lesson: LessonRecord, expected_version: int) -> LessonRecord:
    _positive_version(expected_version, "expected_version")
    if lesson.version != expected_version:
        raise ExperienceConflictError("The lesson changed; reload before retiring it.")
    updated = copy.deepcopy(lesson)
    if updated.status != LessonStatus.RETIRED:
        updated.status = LessonStatus.RETIRED
        updated.version += 1
        updated.updated_at = utc_timestamp()
    return updated


class InMemoryExperienceRepository:
    def __init__(self) -> None:
        self._feedback: Dict[str, FeedbackRecord] = {}
        self._lessons: Dict[str, LessonRecord] = {}
        self._lock = threading.RLock()

    def record_feedback(self, record: FeedbackRecord, *, expected_revision: Optional[int] = None) -> FeedbackRecord:
        with self._lock:
            existing = next((item for item in self._feedback.values() if (item.namespace, item.subject_id, item.assistant_message_id) == (record.namespace, record.subject_id, record.assistant_message_id)), None)
            updated, changed = _feedback_change(existing, record, expected_revision)
            if existing is None and updated.feedback_id in self._feedback:
                raise ExperienceConflictError("Feedback ID already exists.")
            if changed:
                self._feedback[updated.feedback_id] = updated
                for lesson_id, lesson in list(self._lessons.items()):
                    if (lesson.namespace, lesson.subject_id, lesson.feedback_id) == (updated.namespace, updated.subject_id, updated.feedback_id):
                        self._lessons[lesson_id] = _retire(lesson, lesson.version)
            return copy.deepcopy(updated)

    def get_feedback(self, feedback_id: str, *, namespace: str, subject_id: str) -> FeedbackRecord:
        _scope(namespace, subject_id)
        with self._lock:
            item = self._feedback.get(feedback_id)
            if item is None or (item.namespace, item.subject_id) != (namespace, subject_id):
                raise ExperienceNotFoundError("Feedback not found.")
            return copy.deepcopy(item)

    def list_feedback(self, *, namespace: str, subject_id: str, conversation_id: Optional[str] = None, limit: int = 100) -> List[FeedbackRecord]:
        _scope(namespace, subject_id)
        _limit(limit)
        with self._lock:
            rows = [item for item in self._feedback.values() if (item.namespace, item.subject_id) == (namespace, subject_id) and (conversation_id is None or item.conversation_id == conversation_id)]
            return copy.deepcopy(sorted(rows, key=lambda item: (item.updated_at, item.feedback_id), reverse=True)[:limit])

    def create_lesson(self, record: LessonRecord) -> LessonRecord:
        with self._lock:
            feedback = self.get_feedback(record.feedback_id, namespace=record.namespace, subject_id=record.subject_id)
            draft = _new_lesson(record, feedback)
            existing = next((item for item in self._lessons.values() if (item.namespace, item.subject_id, item.feedback_id, item.feedback_revision) == (draft.namespace, draft.subject_id, draft.feedback_id, draft.feedback_revision)), None)
            if existing is not None:
                return copy.deepcopy(existing)
            if draft.lesson_id in self._lessons:
                raise ExperienceConflictError("Lesson ID already exists.")
            self._lessons[draft.lesson_id] = draft
            return copy.deepcopy(draft)

    def delete_feedback(
        self, feedback_id: str, *, namespace: str, subject_id: str, expected_revision: int,
    ) -> List[str]:
        with self._lock:
            feedback = self.get_feedback(feedback_id, namespace=namespace, subject_id=subject_id)
            _positive_version(expected_revision, "expected_revision")
            if feedback.revision != expected_revision:
                raise ExperienceConflictError("Feedback changed; reload before deleting it.")
            lesson_ids = sorted(
                lesson.lesson_id for lesson in self._lessons.values()
                if (lesson.namespace, lesson.subject_id, lesson.feedback_id)
                == (namespace, subject_id, feedback_id)
            )
            for lesson_id in lesson_ids:
                del self._lessons[lesson_id]
            del self._feedback[feedback_id]
            return lesson_ids

    def get_lesson(self, lesson_id: str, *, namespace: str, subject_id: str) -> LessonRecord:
        _scope(namespace, subject_id)
        with self._lock:
            item = self._lessons.get(lesson_id)
            if item is None or (item.namespace, item.subject_id) != (namespace, subject_id):
                raise ExperienceNotFoundError("Lesson not found.")
            return copy.deepcopy(item)

    def get_lesson_for_feedback(self, feedback_id: str, feedback_revision: int, *, namespace: str, subject_id: str) -> Optional[LessonRecord]:
        _scope(namespace, subject_id)
        _positive_version(feedback_revision, "feedback_revision")
        with self._lock:
            for item in self._lessons.values():
                if (item.namespace, item.subject_id, item.feedback_id, item.feedback_revision) == (namespace, subject_id, feedback_id, feedback_revision):
                    return copy.deepcopy(item)
            return None

    def list_lessons(self, *, namespace: str, subject_id: str, status: Optional[LessonStatus] = None, limit: int = 100) -> List[LessonRecord]:
        _scope(namespace, subject_id)
        _limit(limit)
        if status is not None:
            status = LessonStatus(status)
        with self._lock:
            rows = [item for item in self._lessons.values() if (item.namespace, item.subject_id) == (namespace, subject_id) and (status is None or item.status == status)]
            return copy.deepcopy(sorted(rows, key=lambda item: (item.updated_at, item.lesson_id), reverse=True)[:limit])

    def update_lesson(self, lesson_id: str, *, namespace: str, subject_id: str, expected_version: int, content: str, conditions: str, scenario: str) -> LessonRecord:
        with self._lock:
            lesson, feedback = self._pair(lesson_id, namespace, subject_id)
            updated = _edit(lesson, feedback, expected_version, content, conditions, scenario)
            self._lessons[lesson_id] = updated
            return copy.deepcopy(updated)

    def set_verification(self, lesson_id: str, *, namespace: str, subject_id: str, expected_version: int, report: Dict[str, Any]) -> LessonRecord:
        with self._lock:
            lesson, feedback = self._pair(lesson_id, namespace, subject_id)
            updated = _verification(lesson, feedback, expected_version, report)
            self._lessons[lesson_id] = updated
            return copy.deepcopy(updated)

    def publish_lesson(self, lesson_id: str, *, namespace: str, subject_id: str, expected_version: int, review_note: str, reviewed_by: str) -> LessonRecord:
        with self._lock:
            lesson, feedback = self._pair(lesson_id, namespace, subject_id)
            updated = _publish(lesson, feedback, expected_version, review_note, reviewed_by)
            self._lessons[lesson_id] = updated
            return copy.deepcopy(updated)

    def retire_lesson(self, lesson_id: str, *, namespace: str, subject_id: str, expected_version: int) -> LessonRecord:
        with self._lock:
            lesson = self.get_lesson(lesson_id, namespace=namespace, subject_id=subject_id)
            updated = _retire(lesson, expected_version)
            self._lessons[lesson_id] = updated
            return copy.deepcopy(updated)

    def _pair(self, lesson_id: str, namespace: str, subject_id: str) -> Tuple[LessonRecord, FeedbackRecord]:
        lesson = self.get_lesson(lesson_id, namespace=namespace, subject_id=subject_id)
        return lesson, self.get_feedback(lesson.feedback_id, namespace=namespace, subject_id=subject_id)

    def delete_lesson(
        self, lesson_id: str, *, namespace: str, subject_id: str, expected_version: int,
    ) -> None:
        with self._lock:
            lesson = self.get_lesson(lesson_id, namespace=namespace, subject_id=subject_id)
            _positive_version(expected_version, "expected_version")
            if lesson.version != expected_version:
                raise ExperienceConflictError("The lesson changed; reload before deleting it.")
            del self._lessons[lesson_id]

    def close(self) -> None:
        pass


class SQLiteExperienceRepository:
    def __init__(self, path: str) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(str(path), timeout=10.0, check_same_thread=False, isolation_level=None)
        with self._lock:
            self._connection.executescript("""
                CREATE TABLE IF NOT EXISTS experience_feedback (
                    feedback_id TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL,
                    subject_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    assistant_message_id TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    updated_at TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    UNIQUE(namespace, subject_id, assistant_message_id)
                );
                CREATE INDEX IF NOT EXISTS experience_feedback_scope
                    ON experience_feedback(namespace, subject_id, updated_at DESC);
                CREATE TABLE IF NOT EXISTS experience_lessons (
                    lesson_id TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL,
                    subject_id TEXT NOT NULL,
                    feedback_id TEXT NOT NULL,
                    feedback_revision INTEGER NOT NULL,
                    version INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    UNIQUE(namespace, subject_id, feedback_id, feedback_revision)
                );
                CREATE INDEX IF NOT EXISTS experience_lessons_scope
                    ON experience_lessons(namespace, subject_id, status, updated_at DESC);
            """)

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        with self._lock:
            # Acquire the write reservation before reading; other repository instances
            # cannot change a source revision between its check and publication.
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                yield
                self._connection.commit()
            except BaseException:
                self._connection.rollback()
                raise

    def record_feedback(self, record: FeedbackRecord, *, expected_revision: Optional[int] = None) -> FeedbackRecord:
        with self._transaction():
            row = self._connection.execute("SELECT payload FROM experience_feedback WHERE namespace=? AND subject_id=? AND assistant_message_id=?", (record.namespace, record.subject_id, record.assistant_message_id)).fetchone()
            existing = FeedbackRecord.from_dict(json.loads(row[0])) if row else None
            updated, changed = _feedback_change(existing, record, expected_revision)
            if changed:
                if existing is None:
                    try:
                        self._connection.execute("INSERT INTO experience_feedback VALUES (?,?,?,?,?,?,?,?)", (updated.feedback_id, updated.namespace, updated.subject_id, updated.conversation_id, updated.assistant_message_id, updated.revision, updated.updated_at, json.dumps(updated.to_dict(), ensure_ascii=False)))
                    except sqlite3.IntegrityError as exc:
                        raise ExperienceConflictError("Feedback ID already exists.") from exc
                else:
                    self._connection.execute("UPDATE experience_feedback SET revision=?, updated_at=?, payload=? WHERE feedback_id=?", (updated.revision, updated.updated_at, json.dumps(updated.to_dict(), ensure_ascii=False), updated.feedback_id))
                rows = self._connection.execute("SELECT payload FROM experience_lessons WHERE namespace=? AND subject_id=? AND feedback_id=? AND status<>?", (updated.namespace, updated.subject_id, updated.feedback_id, LessonStatus.RETIRED.value)).fetchall()
                for row in rows:
                    lesson = LessonRecord.from_dict(json.loads(row[0]))
                    self._save_lesson(_retire(lesson, lesson.version))
            return updated

    def get_feedback(self, feedback_id: str, *, namespace: str, subject_id: str) -> FeedbackRecord:
        _scope(namespace, subject_id)
        with self._lock:
            row = self._connection.execute("SELECT payload FROM experience_feedback WHERE feedback_id=? AND namespace=? AND subject_id=?", (feedback_id, namespace, subject_id)).fetchone()
            if row is None:
                raise ExperienceNotFoundError("Feedback not found.")
            return FeedbackRecord.from_dict(json.loads(row[0]))

    def list_feedback(self, *, namespace: str, subject_id: str, conversation_id: Optional[str] = None, limit: int = 100) -> List[FeedbackRecord]:
        _scope(namespace, subject_id)
        _limit(limit)
        with self._lock:
            query = "SELECT payload FROM experience_feedback WHERE namespace=? AND subject_id=?"
            params: List[Any] = [namespace, subject_id]
            if conversation_id is not None:
                query += " AND conversation_id=?"
                params.append(conversation_id)
            rows = self._connection.execute(query + " ORDER BY updated_at DESC, feedback_id DESC LIMIT ?", params + [limit]).fetchall()
            return [FeedbackRecord.from_dict(json.loads(row[0])) for row in rows]

    def create_lesson(self, record: LessonRecord) -> LessonRecord:
        with self._transaction():
            feedback = self.get_feedback(record.feedback_id, namespace=record.namespace, subject_id=record.subject_id)
            draft = _new_lesson(record, feedback)
            row = self._connection.execute("SELECT payload FROM experience_lessons WHERE namespace=? AND subject_id=? AND feedback_id=? AND feedback_revision=?", (draft.namespace, draft.subject_id, draft.feedback_id, draft.feedback_revision)).fetchone()
            if row:
                return LessonRecord.from_dict(json.loads(row[0]))
            try:
                self._connection.execute("INSERT INTO experience_lessons VALUES (?,?,?,?,?,?,?,?,?)", (draft.lesson_id, draft.namespace, draft.subject_id, draft.feedback_id, draft.feedback_revision, draft.version, draft.status.value, draft.updated_at, json.dumps(draft.to_dict(), ensure_ascii=False)))
            except sqlite3.IntegrityError as exc:
                raise ExperienceConflictError("Lesson ID already exists.") from exc
            return draft

    def delete_feedback(
        self, feedback_id: str, *, namespace: str, subject_id: str, expected_revision: int,
    ) -> List[str]:
        with self._transaction():
            feedback = self.get_feedback(feedback_id, namespace=namespace, subject_id=subject_id)
            _positive_version(expected_revision, "expected_revision")
            if feedback.revision != expected_revision:
                raise ExperienceConflictError("Feedback changed; reload before deleting it.")
            scope = (namespace, subject_id, feedback_id)
            rows = self._connection.execute(
                "SELECT lesson_id FROM experience_lessons "
                "WHERE namespace=? AND subject_id=? AND feedback_id=? ORDER BY lesson_id",
                scope,
            ).fetchall()
            self._connection.execute(
                "DELETE FROM experience_lessons WHERE namespace=? AND subject_id=? AND feedback_id=?",
                scope,
            )
            self._connection.execute(
                "DELETE FROM experience_feedback WHERE namespace=? AND subject_id=? AND feedback_id=?",
                scope,
            )
            return [row[0] for row in rows]

    def get_lesson(self, lesson_id: str, *, namespace: str, subject_id: str) -> LessonRecord:
        _scope(namespace, subject_id)
        with self._lock:
            row = self._connection.execute("SELECT payload FROM experience_lessons WHERE lesson_id=? AND namespace=? AND subject_id=?", (lesson_id, namespace, subject_id)).fetchone()
            if row is None:
                raise ExperienceNotFoundError("Lesson not found.")
            return LessonRecord.from_dict(json.loads(row[0]))

    def get_lesson_for_feedback(self, feedback_id: str, feedback_revision: int, *, namespace: str, subject_id: str) -> Optional[LessonRecord]:
        _scope(namespace, subject_id)
        _positive_version(feedback_revision, "feedback_revision")
        with self._lock:
            row = self._connection.execute("SELECT payload FROM experience_lessons WHERE namespace=? AND subject_id=? AND feedback_id=? AND feedback_revision=?", (namespace, subject_id, feedback_id, feedback_revision)).fetchone()
            return LessonRecord.from_dict(json.loads(row[0])) if row else None

    def list_lessons(self, *, namespace: str, subject_id: str, status: Optional[LessonStatus] = None, limit: int = 100) -> List[LessonRecord]:
        _scope(namespace, subject_id)
        _limit(limit)
        with self._lock:
            query = "SELECT payload FROM experience_lessons WHERE namespace=? AND subject_id=?"
            params: List[Any] = [namespace, subject_id]
            if status is not None:
                query += " AND status=?"
                params.append(LessonStatus(status).value)
            rows = self._connection.execute(query + " ORDER BY updated_at DESC, lesson_id DESC LIMIT ?", params + [limit]).fetchall()
            return [LessonRecord.from_dict(json.loads(row[0])) for row in rows]

    def update_lesson(self, lesson_id: str, *, namespace: str, subject_id: str, expected_version: int, content: str, conditions: str, scenario: str) -> LessonRecord:
        with self._transaction():
            lesson, feedback = self._pair(lesson_id, namespace, subject_id)
            updated = _edit(lesson, feedback, expected_version, content, conditions, scenario)
            self._save_lesson(updated)
            return updated

    def set_verification(self, lesson_id: str, *, namespace: str, subject_id: str, expected_version: int, report: Dict[str, Any]) -> LessonRecord:
        with self._transaction():
            lesson, feedback = self._pair(lesson_id, namespace, subject_id)
            updated = _verification(lesson, feedback, expected_version, report)
            self._save_lesson(updated)
            return updated

    def publish_lesson(self, lesson_id: str, *, namespace: str, subject_id: str, expected_version: int, review_note: str, reviewed_by: str) -> LessonRecord:
        with self._transaction():
            lesson, feedback = self._pair(lesson_id, namespace, subject_id)
            updated = _publish(lesson, feedback, expected_version, review_note, reviewed_by)
            self._save_lesson(updated)
            return updated

    def retire_lesson(self, lesson_id: str, *, namespace: str, subject_id: str, expected_version: int) -> LessonRecord:
        with self._transaction():
            lesson = self.get_lesson(lesson_id, namespace=namespace, subject_id=subject_id)
            updated = _retire(lesson, expected_version)
            self._save_lesson(updated)
            return updated

    def _pair(self, lesson_id: str, namespace: str, subject_id: str) -> Tuple[LessonRecord, FeedbackRecord]:
        lesson = self.get_lesson(lesson_id, namespace=namespace, subject_id=subject_id)
        return lesson, self.get_feedback(lesson.feedback_id, namespace=namespace, subject_id=subject_id)

    def _save_lesson(self, lesson: LessonRecord) -> None:
        self._connection.execute("UPDATE experience_lessons SET version=?, status=?, updated_at=?, payload=? WHERE lesson_id=?", (lesson.version, lesson.status.value, lesson.updated_at, json.dumps(lesson.to_dict(), ensure_ascii=False), lesson.lesson_id))

    def delete_lesson(
        self, lesson_id: str, *, namespace: str, subject_id: str, expected_version: int,
    ) -> None:
        with self._transaction():
            lesson = self.get_lesson(lesson_id, namespace=namespace, subject_id=subject_id)
            _positive_version(expected_version, "expected_version")
            if lesson.version != expected_version:
                raise ExperienceConflictError("The lesson changed; reload before deleting it.")
            self._connection.execute(
                "DELETE FROM experience_lessons WHERE lesson_id=? AND namespace=? AND subject_id=?",
                (lesson_id, namespace, subject_id),
            )

    def close(self) -> None:
        with self._lock:
            self._connection.close()
