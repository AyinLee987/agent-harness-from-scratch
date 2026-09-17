"""Keep user feedback separate from reviewed, reusable experience."""

from __future__ import annotations

import copy
import uuid
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


class FeedbackVote(str, Enum):
    UP = "up"
    DOWN = "down"
    WITHDRAWN = "withdrawn"


class LessonStatus(str, Enum):
    DRAFT = "draft"
    PUBLISHED = "published"
    RETIRED = "retired"


class VerificationVerdict(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNVERIFIED = "UNVERIFIED"


class ExperienceNotFoundError(LookupError):
    """No record exists in the caller's scope."""


class ExperienceConflictError(ValueError):
    """A record or its supporting feedback changed during review."""


class ExperienceValidationError(ValueError):
    """Input cannot represent a valid feedback or lesson operation."""


def unverified_report() -> Dict[str, Any]:
    return {"verdict": VerificationVerdict.UNVERIFIED.value, "checks": []}


@dataclass
class FeedbackRecord:
    namespace: str = "default"
    subject_id: str = "anonymous"
    conversation_id: str = ""
    user_message_id: str = ""
    assistant_message_id: str = ""
    vote: FeedbackVote = FeedbackVote.DOWN
    reason: str = ""
    correction: str = ""
    task: str = ""
    answer: str = ""
    source_digest: str = ""
    source_complete: bool = False
    stop_reason: str = "finished"
    feedback_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    revision: int = 1
    created_at: str = field(default_factory=utc_timestamp)
    updated_at: str = field(default_factory=utc_timestamp)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["vote"] = FeedbackVote(self.vote).value
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> FeedbackRecord:
        values = {key: copy.deepcopy(value) for key, value in data.items()
                  if key in {item.name for item in fields(cls)}}
        values["vote"] = FeedbackVote(values.get("vote", FeedbackVote.DOWN))
        return cls(**values)


@dataclass
class LessonRecord:
    namespace: str = "default"
    subject_id: str = "anonymous"
    feedback_id: str = ""
    feedback_revision: int = 1
    content: str = ""
    conditions: str = ""
    scenario: str = ""
    source_digest: str = ""
    lesson_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    version: int = 1
    status: LessonStatus = LessonStatus.DRAFT
    verification: Dict[str, Any] = field(default_factory=unverified_report)
    review_note: str = ""
    reviewed_by: str = ""
    created_at: str = field(default_factory=utc_timestamp)
    updated_at: str = field(default_factory=utc_timestamp)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["status"] = LessonStatus(self.status).value
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> LessonRecord:
        values = {key: copy.deepcopy(value) for key, value in data.items()
                  if key in {item.name for item in fields(cls)}}
        values["status"] = LessonStatus(values.get("status", LessonStatus.DRAFT))
        return cls(**values)
