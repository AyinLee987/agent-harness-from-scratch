"""Keep observable case checks separate from permission to publish a lesson."""

from __future__ import annotations

import json
from typing import Any, Dict, Protocol

from .models import (
    ExperienceValidationError, FeedbackRecord, LessonRecord, VerificationVerdict,
)


class LessonVerifier(Protocol):
    def verify(
        self, lesson: LessonRecord, feedback: FeedbackRecord, *, mode: str,
        verdict: str = "UNVERIFIED", note: str = "", confirm_source: bool = False,
        confirm_scope: bool = False,
    ) -> Dict[str, Any]: ...


class DefaultLessonVerifier:
    """Run a narrow JSON check or record an explicit, attributable human review.

    A parser can diagnose an answer; it cannot establish that the proposed
    explanation or repair generalizes. No model self-rating is accepted here.
    """

    def verify(
        self, lesson: LessonRecord, feedback: FeedbackRecord, *, mode: str,
        verdict: str = "UNVERIFIED", note: str = "", confirm_source: bool = False,
        confirm_scope: bool = False,
    ) -> Dict[str, Any]:
        if mode not in {"manual", "json"}:
            raise ExperienceValidationError("Verification mode must be manual or json.")
        if not isinstance(note, str) or len(note) > 2000:
            raise ExperienceValidationError("Verification notes must contain at most 2000 characters.")
        report: Dict[str, Any] = {
            "method": mode, "verdict": "UNVERIFIED",
            "lesson_version": lesson.version,
            "feedback_revision": feedback.revision,
            "source_digest": feedback.source_digest,
            "stop_reason": feedback.stop_reason,
            "validated_scope": lesson.conditions,
            "reviewed_by": lesson.subject_id if mode == "manual" else "json_parser",
            "checks": [], "note": note.strip(),
        }
        if mode == "json":
            case_verdict = "UNVERIFIED"
            detail = "The source is an unfinished run or incomplete/redacted excerpt; parsing it cannot grade a final answer."
            if feedback.source_complete and feedback.stop_reason == "finished":
                try:
                    json.loads(
                        feedback.answer,
                        parse_constant=_invalid_constant,
                        object_pairs_hook=_unique_object,
                    )
                    case_verdict = "PASS"
                    detail = "The complete original answer parses as JSON; field values and task correctness were not checked."
                except (ValueError, RecursionError):
                    case_verdict = "FAIL"
                    detail = "The complete original answer does not parse as strict JSON. This is not a root-cause diagnosis."
            report["case_verdict"] = case_verdict
            report["checks"] = [
                {"name": "original_answer_json", "verdict": case_verdict,
                 "required": False, "detail": detail,
                 "evidence_refs": [feedback.assistant_message_id]},
                {"name": "lesson_supported_in_scope", "verdict": "UNVERIFIED",
                 "required": True,
                 "detail": "A JSON parse result does not verify the lesson's claims. Human review is required."},
            ]
            return report
        try:
            decision = VerificationVerdict(verdict).value
        except ValueError as exc:
            raise ExperienceValidationError("Use PASS, FAIL or UNVERIFIED.") from exc
        if not note.strip():
            raise ExperienceValidationError("Record the evidence and limitations behind your review.")
        if decision == "PASS" and not (confirm_source is True and confirm_scope is True):
            raise ExperienceValidationError("Passing review requires confirming the evidence and the lesson's scope.")
        report["verdict"] = decision
        report["checks"] = [{
            "name": "human_review_of_lesson", "verdict": decision, "required": True,
            "detail": note.strip(), "source_confirmed": confirm_source is True,
            "scope_confirmed": confirm_scope is True,
            "evidence_refs": [feedback.feedback_id, feedback.assistant_message_id],
        }]
        return report


def _invalid_constant(value: str) -> None:
    raise ValueError("Non-finite JSON number.")


def _unique_object(pairs: Any) -> Dict[str, Any]:
    value: Dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("Duplicate JSON key.")
        value[key] = item
    return value
