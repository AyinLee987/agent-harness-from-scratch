"""Expose scoped feedback and explicit review without learning on the answer path."""

from __future__ import annotations

from typing import Any, Callable, Dict, Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from agent.async_utils import run_in_thread
from agent.execution_control import DeadlineExceeded
from agent.experience.models import (
    ExperienceConflictError, ExperienceNotFoundError, ExperienceValidationError,
)
from agent.experience.service import ExperienceService
from agent.experience.outcomes import is_limit_stop, limit_feedback_message
from agent.llm import BaseLLM
from agent.memory.session import SessionMemoryStore
from app.tenancy import conversation_key


class FeedbackRequest(BaseModel):
    vote: Literal["up", "down", "withdrawn"]
    reason: str = Field(default="", max_length=2000)
    correction: str = Field(default="", max_length=2000)
    expected_revision: Optional[int] = Field(default=None, ge=0)


class FeedbackDeleteRequest(BaseModel):
    expected_revision: int = Field(ge=1, strict=True)


class LessonDeleteRequest(BaseModel):
    expected_version: int = Field(ge=1, strict=True)


class LessonEditRequest(BaseModel):
    expected_version: int = Field(ge=1)
    content: str = Field(min_length=1, max_length=4000)
    conditions: str = Field(min_length=1, max_length=2000)
    scenario: str = Field(min_length=1, max_length=80)


class LessonVersionRequest(BaseModel):
    expected_version: int = Field(ge=1)


class LessonVerifyRequest(LessonVersionRequest):
    mode: Literal["manual", "json"] = "manual"
    verdict: Literal["PASS", "FAIL", "UNVERIFIED"] = "UNVERIFIED"
    note: str = Field(default="", max_length=2000)
    confirm_source: bool = False
    confirm_scope: bool = False


class LessonPublishRequest(LessonVersionRequest):
    review_note: str = Field(min_length=1, max_length=2000)


class ExperienceAPI:
    """Capture application dependencies while resolving identity for each request."""

    def __init__(
        self, *, get_service: Callable[[], Optional[ExperienceService]],
        get_session_store: Callable[[], SessionMemoryStore],
        get_scope: Callable[[], Dict[str, str]], build_llm: Callable[[], BaseLLM],
    ) -> None:
        self.get_service = get_service
        self.get_session_store = get_session_store
        self.get_scope = get_scope
        self.build_llm = build_llm

    def _service(self) -> ExperienceService:
        service = self.get_service()
        if service is None:
            raise HTTPException(503, "Experience memory is disabled.")
        return service

    @staticmethod
    async def _execute(function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        try:
            return await run_in_thread(function, *args, **kwargs)
        except ExperienceNotFoundError as exc:
            raise HTTPException(404, "Experience record not found.") from exc
        except ExperienceConflictError as exc:
            raise HTTPException(409, str(exc)) from exc
        except ExperienceValidationError as exc:
            raise HTTPException(422, str(exc)) from exc
        except DeadlineExceeded as exc:
            raise HTTPException(504, "Reflection exceeded its execution deadline; no new draft was approved.") from exc

    async def record_feedback(
        self, conversation_id: str, message_id: str, req: FeedbackRequest,
    ) -> Dict[str, Any]:
        service = self._service()
        scope = self.get_scope()
        session_key = conversation_key(conversation_id)
        store = self.get_session_store()

        def save() -> Dict[str, Any]:
            messages = store.load_messages(session_key)
            matches = [message for message in messages if message.get("id") == message_id]
            if len(matches) != 1 or matches[0].get("role") != "assistant":
                raise HTTPException(404, "Assistant message not found in this conversation.")
            answer = matches[0]
            stop_reason = answer.get("stop_reason", "finished")
            completed_answer = (
                answer.get("completed") is True and stop_reason == "finished"
                and answer.get("message_kind") != "run_outcome"
            )
            limit_outcome = (
                answer.get("completed") is False and answer.get("feedback_eligible") is True
                and answer.get("message_kind") == "run_outcome" and is_limit_stop(stop_reason)
                and answer.get("content") == limit_feedback_message(stop_reason)
            )
            if not (completed_answer or limit_outcome) or not answer.get("in_reply_to"):
                raise HTTPException(409, "Only saved answers or recorded limit outcomes with a stored question can receive feedback.")
            questions = [message for message in messages
                         if message.get("id") == answer["in_reply_to"] and message.get("role") == "user"]
            if len(questions) != 1:
                raise HTTPException(409, "The answer's source question is unavailable.")
            question = questions[0]
            record = service.record_feedback(
                **scope, conversation_id=conversation_id, user_message_id=question["id"],
                assistant_message_id=message_id, task=str(question.get("content") or ""),
                answer=str(answer.get("content") or ""), vote=req.vote, reason=req.reason,
                correction=req.correction, expected_revision=req.expected_revision,
                stop_reason=stop_reason,
            )
            return {"feedback": record.to_dict()}

        return await self._execute(save)

    async def list_feedback(self, conversation_id: Optional[str] = None) -> Dict[str, Any]:
        service = self._service()
        if conversation_id is not None:
            conversation_key(conversation_id)
        rows = await self._execute(
            service.repository.list_feedback, **self.get_scope(), conversation_id=conversation_id,
            limit=100,
        )
        return {"feedback": [row.to_dict() for row in rows]}

    async def list_lessons(self) -> Dict[str, Any]:
        rows = await self._execute(self._service().repository.list_lessons, **self.get_scope(), limit=100)
        return {"lessons": [row.to_dict() for row in rows]}

    async def delete_feedback(self, feedback_id: str, req: FeedbackDeleteRequest) -> Dict[str, Any]:
        lesson_ids = await self._execute(
            self._service().delete_feedback, feedback_id, **self.get_scope(),
            expected_revision=req.expected_revision,
        )
        return {"deleted": True, "feedback_id": feedback_id, "deleted_lesson_ids": lesson_ids}

    async def delete_lesson(self, lesson_id: str, req: LessonDeleteRequest) -> Dict[str, Any]:
        await self._execute(
            self._service().delete_lesson, lesson_id, **self.get_scope(),
            expected_version=req.expected_version,
        )
        return {"deleted": True, "lesson_id": lesson_id}

    async def reflect(self, feedback_id: str) -> Dict[str, Any]:
        service = self._service()
        scope = self.get_scope()

        def generate() -> Any:
            # Authorize before constructing a provider, even for an unknown identifier.
            service.repository.get_feedback(feedback_id, **scope)
            return service.reflect(feedback_id, **scope, llm_factory=self.build_llm)

        lesson = await self._execute(generate)
        return {"lesson": lesson.to_dict()}

    async def edit_lesson(self, lesson_id: str, req: LessonEditRequest) -> Dict[str, Any]:
        lesson = await self._execute(
            self._service().edit_lesson, lesson_id, **self.get_scope(),
            expected_version=req.expected_version, content=req.content,
            conditions=req.conditions, scenario=req.scenario,
        )
        return {"lesson": lesson.to_dict()}

    async def verify_lesson(self, lesson_id: str, req: LessonVerifyRequest) -> Dict[str, Any]:
        lesson = await self._execute(
            self._service().verify_lesson, lesson_id, **self.get_scope(),
            expected_version=req.expected_version, mode=req.mode, verdict=req.verdict,
            note=req.note, confirm_source=req.confirm_source, confirm_scope=req.confirm_scope,
        )
        return {"lesson": lesson.to_dict()}

    async def publish_lesson(self, lesson_id: str, req: LessonPublishRequest) -> Dict[str, Any]:
        lesson = await self._execute(
            self._service().publish_lesson, lesson_id, **self.get_scope(),
            expected_version=req.expected_version, review_note=req.review_note,
        )
        return {"lesson": lesson.to_dict()}

    async def retire_lesson(self, lesson_id: str, req: LessonVersionRequest) -> Dict[str, Any]:
        lesson = await self._execute(
            self._service().retire_lesson, lesson_id, **self.get_scope(),
            expected_version=req.expected_version,
        )
        return {"lesson": lesson.to_dict()}


def install_experience(
    app: FastAPI, *, get_service: Callable[[], Optional[ExperienceService]],
    get_session_store: Callable[[], SessionMemoryStore], get_scope: Callable[[], Dict[str, str]],
    build_llm: Callable[[], BaseLLM],
) -> None:
    api = ExperienceAPI(
        get_service=get_service, get_session_store=get_session_store,
        get_scope=get_scope, build_llm=build_llm,
    )
    app.state.experience_api = api
    app.add_api_route(
        "/api/conversations/{conversation_id}/messages/{message_id}/feedback", api.record_feedback, methods=["PUT"],
    )
    app.add_api_route("/api/experience/feedback", api.list_feedback, methods=["GET"])
    app.add_api_route("/api/experience/lessons", api.list_lessons, methods=["GET"])
    app.add_api_route("/api/experience/feedback/{feedback_id}", api.delete_feedback, methods=["DELETE"])
    app.add_api_route("/api/experience/lessons/{lesson_id}", api.delete_lesson, methods=["DELETE"])
    app.add_api_route("/api/experience/feedback/{feedback_id}/reflect", api.reflect, methods=["POST"])
    app.add_api_route("/api/experience/lessons/{lesson_id}", api.edit_lesson, methods=["PATCH"])
    app.add_api_route("/api/experience/lessons/{lesson_id}/verify", api.verify_lesson, methods=["POST"])
    app.add_api_route("/api/experience/lessons/{lesson_id}/publish", api.publish_lesson, methods=["POST"])
    app.add_api_route("/api/experience/lessons/{lesson_id}/retire", api.retire_lesson, methods=["POST"])
