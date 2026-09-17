"""Revoked experience and cancelled reflection must stop before new model effects."""

from __future__ import annotations

import asyncio
import json
import threading

import pytest
from fastapi import FastAPI

from agent import InMemorySessionStore, LLMResponse, MockLLM, ReActAgent, ToolRegistry, Usage
from agent.execution_control import get_execution_control
from agent.experience.context import ExperienceContextProvider
from agent.experience.models import LessonRecord
from agent.experience.repository import InMemoryExperienceRepository
from agent.experience.service import ExperienceService
from app.experience import install_experience
from app.request_lifetime import RequestCancellationMiddleware


SCOPE = {"namespace": "execution-test", "subject_id": "user:test"}
DRAFT = {"content": "Check the required format.", "conditions": "Only when required by this task.", "scenario": "test"}


def _case(service):
    return service.record_feedback(
        **SCOPE, conversation_id="conversation", user_message_id="question", assistant_message_id="answer",
        task="Return JSON.", answer="An invalid answer.", vote="down",
    )


def _publish(service, lesson):
    lesson = service.verify_lesson(
        lesson.lesson_id, **SCOPE, expected_version=lesson.version, verdict="PASS",
        note="Checked the exact source and scope.", confirm_source=True, confirm_scope=True,
    )
    return service.publish_lesson(
        lesson.lesson_id, **SCOPE, expected_version=lesson.version, review_note="Approved the stated scope.",
    )


def _seed():
    service = ExperienceService(InMemoryExperienceRepository())
    feedback = _case(service)
    lesson = service.repository.create_lesson(LessonRecord(
        **SCOPE, feedback_id=feedback.feedback_id, feedback_revision=feedback.revision,
        source_digest=feedback.source_digest, **DRAFT,
    ))
    return service, feedback, _publish(service, lesson)


class _NoModelCall(MockLLM):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def chat(self, messages, tools=None):
        self.calls += 1
        raise AssertionError("Revoked or replaced experience reached a model call.")


class _NoStreamingCall(_NoModelCall):
    async def astream(self, messages, tools=None):
        self.calls += 1
        raise AssertionError("Revoked or replaced experience reached a streaming model call.")
        yield {}


@pytest.mark.parametrize("driver", ["sync", "async_chat", "async_stream"])
@pytest.mark.parametrize("change", ["withdraw", "republish", "delete_feedback", "delete_lesson"])
def test_experience_changed_after_think_started_stops_before_actual_model_call(driver, change):
    service, feedback, lesson = _seed()
    llm = _NoStreamingCall() if driver == "async_stream" else _NoModelCall()
    provider = ExperienceContextProvider(
        service.repository, **SCOPE, selected_ids=[lesson.lesson_id], scenario="test",
        expected_versions={lesson.lesson_id: lesson.version},
    )
    agent = ReActAgent(llm=llm, tools=ToolRegistry([]), context_providers=[provider])
    finished = []

    def consume(event):
        if event.kind == "think_started":
            if change == "withdraw":
                service.record_feedback(
                    **SCOPE, conversation_id=feedback.conversation_id,
                    user_message_id=feedback.user_message_id, assistant_message_id=feedback.assistant_message_id,
                    task=feedback.task, answer=feedback.answer, vote="withdrawn", expected_revision=feedback.revision,
                )
            elif change == "delete_feedback":
                service.delete_feedback(
                    feedback.feedback_id, **SCOPE, expected_revision=feedback.revision,
                )
            elif change == "delete_lesson":
                service.delete_lesson(
                    lesson.lesson_id, **SCOPE, expected_version=lesson.version,
                )
            else:
                edited = service.edit_lesson(
                    lesson.lesson_id, **SCOPE, expected_version=lesson.version,
                    content="A newly reviewed rule.", conditions=lesson.conditions, scenario=lesson.scenario,
                )
                _publish(service, edited)
        if event.kind == "run_completed":
            finished.append(event.data)

    async def run_async():
        async for event in agent.aiter_run("Return JSON."):
            consume(event)

    if driver == "sync":
        for event in agent.iter_run("Return JSON."):
            consume(event)
    else:
        asyncio.run(run_async())
    assert llm.calls == 0
    assert len(finished) == 1
    assert finished[0]["stop_reason"] == "context_integrity"
    assert not finished[0]["success"]


def test_reflection_disconnect_cancels_and_drains_worker_without_saving_a_draft():
    service = ExperienceService(InMemoryExperienceRepository(), max_parallel_reflections=1)
    feedback = _case(service)
    entered, release, exited = threading.Event(), threading.Event(), threading.Event()
    controls = []

    class BlockedModel(MockLLM):
        def chat(self, messages, tools=None):
            control = get_execution_control()
            assert control is not None and control.parent is not None
            controls.append(control.parent)
            entered.set()
            try:
                assert release.wait(5)
                return LLMResponse(content=json.dumps(DRAFT), usage=Usage(1, 1))
            finally:
                exited.set()

    app = FastAPI()
    install_experience(
        app, get_service=lambda: service, get_session_store=InMemorySessionStore,
        get_scope=lambda: SCOPE, build_llm=BlockedModel,
    )
    owned_app = RequestCancellationMiddleware(app)
    path = "/api/experience/feedback/" + feedback.feedback_id + "/reflect"

    async def exercise():
        incoming = asyncio.Queue()
        incoming.put_nowait({"type": "http.request", "body": b"", "more_body": False})
        sent = []
        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1", "method": "POST", "scheme": "http", "path": path,
            "raw_path": path.encode(), "query_string": b"", "root_path": "", "headers": [],
            "server": ("test", 80), "client": ("test", 1234),
        }

        async def send(message):
            sent.append(message)

        request = asyncio.create_task(owned_app(scope, incoming.get, send))
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            incoming.put_nowait({"type": "http.disconnect"})
            assert await asyncio.to_thread(controls[0].cancel_event.wait, 3)
            assert not request.done()
            assert not exited.is_set()
        finally:
            release.set()
            await asyncio.wait_for(request, 5)
        assert exited.is_set()
        assert sent == []
        assert service.repository.list_lessons(**SCOPE) == []
        assert get_execution_control() is None

    asyncio.run(exercise())

    class CompleteModel(MockLLM):
        def chat(self, messages, tools=None):
            return LLMResponse(content=json.dumps(DRAFT), usage=Usage(1, 1))

    assert service.reflect(feedback.feedback_id, **SCOPE, llm=CompleteModel()).status.value == "draft"
