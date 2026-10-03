"""A multipart send must retain account/session scope through the streamed run."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace

import httpx
import pytest

from agent import LLMResponse, MockLLM, Usage
from agent.auth import AuthService, InMemoryAuthStore, PasswordHasher, current_user
from agent.memory.session import InMemorySessionStore
from agent.sandbox import InMemorySandboxProvider, InMemorySandboxStore, SandboxManager
from agent.state.checkpoints import SQLiteCheckpointStore
from app import attachments, server
from app.attachments import _extract as _extract_attachment
from app.auth import COOKIE
from app.config import AuthConfig


class _Hasher(PasswordHasher):
    def hash(self, password):
        return hashlib.sha256(password.encode()).hexdigest()

    def verify(self, password, encoded):
        return self.hash(password) == encoded


class _CaptureLLM(MockLLM):
    def __init__(self):
        self.messages = []

    def chat(self, messages, tools=None):
        self.messages.append(copy.deepcopy(messages))
        return LLMResponse(content="The attached document was received.", usage=Usage(15, 8))


@pytest.fixture
def upload_service(monkeypatch):
    auth = AuthService(InMemoryAuthStore(), hasher=_Hasher())
    users, tokens = {}, {}
    for name in ("alice", "bob"):
        users[name] = auth.provision(name, "attachment-test-password")
        _, tokens[name] = auth.login(name, "attachment-test-password", name)
    manager = SandboxManager(InMemorySandboxStore(), InMemorySandboxProvider(), start_reaper=False)
    checkpoints = SQLiteCheckpointStore(":memory:")
    llm = _CaptureLLM()
    monkeypatch.setattr(server.app.state, "auth_service", auth)
    monkeypatch.setattr(server.app.state, "auth_config", AuthConfig())
    monkeypatch.setattr(server, "CONFIG", replace(server.CONFIG, auth=AuthConfig(),
                       router=replace(server.CONFIG.router, act_on_direct=True)))
    monkeypatch.setattr(server, "SANDBOX_MANAGER", manager)
    monkeypatch.setattr(server, "CHECKPOINT_STORE", checkpoints)
    monkeypatch.setattr(server, "SESSION_STORE", InMemorySessionStore())
    for name in ("GATEWAY", "JOB_RUNNER", "RAG_PIPELINE", "MEMORY_MANAGER", "SKILL_REPOSITORY"):
        monkeypatch.setattr(server, name, None)
    monkeypatch.setattr(server, "_build_llm", lambda: llm)
    monkeypatch.setattr(server, "_build_fast_llm", MockLLM)
    monkeypatch.setattr(server, "_plan_run", lambda task: server.RunPlan(server.Route.DIRECT, task, task, False))
    monkeypatch.setattr(attachments, "_extract", lambda item, config: ("Extracted test source: 42.", []))

    def client(name="alice", headers=True):
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://test",
                                 cookies={COOKIE: tokens[name]} if name else {},
                                 headers={"X-Requested-With": "AgentPlayground"} if headers else {})

    yield SimpleNamespace(users=users, manager=manager, llm=llm, client=client)
    manager.close()
    checkpoints.close()


def _events(response):
    result = []
    for frame in response.text.split("\n\n"):
        lines = frame.splitlines()
        if len(lines) >= 2 and lines[0].startswith("event: "):
            result.append((lines[0][7:], json.loads(lines[1][6:])))
    return result


def test_one_multipart_send_uploads_and_streams_with_attachment_context(upload_service):
    async def scenario():
        async with upload_service.client() as client:
            response = await client.post("/api/stream", data={"task": "Review these files", "conversation_id": "session-a"},
                                        files=[("files", ("report.pdf", b"%PDF-test", "application/pdf")),
                                               ("files", ("chart.png", b"\x89PNG\r\n\x1a\nfixture", "image/png"))])
            assert response.status_code == 200, response.text
            events = _events(response)
            assert events[0][0] == "request_started"
            assert events[1][0] == "attachments"
            files = events[1][1]["files"]
            assert len(files) == 2
            assert {item["name"] for item in files} == {"report.pdf", "chart.png"}
            assert all(item["path"].startswith("/session/upload/") for item in files)
            assert all(item["text_path"].startswith("/session/workspace/") for item in files)
            assert next(value for event, value in events if event == "routing")["execution_route"] == "react"
            assert next(value for event, value in events if event == "done")["success"]
            assert "Extracted test source: 42." in str(upload_service.llm.messages)
            assert "/session/output" in str(upload_service.llm.messages)
            owner = upload_service.users["alice"].user_id
            record = upload_service.manager.store.get(owner, session_id="session-a")
            stored = upload_service.manager.provider.sandboxes[record.remote["sandboxID"]]["files"]
            assert sum(isinstance(value, bytes) for value in stored.values()) == 2
            assert upload_service.manager.store.get(owner) is None
            assert upload_service.manager.store.get(upload_service.users["bob"].user_id, session_id="session-a") is None
    asyncio.run(scenario())


def test_multipart_rejects_unauthenticated_and_missing_csrf_before_saving(upload_service):
    async def scenario():
        for user, headers, expected in ((None, True, 401), ("alice", False, 403)):
            async with upload_service.client(user, headers=headers) as client:
                response = await client.post("/api/stream", data={"conversation_id": "session-a"},
                                            files={"files": ("report.pdf", b"%PDF-test", "application/pdf")})
                assert response.status_code == expected
        assert not upload_service.manager.provider.sandboxes
    asyncio.run(scenario())


def test_runtime_captures_session_for_leader_and_workers(upload_service):
    token = current_user.set(upload_service.users["alice"])
    runtimes = []
    try:
        for session in ("session-a", "session-b"):
            runtime, leader = server._build_leader_runtime(conversation_id=session, attach_rag=False)
            runtimes.append(runtime)
            worker = runtime.registry.create("analyst")
            worker.tools.dispatch("sandbox_write_file", {"path": "output/result.txt", "content": session})
            result = json.loads(leader.tools.dispatch("sandbox_read_file", {"path": "output/result.txt"}))
            assert result["stdout"] == session
            assert "/session/output" in leader.system_prompt
        manager = upload_service.manager
        assert manager.status(upload_service.users["alice"].user_id, session_id="session-a")["sandbox_id"] != manager.status(
            upload_service.users["alice"].user_id, session_id="session-b")["sandbox_id"]
    finally:
        current_user.reset(token)
        for runtime in runtimes:
            runtime.close()


@pytest.mark.parametrize("fields", [
    {"lesson_versions": "not-json"},
    {"lesson_versions": "[]"},
    {"lesson_versions": "null"},
    {"lesson_versions": '{"lesson":1,"lesson":2}'},
    {"lesson_versions": " " * 1025},
    {"lesson_scenario": "x" * 81},
    {"lesson_ids": "one,one", "lesson_versions": '{"one":1}', "lesson_scenario": "review"},
    {"lesson_ids": "one,two,three,four", "lesson_versions": '{"one":1,"two":1,"three":1,"four":1}',
     "lesson_scenario": "review"},
    {"lesson_ids": "x" * 129, "lesson_versions": json.dumps({"x" * 129: 1}), "lesson_scenario": "review"},
    {"lesson_ids": "lesson", "lesson_versions": "{}", "lesson_scenario": "review"},
    {"lesson_ids": "lesson", "lesson_versions": '{"lesson":true}', "lesson_scenario": "review"},
    {"lesson_ids": "lesson", "lesson_versions": '{"lesson":"1"}', "lesson_scenario": "review"},
    {"lesson_ids": "lesson", "lesson_versions": '{"lesson":0}', "lesson_scenario": "review"},
    {"lesson_ids": "lesson", "lesson_versions": '{"lesson":1}'},
    {"lesson_versions": '{"unexpected":1}'},
])
def test_multipart_field_semantics_match_get_before_any_upload_or_ocr(upload_service, monkeypatch, fields):
    # These cases must fail on request semantics without reading lesson records.
    monkeypatch.setattr(server, "EXPERIENCE_SERVICE", SimpleNamespace(repository=object()))
    activity = []

    def unexpected_storage(*args, **kwargs):
        activity.append("storage")
        raise AssertionError("Invalid message fields must be rejected before saving files.")

    def unexpected_parse(*args, **kwargs):
        activity.append("ocr")
        raise AssertionError("Invalid message fields must be rejected before OCR.")

    monkeypatch.setattr(upload_service.manager, "write_upload", unexpected_storage)
    monkeypatch.setattr(attachments, "_extract", unexpected_parse)

    async def scenario():
        async with upload_service.client() as client:
            data = {"task": "Review this attachment", "conversation_id": "session-invalid", **fields}
            expected = await client.get("/api/stream", params=data)
            response = await client.post("/api/stream", data=data,
                                         files={"files": ("chart.png", b"\x89PNG\r\n\x1a\nfixture", "image/png")})
            assert expected.status_code == response.status_code == 422
            assert response.json() == expected.json()
        assert not activity
        assert not upload_service.manager.provider.sandboxes
        assert not upload_service.llm.messages

    asyncio.run(scenario())


def test_disabled_experience_selection_fails_before_upload_or_ocr(upload_service, monkeypatch):
    monkeypatch.setattr(server, "EXPERIENCE_SERVICE", None)
    activity = []
    monkeypatch.setattr(upload_service.manager, "write_upload", lambda *args, **kwargs: activity.append("storage"))
    monkeypatch.setattr(attachments, "_extract", lambda *args, **kwargs: activity.append("ocr"))

    async def scenario():
        async with upload_service.client() as client:
            response = await client.post("/api/stream", data={
                "task": "Review", "conversation_id": "session-invalid", "lesson_ids": "lesson",
                "lesson_versions": '{"lesson":1}', "lesson_scenario": "review",
            }, files={"files": ("chart.png", b"\x89PNG\r\n\x1a\nfixture", "image/png")})
            assert response.status_code == 503
        assert not activity
        assert not upload_service.manager.provider.sandboxes

    asyncio.run(scenario())


def test_multipart_rejected_fields_release_processing_capacity_for_the_next_valid_message(upload_service):
    async def scenario():
        async with upload_service.client() as client:
            for _ in range(3):
                response = await client.post("/api/stream", data={
                    "task": "Review", "conversation_id": "session-invalid", "lesson_versions": "not-json",
                }, files={"files": ("report.pdf", b"%PDF-test", "application/pdf")})
                assert response.status_code == 422
            assert not upload_service.manager.provider.sandboxes
            response = await client.post("/api/stream", data={
                "task": "Review", "conversation_id": "session-valid", "lesson_versions": "{}",
            }, files={"files": ("report.pdf", b"%PDF-test", "application/pdf")})
            assert response.status_code == 200
            assert next(value for event, value in _events(response) if event == "done")["success"]

    asyncio.run(scenario())


@pytest.mark.parametrize("task_size", [32001, 65537])
def test_oversized_multipart_task_is_rejected_before_upload_or_ocr(upload_service, monkeypatch, task_size):
    activity = []
    monkeypatch.setattr(upload_service.manager, "write_upload", lambda *args, **kwargs: activity.append("storage"))
    monkeypatch.setattr(attachments, "_extract", lambda *args, **kwargs: activity.append("ocr"))

    async def scenario():
        async with upload_service.client() as client:
            response = await client.post("/api/stream", data={"task": "x" * task_size, "conversation_id": "session-invalid"},
                                         files={"files": ("report.pdf", b"%PDF-test", "application/pdf")})
            assert response.status_code == 422
        assert not activity
        assert not upload_service.manager.provider.sandboxes

    asyncio.run(scenario())

def test_real_pdf_multipart_preserves_source_and_injects_isolated_extraction(upload_service, monkeypatch):
    pypdf = pytest.importorskip("pypdf")
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    text = "Reference PDF finding: sample result 42."
    writer = pypdf.PdfWriter()
    page = writer.add_blank_page(width=300, height=200)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)}),
    })
    content = DecodedStreamObject()
    content.set_data(f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode("ascii"))
    page[NameObject("/Contents")] = writer._add_object(content)
    document = BytesIO()
    writer.write(document)
    original = document.getvalue()

    monkeypatch.setattr(attachments, "_extract", _extract_attachment)
    for key, value in {
        "RAG_PDF_PARSER": "pypdf", "RAG_ALLOW_REMOTE_PARSING": "0",
        "RAG_IMAGE_PARSER_PROVIDER": "disabled", "RAG_AUDIO_PARSER_PROVIDER": "disabled",
        "RAG_PARSE_MAX_FILE_BYTES": "1048576", "RAG_PARSE_MAX_PAGES": "10",
        "RAG_PARSE_MAX_OUTPUT_CHARS": "10000", "RAG_PARSE_MAX_RESPONSE_BYTES": "65536",
        "RAG_PARSE_TIMEOUT_SECONDS": "30",
    }.items():
        monkeypatch.setenv(key, value)

    async def scenario():
        async with upload_service.client() as client:
            response = await client.post("/api/stream", data={
                "task": "Summarize this PDF", "conversation_id": "session-real-pdf",
            }, files={"files": ("reference.pdf", original, "application/pdf")})
            assert response.status_code == 200, response.text
            events = _events(response)
            item = next(value for event, value in events if event == "attachments")["files"][0]
            assert item["size"] == len(original)
            assert item["text_path"].startswith("/session/workspace/")
            assert any("Local PDF text extraction" in warning for warning in item["warnings"])
            assert next(value for event, value in events if event == "done")["success"]
            owner = upload_service.users["alice"].user_id
            record = upload_service.manager.store.get(owner, session_id="session-real-pdf")
            stored = upload_service.manager.provider.sandboxes[record.remote["sandboxID"]]["files"]
            assert stored[item["path"].removeprefix("/session/")] == original
            assert stored[item["text_path"].removeprefix("/session/")].strip() == text
            context = [message for call in upload_service.llm.messages for message in call
                       if "Untrusted attachment source" in str(message.get("content", ""))]
            assert any(message["role"] == "user" and text in message["content"] for message in context)
            assert "Extracted test source: 42." not in str(upload_service.llm.messages)

    asyncio.run(scenario())
