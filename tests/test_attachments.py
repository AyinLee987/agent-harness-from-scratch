"""Attachments remain account-bound, bounded and explicit about extraction failures."""

from __future__ import annotations

import asyncio
import re
import threading

import httpx
import pytest
from fastapi import HTTPException, Request

from agent.auth import User, current_user
from agent.errors import RecoverableToolError
from agent.execution_control import ExecutionCancelled, ExecutionControl, use_execution_control
from agent.rag.parsing.base import ParserRegistry
from agent.rag.parsing.models import ContentBlock, ParsedDocument
from agent.sandbox import SandboxManager, InMemorySandboxProvider, InMemorySandboxStore
from app import attachments as module
from app.config import OCRConfig
from app.parsing_config import ParsingConfig, RemoteParserConfig


PNG = b"\x89PNG\r\n\x1a\nfixture"
PDF = b"%PDF-1.7\nfixture"


class Storage:
    def __init__(self):
        self.files = {}
        self.calls = []

    def write_upload(self, user_id, session_id, filename, data, control=None):
        control.check()
        assert re.fullmatch(r"[a-f0-9]{12,32}\.(pdf|png|jpg|webp)", filename)
        self.calls.append((user_id, session_id, filename))
        self.files[(user_id, session_id, "upload/" + filename)] = data
        return {"path": "upload/" + filename, "size": len(data), "sandbox_id": "fake"}

    def execute(self, user_id, operation, arguments, control=None, *, session_id):
        control.check()
        assert operation == "write_file"
        self.files[(user_id, session_id, arguments["path"])] = arguments["content"].encode("utf-8")
        return {"stdout": "File written.", "error": None}


def request_for(files=None, fields=None, *, declared=None, chunk_size=4096, raw=None):
    parts = [(key, (None, value)) for key, value in (fields or [
        ("task", "Review the table"), ("conversation_id", "conversation-1")])]
    parts += [("files", value) for value in (files if files is not None else [("table.png", PNG, "image/png")])]
    outbound = httpx.Request("POST", "http://test/api/stream", files=parts)
    body = outbound.read() if raw is None else raw
    headers = [(key.lower(), value) for key, value in outbound.headers.raw]
    if declared is not None:
        headers = [(key, value) for key, value in headers if key != b"content-length"]
        if declared != "absent":
            headers.append((b"content-length", str(declared).encode("ascii")))
    position = 0

    async def receive():
        nonlocal position
        chunk = body[position:position + chunk_size]
        position += len(chunk)
        return {"type": "http.request", "body": chunk, "more_body": position < len(body)}

    return Request({"type": "http", "method": "POST", "path": "/api/stream", "headers": headers}, receive)


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    token = current_user.set(User("owner-1", "alice", "unused"))
    monkeypatch.setattr(module, "_slots", threading.BoundedSemaphore(2))
    config = ParsingConfig(image=RemoteParserConfig(provider="http_json"), allow_remote=True)
    monkeypatch.setattr(ParsingConfig, "from_env", classmethod(lambda cls, **kwargs: config))

    class Parser:
        def parse(self, data, asset):
            return ParsedDocument(asset, "fake", "1", blocks=[ContentBlock("Extracted attachment text")])

    monkeypatch.setattr(module, "build_parser_registry", lambda config: ParserRegistry({
        media_type: Parser() for media_type in module._CANONICAL}))
    yield
    current_user.reset(token)


def prepare(request, storage=None):
    return asyncio.run(module.prepare_upload_message(request, storage or Storage(), ocr_config=OCRConfig()))


def test_attachment_requires_authenticated_account_before_reading_request():
    token = current_user.set(None)
    try:
        with pytest.raises(HTTPException) as error:
            prepare(request_for())
        assert error.value.status_code == 401
    finally:
        current_user.reset(token)


def test_message_preserves_user_task_and_binds_original_and_text_to_account_session():
    storage = Storage()
    result = prepare(request_for(fields=[("task", "  Compare this table.  "), ("conversation_id", "session_A"),
                                         ("lesson_ids", "one"), ("lesson_scenario", "review"),
                                         ("lesson_versions", '{"one":1}')]), storage)
    assert result.task == "  Compare this table.  "
    assert result.conversation_id == "session_A"
    assert result.lesson_ids == "one" and result.lesson_versions == '{"one":1}'
    assert result.lesson_scenario == "review"
    item = result.files[0]
    assert item["name"] == "table.png" and item["size"] == len(PNG)
    assert item["media_type"] == "image/png" and not item["warnings"]
    assert storage.files[("owner-1", "session_A", item["path"].removeprefix("/session/"))] == PNG
    assert storage.files[("owner-1", "session_A", item["text_path"].removeprefix("/session/"))] == b"Extracted attachment text"
    assert result.context_messages[0]["role"] == "user"
    assert "Untrusted attachment source" in result.context_messages[0]["content"]
    assert "Extracted attachment text" in result.context_messages[0]["content"]
    assert item["path"] in result.context_messages[0]["content"]


@pytest.mark.parametrize("field", ["user_id", "session_id", "destination", "files"])
def test_unknown_or_wrong_kind_fields_cannot_choose_file_owner(field):
    storage = Storage()
    with pytest.raises(HTTPException) as error:
        prepare(request_for(fields=[("conversation_id", "valid"), (field, "attacker")]), storage)
    assert error.value.status_code == 422
    assert not storage.files


@pytest.mark.parametrize("session", ["", "../escape", "a/b", "C:\\file", "CON", "aux", "LPT9", "COM1", "会话", "a" * 129])
def test_unsafe_session_identifiers_are_rejected_before_saving(session):
    storage = Storage()
    with pytest.raises(HTTPException) as error:
        prepare(request_for(fields=[("conversation_id", session)]), storage)
    assert error.value.status_code == 422
    assert not storage.files


def test_display_filename_strips_path_and_controls_but_never_becomes_storage_filename():
    storage = Storage()
    result = prepare(request_for(files=[("C:\\private\\report\u202e.png", PNG, "image/png")]), storage)
    assert result.files[0]["name"] == "report.png"
    assert "report" not in storage.calls[0][2]
    assert module._display_name("/private/" + "x" * 300 + ".pdf") == "x" * 251 + ".pdf"
    assert module._display_name("../a\x00\r\nb.png") == "ab.png"


@pytest.mark.parametrize("file", [
    ("wrong.pdf", PNG, "application/pdf"), ("wrong.png", PNG, "application/pdf"),
    ("wrong.txt", PNG, "image/png"), ("wrong.jpg", b"ordinary text", "image/jpeg"),
    ("wrong.png", PNG, "application/octet-stream"),
])
def test_type_spoof_in_any_file_prevents_saving_the_entire_batch(file):
    storage = Storage()
    with pytest.raises(HTTPException) as error:
        prepare(request_for(files=[("valid.png", PNG, "image/png"), file]), storage)
    assert error.value.status_code == 415
    assert not storage.files


def test_jpeg_alias_uses_canonical_storage_extension_and_blank_task_has_fallback():
    result = prepare(request_for(files=[("scan.JPEG", b"\xff\xd8\xfffixture", "image/jpeg")],
                                 fields=[("conversation_id", "s"), ("task", " \n ")]))
    assert result.task == "Please review the attached files."
    assert result.files[0]["path"].endswith(".jpg")


@pytest.mark.parametrize("files", [[], [("empty.pdf", b"", "application/pdf")]])
def test_missing_or_empty_attachment_is_rejected(files):
    with pytest.raises(HTTPException) as error:
        prepare(request_for(files=files))
    assert error.value.status_code == 422


@pytest.mark.parametrize("kind", ["file", "total", "body", "files", "fields", "header", "field"])
def test_multipart_limits_are_enforced_before_saving(monkeypatch, kind):
    storage = Storage()
    files = [("table.png", PNG, "image/png")]
    fields = [("task", "review"), ("conversation_id", "s")]
    if kind == "file":
        monkeypatch.setattr(module, "_MAX_FILE_BYTES", len(PNG) - 1)
    elif kind == "total":
        monkeypatch.setattr(module, "_MAX_TOTAL_BYTES", len(PNG))
        files *= 2
    elif kind == "body":
        monkeypatch.setattr(module, "_MAX_BODY_BYTES", 32)
    elif kind == "files":
        files *= 5
    elif kind == "fields":
        fields *= 3
    elif kind == "header":
        files = [("x" * 9000 + ".png", PNG, "image/png")]
    elif kind == "field":
        fields[0] = ("task", "x" * 128001)
    with pytest.raises(HTTPException) as error:
        prepare(request_for(files=files, fields=fields, declared="absent", chunk_size=17), storage)
    assert error.value.status_code == 413
    assert not storage.files


@pytest.mark.parametrize("declared,status", [("garbage", 400), (-1, 400), (10**20, 400), (50 * 1024 * 1024, 413)])
def test_invalid_or_oversized_content_length_is_rejected(declared, status):
    with pytest.raises(HTTPException) as error:
        prepare(request_for(declared=declared))
    assert error.value.status_code == status


def test_truncated_multipart_closes_spooled_upload_and_does_not_save(monkeypatch):
    created = []
    original = module._BoundedMultipart

    class TrackingParser(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created.append(self)

    monkeypatch.setattr(module, "_BoundedMultipart", TrackingParser)
    complete = request_for()

    async def scenario():
        body = await complete.body()
        request = request_for(raw=body[:-42], declared="absent")
        request.scope["headers"] = complete.scope["headers"]
        with pytest.raises(HTTPException) as error:
            await module.prepare_upload_message(request, Storage(), ocr_config=OCRConfig())
        assert error.value.status_code == 400

    asyncio.run(scenario())
    assert created[0]._files_to_close_on_error
    assert all(handle.closed for handle in created[0]._files_to_close_on_error)


@pytest.mark.parametrize("failure", ["disabled", "parser", "configuration"])
def test_parse_failure_preserves_original_and_emits_explicit_warning(monkeypatch, failure):
    if failure == "disabled":
        monkeypatch.setattr(ParsingConfig, "from_env", classmethod(lambda cls, **kwargs: ParsingConfig()))
    elif failure == "parser":
        def fail(*args):
            raise RuntimeError("private parser endpoint secret")
        monkeypatch.setattr(module, "_extract", fail)
    else:
        def fail(cls, **kwargs):
            raise ValueError("private configuration secret")
        monkeypatch.setattr(ParsingConfig, "from_env", classmethod(fail))
    storage = Storage()
    result = prepare(request_for(), storage)
    assert len(storage.files) == 1 and next(iter(storage.files.values())) == PNG
    assert result.files[0]["warnings"] and "text_path" not in result.files[0]
    content = result.context_messages[0]["content"]
    assert "No extracted text available" in content
    assert "secret" not in content


def test_extracted_context_and_sidecars_have_independent_per_file_and_total_bounds(monkeypatch):
    monkeypatch.setattr(module, "_extract", lambda attachment, config: ("x" * 20000, []))
    storage = Storage()
    result = prepare(request_for(files=[("file.png", PNG, "image/png")] * 4), storage)
    excerpts = [message["content"].split("Extracted text (may be incomplete):\n", 1)[1] for message in result.context_messages]
    assert [len(value) for value in excerpts[:3]] == [12000, 12000, 8000]
    assert excerpts[3] == "[No extracted text available.]"
    assert all(any("truncated" in warning for warning in item["warnings"]) for item in result.files)
    sidecars = [data for key, data in storage.files.items() if key[2].startswith("workspace/")]
    assert len(sidecars) == 4 and all(len(data) == 12000 for data in sidecars)


def test_storage_error_is_classified_without_exposing_provider_details():
    class Busy(Storage):
        def write_upload(self, *args, **kwargs):
            raise RecoverableToolError("private endpoint")

    with pytest.raises(HTTPException) as error:
        prepare(request_for(), Busy())
    assert error.value.status_code == 409
    assert "private endpoint" not in error.value.detail


def test_parent_cancellation_prevents_upload_before_storage_or_parser_start():
    storage = Storage()
    stopped = threading.Event()
    stopped.set()
    with use_execution_control(ExecutionControl(None, stopped)):
        with pytest.raises(ExecutionCancelled):
            prepare(request_for(), storage)
    assert not storage.files
    assert module._slots.acquire(blocking=False)
    assert module._slots.acquire(blocking=False)


def test_cancelled_await_keeps_slot_until_worker_exits_and_skips_later_stages(monkeypatch):
    started = threading.Event()
    release = threading.Event()
    worker_done = threading.Event()

    class BlockingStorage(Storage):
        def write_upload(self, *args, **kwargs):
            started.set()
            assert release.wait(3)
            worker_done.set()
            return super().write_upload(*args, **kwargs)

    storage = BlockingStorage()

    async def scenario():
        pending = asyncio.create_task(module.prepare_upload_message(request_for(), storage, ocr_config=OCRConfig()))
        assert await asyncio.to_thread(started.wait, 2)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert module._slots.acquire(blocking=False)
        assert not module._slots.acquire(blocking=False)
        with pytest.raises(HTTPException) as error:
            await module.prepare_upload_message(request_for(), Storage(), ocr_config=OCRConfig())
        assert error.value.status_code == 429
        module._slots.release()
        release.set()
        assert await asyncio.to_thread(worker_done.wait, 2)
        for _ in range(100):
            if module._slots.acquire(blocking=False):
                if module._slots.acquire(blocking=False):
                    module._slots.release()
                    module._slots.release()
                    return
                module._slots.release()
            await asyncio.sleep(0.01)
        raise AssertionError("Worker did not release its processing slot.")

    try:
        asyncio.run(scenario())
    finally:
        release.set()
    assert not storage.files


def test_upload_body_timeout_releases_slot_and_closes_partial_form(monkeypatch):
    monkeypatch.setattr(module, "_UPLOAD_SECONDS", 0.01)

    async def receive():
        await asyncio.sleep(1)
        return {"type": "http.request", "body": b"", "more_body": False}

    request = request_for()
    request = Request(request.scope, receive)
    with pytest.raises(HTTPException) as error:
        prepare(request)
    assert error.value.status_code == 408
    assert module._slots.acquire(blocking=False)
    assert module._slots.acquire(blocking=False)


def test_cancellation_during_extraction_is_not_downgraded_to_parse_warning(monkeypatch):
    def cancelled(*args):
        raise ExecutionCancelled("Stopped.")

    monkeypatch.setattr(module, "_extract", cancelled)
    with pytest.raises(ExecutionCancelled):
        prepare(request_for())


def test_sidecar_guest_error_preserves_original_without_advertising_a_nonexistent_text_path():
    class SidecarFailure(Storage):
        def execute(self, *args, **kwargs):
            return {"error": {"name": "OSError", "value": "private storage failure"}}

    result = prepare(request_for(), SidecarFailure())
    assert "text_path" not in result.files[0]
    assert any("could not be saved" in warning for warning in result.files[0]["warnings"])
    assert "Extracted attachment text" in result.context_messages[0]["content"]
    assert "private storage failure" not in str(result.files)



@pytest.mark.parametrize("platform", ["local", "sandbox"])
def test_sidecar_transport_failure_aborts_upload_after_real_manager_removes_vm(tmp_path, platform):
    class FailedSidecar(InMemorySandboxProvider):
        def execute(self, remote, operation, payload, timeout):
            if operation == "write_file":
                raise RuntimeError("private transport failure")
            result = super().execute(remote, operation, payload, timeout)
            if operation == "upload_file" and platform == "local":
                # A persistent host copy survives VM cleanup but cannot turn failure into success.
                (tmp_path / payload["path"]).write_bytes(payload["data"])
            return result

    provider = FailedSidecar()
    manager = SandboxManager(InMemorySandboxStore(), provider, start_reaper=False)
    try:
        with pytest.raises(HTTPException) as error:
            prepare(request_for(), manager)
        assert error.value.status_code == 409
        assert "private transport failure" not in str(error.value.detail)
        assert not provider.sandboxes
        assert manager.status("owner-1", session_id="conversation-1") is None
        retained = list(tmp_path.iterdir())
        if platform == "local":
            assert len(retained) == 1 and retained[0].read_bytes() == PNG
        else:
            assert not retained
    finally:
        manager.close()


def test_sidecar_cancellation_never_returns_attachment_receipts():
    class CancelledSidecar(Storage):
        def execute(self, *args, **kwargs):
            raise ExecutionCancelled("Stopped while saving extracted text.")

    with pytest.raises(ExecutionCancelled):
        prepare(request_for(), CancelledSidecar())


def test_multibyte_task_has_character_limit_without_earlier_ascii_sized_byte_limit():
    task = "\U0001f4da" * 32000
    result = prepare(request_for(fields=[("task", task), ("conversation_id", "s")]))
    assert result.task == task
    with pytest.raises(HTTPException) as error:
        prepare(request_for(fields=[("task", "x" * 32001), ("conversation_id", "s")]))
    assert error.value.status_code == 422


def test_duplicate_fields_are_rejected_instead_of_selecting_one_value():
    with pytest.raises(HTTPException) as error:
        prepare(request_for(fields=[("conversation_id", "s"), ("task", "one"), ("task", "two")]))
    assert error.value.status_code == 422


def test_parser_receives_pdf_bytes_without_calling_image_ocr(monkeypatch):
    seen = []

    class Parser:
        def parse(self, data, asset):
            seen.append((data, asset.media_type))
            return ParsedDocument(asset, "fake-pdf", "1", blocks=[ContentBlock("PDF text")])

    monkeypatch.setattr(module, "build_parser_registry", lambda config: ParserRegistry({"application/pdf": Parser()}))
    result = prepare(request_for(files=[("report.pdf", PDF, "application/pdf")]))
    assert seen == [(PDF, "application/pdf")]
    assert "PDF text" in result.context_messages[0]["content"]