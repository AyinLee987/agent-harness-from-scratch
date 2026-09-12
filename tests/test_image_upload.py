"""Uploaded images are bounded previews, never implicit corpus publications."""

from __future__ import annotations

import asyncio
import threading
from typing import AsyncIterator, Dict, Optional

import pytest
from fastapi import HTTPException

from app import ocr
from agent.rag.parsing import InMemoryDocumentParser, ParserRegistry


class Request:
    def __init__(self, body: bytes = b"image", media_type: str = "image/png", headers: Optional[Dict[str, str]] = None) -> None:
        self.headers = {"content-type": media_type, **(headers or {})}
        self.body = body

    async def stream(self) -> AsyncIterator[bytes]:
        yield self.body


@pytest.fixture
def enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_IMAGE_PARSER_PROVIDER", "http_json")
    monkeypatch.setenv("RAG_ALLOW_REMOTE_PARSING", "1")
    monkeypatch.setenv("RAG_PARSE_MAX_FILE_BYTES", "100")
    monkeypatch.setattr(ocr, "_slots", threading.BoundedSemaphore(1))


def test_upload_routes_bytes_to_configured_parser_and_only_returns_preview(monkeypatch: pytest.MonkeyPatch, enabled: None) -> None:
    from agent.rag.parsing.models import ContentBlock, ParsedDocument, SourceAsset
    parser = InMemoryDocumentParser(ParsedDocument(SourceAsset("x", "image/png", "a" * 64, 1), "fake", "1", [ContentBlock("| Task | Days |\n| --- | --- |\n| Alpha | 2.5 |", block_type="table")], requires_review=True))
    monkeypatch.setattr(ocr, "build_parser_registry", lambda config: ParserRegistry({"image/png": parser}))
    output = asyncio.run(ocr.upload_image(Request(b"\x89PNG\r\n\x1a\nfixture")))
    assert "Alpha" in output["text"] and "2.5" in output["text"]
    assert output["requires_review"] and not output["published"]
    assert len(parser.calls) == 1


@pytest.mark.parametrize("upload,status", [(Request(b"x" * 101), 413), (Request(b"x", headers={"content-length": "101"}), 413), (Request(b""), 400), (Request(media_type="application/pdf"), 415)])
def test_invalid_uploads_never_call_the_service(monkeypatch: pytest.MonkeyPatch, enabled: None, upload: Request, status: int) -> None:
    monkeypatch.setattr(ocr, "extract_image", lambda *args: pytest.fail("Unexpected OCR request"))
    with pytest.raises(HTTPException) as error:
        asyncio.run(ocr.upload_image(upload))
    assert error.value.status_code == status
    assert ocr._slots.acquire(blocking=False)
    ocr._slots.release()


def test_disabled_remote_parsing_is_rejected_before_upload(monkeypatch: pytest.MonkeyPatch, enabled: None) -> None:
    monkeypatch.setenv("RAG_ALLOW_REMOTE_PARSING", "0")
    with pytest.raises(HTTPException) as error:
        asyncio.run(ocr.upload_image(Request()))
    assert error.value.status_code == 503


def test_provider_errors_do_not_expose_credentials(monkeypatch: pytest.MonkeyPatch, enabled: None) -> None:
    def fail(*args):
        raise RuntimeError("private-provider-token")
    monkeypatch.setattr(ocr, "extract_image", fail)
    with pytest.raises(HTTPException) as error:
        asyncio.run(ocr.upload_image(Request()))
    assert error.value.status_code == 502
    assert "private-provider-token" not in str(error.value.detail)


def test_disconnected_client_keeps_capacity_until_worker_returns(monkeypatch: pytest.MonkeyPatch, enabled: None) -> None:
    entered, release = threading.Event(), threading.Event()
    def extract(*args):
        entered.set()
        assert release.wait(5)
        return {"text": "done"}
    monkeypatch.setattr(ocr, "extract_image", extract)
    async def scenario():
        task = asyncio.create_task(ocr.upload_image(Request()))
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            with pytest.raises(HTTPException) as error:
                await ocr.upload_image(Request())
            assert error.value.status_code == 429
        finally:
            release.set()
    asyncio.run(scenario())
    assert ocr._slots.acquire(blocking=False)
    ocr._slots.release()


def test_executor_submission_failure_releases_capacity(monkeypatch: pytest.MonkeyPatch, enabled: None) -> None:
    async def scenario() -> None:
        def fail(*args: object) -> None:
            raise RuntimeError("Executor is shutting down")
        monkeypatch.setattr(asyncio.get_running_loop(), "run_in_executor", fail)
        with pytest.raises(HTTPException) as error:
            await ocr.upload_image(Request())
        assert error.value.status_code == 502
        assert ocr._slots.acquire(blocking=False)
        ocr._slots.release()
    asyncio.run(scenario())


def test_pending_remote_job_is_exposed_as_retryable_timeout(monkeypatch: pytest.MonkeyPatch, enabled: None) -> None:
    def pending(*args: object) -> None:
        raise ocr.PaddleOCRPendingJob("job-pending")
    monkeypatch.setattr(ocr, "extract_image", pending)
    with pytest.raises(HTTPException) as error:
        asyncio.run(ocr.upload_image(Request()))
    assert error.value.status_code == 504
    assert error.value.detail["job_id"] == "job-pending"


def test_slow_upload_times_out_and_releases_admission(monkeypatch: pytest.MonkeyPatch, enabled: None) -> None:
    class SlowRequest(Request):
        async def stream(self) -> AsyncIterator[bytes]:
            await asyncio.sleep(1)
            yield self.body
    monkeypatch.setenv("RAG_PARSE_TIMEOUT_SECONDS", "0.01")
    monkeypatch.setattr(ocr, "extract_image", lambda *args: pytest.fail("Unexpected OCR request"))
    with pytest.raises(HTTPException) as error:
        asyncio.run(ocr.upload_image(SlowRequest()))
    assert error.value.status_code == 408
    assert ocr._slots.acquire(blocking=False)
    ocr._slots.release()


def test_server_upload_passes_startup_ocr_config(monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace
    from app import server
    from app.config import OCRConfig
    expected = OCRConfig(480)
    monkeypatch.setattr(server, "CONFIG", replace(server.CONFIG, ocr=expected))
    async def capture(request: Request, *, ocr_config: OCRConfig) -> dict:
        assert ocr_config is expected
        return {"text": "preview"}
    monkeypatch.setattr(server, "upload_image", capture)
    assert asyncio.run(server.parse_uploaded_image(Request())) == {"text": "preview"}
