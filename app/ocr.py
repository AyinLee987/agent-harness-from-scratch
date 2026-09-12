"""Preview uploaded image text without publishing unreviewed corpus documents."""

from __future__ import annotations

import asyncio
import threading
from contextvars import copy_context
from typing import Any, Dict, Optional

from fastapi import HTTPException, Request

from agent.rag.parsing.assets import InMemoryAssetStore
from agent.rag.parsing.projection import project_parsed_document
from agent.rag.parsing.paddle import PaddleOCRPendingJob
from .parsing_config import ParsingConfig
from .config import OCRConfig
from .rag_parsing import build_parser_registry, detect_media_type


_slots = threading.BoundedSemaphore(2)
_IMAGE_TYPES = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}


def extract_image(data: bytes, media_type: str, config: ParsingConfig) -> Dict[str, Any]:
    filename = "upload." + _IMAGE_TYPES[media_type]
    detected = detect_media_type(filename, data)
    store = InMemoryAssetStore(config.limits)
    asset = store.put(filename, detected, data)
    parsed = build_parser_registry(config).parse(data, asset)
    projection = project_parsed_document(parsed, limits=config.limits)
    return {
        "text": projection.text, "blocks": parsed.to_dict()["blocks"],
        "warnings": parsed.warnings, "requires_review": True,
        "parser": parsed.parser_name, "model": config.image.model,
        "source_sha256": asset.sha256, "published": False,
    }


async def upload_image(request: Request, *, ocr_config: Optional[OCRConfig] = None) -> Dict[str, Any]:
    """Accept a raw image body; credentials remain on the server."""
    try:
        config = ParsingConfig.from_env(ocr_config=ocr_config)
    except ValueError:
        raise HTTPException(503, "Image parsing configuration is invalid.") from None
    if config.image.provider == "disabled" or not config.allow_remote:
        raise HTTPException(503, "Image parsing is disabled. Configure an image parser and enable remote parsing.")
    media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media_type not in _IMAGE_TYPES:
        raise HTTPException(415, "Upload a PNG, JPEG, or WebP image.")
    if not _slots.acquire(blocking=False):
        raise HTTPException(429, "Image parsing is busy. Try again after the current image finishes.")
    worker_started = False
    try:
        declared = request.headers.get("content-length")
        if declared is not None:
            if not declared.isdecimal() or len(declared) > 20:
                raise HTTPException(400, "Invalid image content length.")
            if int(declared) > config.limits.max_file_bytes:
                raise HTTPException(413, "Image exceeds the configured file size limit.")
        body = bytearray()

        async def read_upload() -> None:
            async for part in request.stream():
                if len(body) + len(part) > config.limits.max_file_bytes:
                    raise HTTPException(413, "Image exceeds the configured file size limit.")
                body.extend(part)

        await asyncio.wait_for(read_upload(), timeout=config.limits.timeout_seconds)
        if not body:
            raise HTTPException(400, "The uploaded image is empty.")

        def execute() -> Dict[str, Any]:
            try:
                return extract_image(bytes(body), media_type, config)
            finally:
                # Client disconnects do not release a slot while OCR is running.
                _slots.release()

        task = asyncio.get_running_loop().run_in_executor(None, copy_context().run, execute)
        worker_started = True
        task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
        return await asyncio.shield(task)
    except asyncio.TimeoutError:
        raise HTTPException(408, "Image upload timed out.") from None
    except ValueError:
        raise HTTPException(422, "Image extraction could not produce valid complete text. Check the image and parser settings.") from None
    except PaddleOCRPendingJob as exc:
        raise HTTPException(504, {"message": "Image parsing timed out. The remote job may still finish; retain its ID before deciding to resubmit.", "job_id": exc.job_id}) from None
    except RuntimeError:
        raise HTTPException(502, "Image parsing service failed or timed out. Check the configured service and retry deliberately.") from None
    finally:
        if not worker_started:
            _slots.release()
