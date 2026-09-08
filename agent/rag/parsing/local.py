"""Local extraction never silently sends scans to a remote OCR service."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import multiprocessing
import queue
import threading
import time
from copy import deepcopy
from io import BytesIO
from typing import Any, Dict, List, Optional

from .base import validate_input
from .models import ContentBlock, ParsedDocument, ParseLimits, SourceAsset, SourceRegion


class LocalTextParser:
    def __init__(self, limits: ParseLimits = ParseLimits()) -> None:
        self.limits = limits

    def parse(self, data: bytes, asset: SourceAsset) -> ParsedDocument:
        validate_input(data, asset, self.limits)
        if asset.media_type not in ("text/plain", "text/markdown"):
            raise ValueError("LocalTextParser supports text/plain and text/markdown only.")
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("Text documents must be valid UTF-8; lossy decoding is disabled.") from exc
        if "\x00" in text:
            raise ValueError("Text input contains binary NUL bytes.")
        if not text.strip():
            raise ValueError("Cannot parse an empty text document.")
        result = ParsedDocument(
            asset=deepcopy(asset), parser_name="local-text", parser_version="1",
            blocks=[ContentBlock(
                text=text, block_id=_block_id(asset, "text"),
                block_type="markdown" if asset.media_type == "text/markdown" else "text",
            )],
        )
        result.validate(self.limits)
        return result


class PypdfParser:
    """A killable worker bounds elapsed time, not Windows process memory.

    Text extraction cannot certify medical tables or discover OCR mistakes.
    Every PDF therefore requires review, including apparently clean text PDFs.
    """

    def __init__(self, limits: ParseLimits = ParseLimits()) -> None:
        self.limits = limits

    def parse(self, data: bytes, asset: SourceAsset) -> ParsedDocument:
        validate_input(data, asset, self.limits)
        if asset.media_type != "application/pdf" or b"%PDF-" not in data[:1024]:
            raise ValueError("PypdfParser requires a PDF file with a PDF header.")
        if importlib.util.find_spec("pypdf") is None:
            raise RuntimeError("Local PDF parsing requires pypdf; install requirements-parsing.txt.")
        payload = _run_pdf_worker(data, asset, self.limits)
        result = ParsedDocument.from_dict(payload, self.limits)
        if result.asset != asset:
            raise RuntimeError("Local PDF worker changed the source asset.")
        return result


def _block_id(asset: SourceAsset, locator: str) -> str:
    return hashlib.sha256(f"{asset.sha256}:{locator}".encode("utf-8")).hexdigest()[:12]


def _run_pdf_worker(data: bytes, asset: SourceAsset, limits: ParseLimits) -> Dict[str, Any]:
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_pdf_worker, args=(sender, data, asset, limits), daemon=True)
    responses: queue.Queue[Any] = queue.Queue(maxsize=1)
    started = False
    reader: Optional[threading.Thread] = None
    deadline = time.monotonic() + limits.timeout_seconds

    def receive() -> None:
        try:
            responses.put(receiver.recv_bytes(maxlength=limits.max_response_bytes))
        except (EOFError, OSError) as exc:
            responses.put(exc)

    try:
        process.start()
        started = True
        sender.close()
        # A partial pipe write must remain subject to the extraction deadline.
        reader = threading.Thread(target=receive, daemon=True)
        reader.start()
        remaining = max(0.0, deadline - time.monotonic())
        try:
            response = responses.get(timeout=remaining)
        except queue.Empty as exc:
            raise RuntimeError("Local PDF parsing exceeded timeout_seconds; its worker was stopped.") from exc
        if isinstance(response, Exception):
            raise RuntimeError("Local PDF worker failed or exceeded max_response_bytes.") from response
        payload = json.loads(response)
        if "error" in payload:
            if payload.get("kind") == "dependency":
                raise RuntimeError(payload["error"])
            raise ValueError(payload["error"])
        return payload
    finally:
        sender.close()
        if started:
            process.join(timeout=0.1)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1.0)
            if process.is_alive():
                process.kill()
                process.join(timeout=1.0)
        receiver.close()
        if reader is not None:
            reader.join(timeout=0.2)
        if started and not process.is_alive():
            process.close()


def _pdf_worker(sender: Any, data: bytes, asset: SourceAsset, limits: ParseLimits) -> None:
    try:
        try:
            result = _extract_pdf(data, asset, limits)
            payload = result.to_dict()
        except ImportError:
            payload = {"kind": "dependency", "error": "Local PDF parsing requires pypdf >= 6.18; install requirements-parsing.txt."}
        except ValueError as exc:
            # Third-party exceptions may contain document content or filenames.
            message = str(exc)
            allowed = (
                "Encrypted PDFs", "PDF page count", "PDF contains no pages",
                "PDF page ", "Parsed text exceeds", "PDF image inspection",
                "Parsed document exceeds", "blocks must be a list",
            )
            payload = {"error": message[:300] if message.startswith(allowed) else "PDF extraction rejected the input or exceeded parsing limits."}
        except Exception:
            payload = {"error": "PDF extraction failed; no partial result was accepted."}
        encoded = json.dumps(payload, ensure_ascii=True, allow_nan=False).encode("ascii")
        if len(encoded) > limits.max_response_bytes:
            encoded = b'{"error":"Parsed document exceeds max_response_bytes."}'
        sender.send_bytes(encoded)
    finally:
        sender.close()


def _extract_pdf(data: bytes, asset: SourceAsset, limits: ParseLimits) -> ParsedDocument:
    from pypdf import PdfReader, __version__, apply_configuration

    stream_limit = min(limits.max_file_bytes, max(64 * 1024, limits.max_output_chars * 16))
    # Codec limits reduce decompression amplification, but are not a RAM quota.
    # Hostile uploads still require an OS/container sandbox in production.
    with apply_configuration(
        maximum_declared_stream_length=stream_limit,
        array_based_stream_maximum_output_length=stream_limit,
        zlib_maximum_output_length=stream_limit,
        lzw_maximum_output_length=stream_limit,
        run_length_maximum_output_length=stream_limit,
        jbig2_maximum_output_length=stream_limit,
        image_maximum_buffer_size=stream_limit,
        page_tree_maximum_entries=max(limits.max_pages * 4, 32),
        page_tree_maximum_depth=32,
        xform_maximum_invocations_per_extraction=100,
        jbig2dec_binary=None,
    ):
        reader = PdfReader(BytesIO(data), strict=True)
        if reader.is_encrypted:
            raise ValueError("Encrypted PDFs are not accepted; provide an explicitly decrypted copy.")
        page_count = len(reader.pages)
        if not page_count:
            raise ValueError("PDF contains no pages.")
        if page_count > limits.max_pages:
            raise ValueError("PDF page count exceeds max_pages.")
        blocks: List[ContentBlock] = []
        warnings = ["Local PDF text extraction does not perform OCR or preserve medical table relationships; review the original before publishing."]
        empty_pages = []
        total_chars = 0
        for page_number, page in enumerate(reader.pages, start=1):
            contents = page.get_contents()
            content_bytes = contents.get_data() if contents is not None else b""
            if len(content_bytes) > stream_limit:
                raise ValueError(f"PDF page {page_number} exceeds the decoded content-stream budget.")
            has_images = _has_images(page.get("/Resources")) or b" BI" in content_bytes or content_bytes.startswith(b"BI")
            if has_images:
                warnings.append(f"PDF page {page_number} contains images; their contents were not OCR-parsed.")
            text = page.extract_text() or ""
            total_chars += len(text)
            if total_chars > limits.max_output_chars:
                raise ValueError("Parsed text exceeds max_output_chars.")
            if not text.strip():
                empty_pages.append(page_number)
                warnings.append(f"PDF page {page_number} has no extractable text; it may be blank or require OCR.")
                continue
            if len(blocks) >= limits.max_blocks:
                raise ValueError("blocks must be a list within max_blocks.")
            blocks.append(ContentBlock(
                text=text, block_id=_block_id(asset, f"page:{page_number}"),
                source_regions=[SourceRegion(page=page_number)],
                metadata={"contains_images": has_images},
            ))
        result = ParsedDocument(
            asset=deepcopy(asset), parser_name="pypdf", parser_version=f"{__version__}/native-pages-v1",
            blocks=blocks, warnings=warnings, requires_review=True,
            metadata={
                "page_count": page_count, "empty_pages": empty_pages,
                "ocr_performed": False, "layout_preserved": False,
                "content_stream_limit_bytes": stream_limit,
            },
        )
        result.validate(limits)
        return result


def _has_images(resources: Any) -> bool:
    pending = [(resources, 0)]
    seen = set()
    visited = 0
    while pending:
        raw_resources, depth = pending.pop()
        if raw_resources is None:
            continue
        visited += 1
        if visited > 100 or depth > 8:
            raise ValueError("PDF image inspection exceeded its resource nesting budget.")
        resolved = raw_resources.get_object()
        objects = resolved.get("/XObject")
        if objects is None:
            continue
        for value in objects.get_object().values():
            item = value.get_object()
            if id(item) in seen:
                continue
            seen.add(id(item))
            visited += 1
            if visited > 100:
                raise ValueError("PDF image inspection exceeded its resource nesting budget.")
            if item.get("/Subtype") == "/Image":
                return True
            if item.get("/Subtype") == "/Form":
                pending.append((item.get("/Resources"), depth + 1))
    return False
