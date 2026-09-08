"""Keep optional OCR/ASR uploads explicit and isolate their untrusted results.

This is the project's ``http_json`` contract, not a universal vendor API:
POST multipart ``file`` (and optional ``model``), with a JSON ``blocks`` result.
Vendor-specific request/response formats need separate adapters. No file is sent
unless the caller explicitly enables remote parsing.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import re
import time
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

import httpx

from .base import validate_input
from .models import ContentBlock, ParseLimits, ParsedDocument, SourceAsset, SourceRegion


_PATH = re.compile(r"^/?[A-Za-z0-9._~!$&'()*+,;=@/-]*$")
_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:+/-]{0,99}$")
_BLOCK_TYPES = {"paragraph", "heading", "table", "image", "transcript", "caption", "list", "text"}


class HTTPDocumentParser:
    """An opt-in bounded HTTP adapter for a single image or audio family.

    ``endpoint`` is appended to ``base_url`` so a configured ``/v1`` prefix is
    preserved. Timeout bounds each network operation, not total wall-clock time;
    response streaming also checks elapsed time between network reads. It is not
    a process-level hard deadline; use a supervised worker for that guarantee.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        media_type_family: str = "image",
        endpoint: str = "/parse",
        allow_remote: bool = False,
        model: str = "",
        limits: ParseLimits = ParseLimits(),
        transport: Optional[httpx.BaseTransport] = None,
    ) -> None:
        if media_type_family not in {"image", "audio"}:
            raise ValueError("Remote parser supports only image or audio media families.")
        if not isinstance(allow_remote, bool):
            raise ValueError("Remote parsing opt-in must be a boolean.")
        if not isinstance(api_key, str) or len(api_key) > 8192 or any(ord(ch) < 32 or ord(ch) > 126 for ch in api_key):
            raise ValueError("Invalid remote parser authentication configuration.")
        if not isinstance(model, str) or len(model) > 200 or any(ord(ch) < 32 for ch in model):
            raise ValueError("Invalid remote parser model configuration.")
        self._url = _validated_url(base_url, endpoint)
        self._api_key = api_key
        self._family = media_type_family
        self._allow_remote = allow_remote
        self._model = model
        self._limits = limits
        self._transport = transport
        _validate_limits(limits)

    def parse(self, data: bytes, asset: SourceAsset) -> ParsedDocument:
        if not self._allow_remote:
            raise ValueError("Remote parsing is disabled; explicitly enable uploads before use.")
        _validate_asset(data, asset, self._family, self._limits)
        headers = {"Accept": "application/json", "Accept-Encoding": "identity"}
        if self._api_key:
            headers["Authorization"] = "Bearer " + self._api_key
        fields = {"model": self._model} if self._model else {}
        # Never forward the original filename: it may disclose local paths or
        # patient identifiers. Identity remains exclusively in the local asset.
        upload_name = "source.bin"
        deadline = time.monotonic() + self._limits.timeout_seconds
        try:
            with httpx.Client(
                transport=self._transport,
                timeout=httpx.Timeout(self._limits.timeout_seconds),
                follow_redirects=False,
                trust_env=False,
            ) as client:
                with client.stream(
                    "POST",
                    self._url,
                    headers=headers,
                    files={"file": (upload_name, data, asset.media_type)},
                    data=fields,
                ) as response:
                    if not 200 <= response.status_code < 300:
                        raise RuntimeError("Remote parser returned an unsuccessful HTTP status.")
                    if response.headers.get("content-encoding", "identity").lower().strip() not in {"", "identity"}:
                        raise RuntimeError("Remote parser returned an unsupported response encoding.")
                    content_type = response.headers.get("content-type", "").split(";", 1)[0].lower().strip()
                    if content_type != "application/json" and not (content_type.startswith("application/") and content_type.endswith("+json")):
                        raise RuntimeError("Remote parser did not return JSON.")
                    declared_size = response.headers.get("content-length")
                    if declared_size is not None:
                        if len(declared_size) > 20 or not declared_size.isdecimal() or int(declared_size) > self._limits.max_response_bytes:
                            raise RuntimeError("Remote parser response exceeds the configured byte limit.")
                    body = bytearray()
                    for chunk in response.iter_bytes():
                        if time.monotonic() > deadline:
                            raise RuntimeError("Remote parser exceeded its response deadline.")
                        if len(body) + len(chunk) > self._limits.max_response_bytes:
                            raise RuntimeError("Remote parser response exceeds the configured byte limit.")
                        body.extend(chunk)
        except httpx.HTTPError:
            # Provider exception strings can include credentials, URLs, and
            # response content; they must not become job errors or model text.
            raise RuntimeError("Remote parser request failed.") from None
        try:
            payload = json.loads(
                body, parse_constant=_reject_json_constant,
                parse_float=_json_float, object_pairs_hook=_unique_object,
            )
            result = _parse_payload(payload, asset, self._family, self._limits)
            identity = json.dumps([self._url, self._model, self._family, "http-json-v1"])
            result.metadata["configuration_fingerprint"] = hashlib.sha256(identity.encode("utf-8")).hexdigest()
            result.validate(self._limits)
            return result
        except (ValueError, TypeError, KeyError, OverflowError, RecursionError, UnicodeError):
            raise ValueError("Remote parser returned an invalid or oversized document payload.") from None


def _validated_url(base_url: str, endpoint: str) -> str:
    message = "Invalid remote parser URL configuration. Use HTTPS or an HTTP loopback address and a same-origin endpoint path."
    if not isinstance(base_url, str) or not isinstance(endpoint, str) or not base_url or not endpoint:
        raise ValueError(message)
    if len(base_url) > 2048 or len(endpoint) > 512 or any(ord(ch) <= 32 for ch in base_url):
        raise ValueError(message)
    try:
        parsed = urlsplit(base_url)
        port = parsed.port
        del port
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment:
            raise ValueError(message)
        if "?" in base_url or "#" in base_url or "\\" in base_url:
            raise ValueError(message)
        for path in (parsed.path, endpoint):
            if not _PATH.fullmatch(path) or "//" in path or any(part in {".", ".."} for part in path.split("/")):
                raise ValueError(message)
        if endpoint.startswith("//") or not endpoint.strip("/"):
            raise ValueError(message)
        if parsed.scheme == "http":
            try:
                loopback = ipaddress.ip_address(parsed.hostname).is_loopback
            except ValueError:
                loopback = parsed.hostname.lower() == "localhost"
            if not loopback:
                raise ValueError(message)
    except ValueError:
        raise ValueError(message) from None
    return base_url.rstrip("/") + "/" + endpoint.lstrip("/")


def _validate_limits(limits: ParseLimits) -> None:
    for name in ("max_file_bytes", "max_pages", "max_output_chars", "max_blocks", "max_response_bytes"):
        value = getattr(limits, name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("Remote parser limits must be positive integers.")
    timeout = limits.timeout_seconds
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Remote parser timeout must be finite and positive.")


def _validate_asset(data: bytes, asset: SourceAsset, family: str, limits: ParseLimits) -> None:
    validate_input(data, asset, limits)
    if not isinstance(data, bytes) or not data or len(data) > limits.max_file_bytes:
        raise ValueError("Remote parser input is empty or exceeds the configured byte limit.")
    if not isinstance(asset.media_type, str) or not re.fullmatch(family + r"/[a-zA-Z0-9.+-]+", asset.media_type):
        raise ValueError("Remote parser input does not match its configured media family.")


def _reject_json_constant(value: str) -> None:
    raise ValueError("Non-finite JSON number.")


def _json_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Non-finite JSON number.")
    return result


def _unique_object(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Ambiguous duplicate JSON field.")
        result[key] = value
    return result


def _text(value: Any, maximum: int, *, nonempty: bool = False) -> str:
    if not isinstance(value, str) or len(value) > maximum or (nonempty and not value.strip()) or "\x00" in value:
        raise ValueError("Invalid bounded text field.")
    value.encode("utf-8", errors="strict")
    return value


def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 or value > 1_000_000_000:
        raise ValueError("Invalid source coordinate.")
    return float(value)


def _region(row: Any, limits: ParseLimits) -> SourceRegion:
    if not isinstance(row, dict):
        raise ValueError("Invalid source region.")
    page = row.get("page")
    if page is not None and (isinstance(page, bool) or not isinstance(page, int) or page < 1 or page > limits.max_pages):
        raise ValueError("Invalid source page.")
    bbox = row.get("bbox")
    if bbox is not None:
        if not isinstance(bbox, list) or len(bbox) != 4 or page is None:
            raise ValueError("Invalid source bounding box.")
        bbox = [_number(value) for value in bbox]
        if bbox[2] < bbox[0] or bbox[3] < bbox[1]:
            raise ValueError("Invalid source bounding box order.")
    start = row.get("start_seconds")
    end = row.get("end_seconds")
    if (start is None) != (end is None):
        raise ValueError("Incomplete source time range.")
    if start is not None:
        start, end = _number(start), _number(end)
        if end < start:
            raise ValueError("Invalid source time order.")
    if page is None and start is None:
        raise ValueError("Source region has no location.")
    return SourceRegion(page=page, bbox=bbox, start_seconds=start, end_seconds=end)


def _parse_payload(payload: Any, asset: SourceAsset, family: str, limits: ParseLimits) -> ParsedDocument:
    if not isinstance(payload, dict):
        raise ValueError("Invalid document.")
    rows = payload.get("blocks")
    if not isinstance(rows, list) or not rows or len(rows) > limits.max_blocks:
        raise ValueError("Invalid block count.")
    version = _text(payload.get("parser_version", "unspecified"), 100, nonempty=True)
    if not _LABEL.fullmatch(version):
        raise ValueError("Invalid parser version label.")
    warnings = payload.get("warnings", [])
    if not isinstance(warnings, list) or len(warnings) > 100:
        raise ValueError("Invalid warnings.")
    warnings = [_text(item, 1000, nonempty=True) for item in warnings]
    blocks: List[ContentBlock] = []
    text_count = 0
    needs_image_warning = False
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError("Invalid block.")
        text = _text(row.get("text"), limits.max_output_chars, nonempty=True)
        text_count += len(text)
        if text_count > limits.max_output_chars:
            raise ValueError("Output text exceeds limit.")
        block_type = row.get("block_type", "transcript" if family == "audio" else "paragraph")
        if not isinstance(block_type, str) or block_type not in _BLOCK_TYPES:
            raise ValueError("Invalid block type.")
        section_path = row.get("section_path", [])
        if not isinstance(section_path, list) or len(section_path) > 32:
            raise ValueError("Invalid section path.")
        section_path = [_text(part, 500, nonempty=True) for part in section_path]
        source_regions = row.get("source_regions", [])
        if not isinstance(source_regions, list) or len(source_regions) > min(limits.max_pages, 200):
            raise ValueError("Invalid source regions.")
        # Missing provenance must not turn a generated image description into
        # purported OCR. An explicit provider label is retained, not verified.
        method = _text(row.get("extraction_method", "asr" if family == "audio" else "image_unverified"), 100, nonempty=True)
        if not _LABEL.fullmatch(method):
            raise ValueError("Invalid extraction method.")
        if family == "image" and (method == "image_unverified" or block_type in {"caption", "image"}):
            needs_image_warning = True
        blocks.append(ContentBlock(
            text=text,
            block_type=block_type,
            block_id=hashlib.sha256(f"{asset.asset_id}:{index}".encode()).hexdigest()[:12],
            section_path=section_path,
            source_regions=[_region(item, limits) for item in source_regions],
            extraction_method=method,
            metadata={},
        ))
    if needs_image_warning:
        warnings.append(
            "Image content is unverified; compare it with the original image. "
            "Provider-declared extraction methods are not independent verification."
        )
    # Arbitrary provider metadata is intentionally not persisted. In particular,
    # a provider cannot replace identity, local storage paths, or review state.
    result = ParsedDocument(
        asset=deepcopy(asset),
        parser_name="http_json_" + family,
        parser_version="http-json-v1/" + version,
        blocks=blocks,
        warnings=warnings,
        requires_review=True,
        metadata={},
    )
    result.validate(limits)
    return result
