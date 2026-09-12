"""Translate PaddleOCR's asynchronous jobs into bounded, reviewable source blocks."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from copy import deepcopy
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

import httpx

from ...execution_control import check_execution_control
from ...observability import get_logger, log_event
from .base import validate_input
from .models import ContentBlock, ParsedDocument, ParseLimits, SourceAsset
from .remote import _region, _reject_json_constant, _unique_object, _validated_url

logger = get_logger(__name__)


class PaddleOCRPendingJob(RuntimeError):
    def __init__(self, job_id: Optional[str]) -> None:
        super().__init__("PaddleOCR parsing timed out; an already submitted remote job may still finish.")
        self.job_id = job_id


class _HTMLTable(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: List[List[str]] = []
        self.cell: Optional[List[str]] = None
        self.complex = False
        self.has_header = False
        self.in_row = False

    def handle_starttag(self, tag: str, attrs: List[Any]) -> None:
        if tag == "tr":
            self.complex |= self.in_row or self.cell is not None
            self.in_row = True
            self.rows.append([])
        elif tag in {"td", "th"}:
            self.complex |= not self.in_row or self.cell is not None
            self.has_header |= tag == "th" and len(self.rows) == 1
            self.complex |= any(key in {"rowspan", "colspan"} and value != "1" for key, value in attrs)
            self.cell = []
        elif tag == "br" and self.cell is not None:
            self.cell.append(" ")

    def handle_data(self, data: str) -> None:
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "tr":
            self.complex |= not self.in_row or self.cell is not None
            self.in_row = False
        if tag in {"td", "th"} and self.cell is not None:
            if not self.rows:
                self.complex = True
                self.rows.append([])
            value = " ".join("".join(self.cell).split())
            # Escape backslashes first so literal pipes cannot acquire even escape parity.
            self.rows[-1].append(value.replace("\\", "\\\\").replace("|", "\\|"))
            self.cell = None


def _table_text(text: str, warnings: List[str]) -> str:
    if "<table" not in text.lower():
        return text
    def convert(match: re.Match) -> str:
        parser = _HTMLTable()
        source = match.group()
        parser.feed(source)
        if (source.lower().count("<table") != 1 or parser.complex or parser.in_row or parser.cell is not None
            or not parser.rows or not parser.rows[0] or any(len(row) != len(parser.rows[0]) for row in parser.rows)):
            raise ValueError("PaddleOCR returned a merged or irregular HTML table; review and convert it explicitly before ingestion.")
        if not parser.has_header:
            warnings.append("Table header inferred from its first row; verify against the original image.")
        rows = ["| " + " | ".join(row) + " |" for row in parser.rows]
        rows.insert(1, "| " + " | ".join("---" for _ in parser.rows[0]) + " |")
        return "\n\n" + "\n".join(rows) + "\n\n"
    result = re.sub(r"<table\b[^>]*>.*?</table\s*>", convert, text, flags=re.I | re.S)
    if "<table" in result.lower():
        raise ValueError("PaddleOCR returned an incomplete HTML table.")
    return result.strip()


class PaddleOCRParser:
    def __init__(
        self, base_url: str, api_key: str, *, model: str,
        allow_remote: bool = False, limits: ParseLimits = ParseLimits(),
        transport: Optional[httpx.BaseTransport] = None,
        options: Optional[Dict[str, bool]] = None,
    ) -> None:
        path = "/api/v2/ocr/jobs"
        root = base_url.rstrip("/")
        self.url = _validated_url(root[:-len(path)] if root.endswith(path) else root, path)
        if not api_key or any(ord(char) < 32 or ord(char) > 126 for char in api_key) or len(api_key) > 8192:
            raise ValueError("PaddleOCR requires a valid parser API key.")
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", model):
            raise ValueError("PaddleOCR requires an explicit model name.")
        self.api_key = api_key
        self.model = model
        self.allow_remote = allow_remote
        self.limits = limits
        self.transport = transport
        self.options = dict(options or {})
        if any(key not in {"useDocOrientationClassify", "useDocUnwarping", "useTextlineOrientation", "useChartRecognition"}
               or type(value) is not bool for key, value in self.options.items()):
            raise ValueError("PaddleOCR options must contain supported boolean image-processing settings.")

    def parse(self, data: bytes, asset: SourceAsset) -> ParsedDocument:
        if not self.allow_remote:
            raise ValueError("Remote parsing is disabled; explicitly enable uploads before use.")
        validate_input(data, asset, self.limits)
        if asset.media_type not in {"image/png", "image/jpeg", "image/webp"}:
            raise ValueError("PaddleOCR image parsing supports PNG, JPEG, and WebP.")
        deadline = time.monotonic() + self.limits.timeout_seconds
        job_id: Optional[str] = None

        def remaining() -> float:
            check_execution_control()
            value = deadline - time.monotonic()
            if value <= 0:
                raise PaddleOCRPendingJob(job_id)
            return value

        def request(client: httpx.Client, method: str, url: str, *, authenticated: bool = True, **kwargs: Any) -> bytes:
            headers = {"Accept-Encoding": "identity"}
            if authenticated:
                headers["Authorization"] = "Bearer " + self.api_key
            with client.stream(method, url, headers=headers, timeout=remaining(), **kwargs) as response:
                if not 200 <= response.status_code < 300:
                    raise RuntimeError(f"PaddleOCR request failed with HTTP {response.status_code}.")
                if response.headers.get("content-encoding", "identity").lower() not in {"identity", ""}:
                    raise RuntimeError("PaddleOCR returned unsupported response encoding.")
                body = bytearray()
                for part in response.iter_bytes():
                    remaining()
                    if len(body) + len(part) > self.limits.max_response_bytes:
                        raise ValueError("PaddleOCR response exceeds max_response_bytes.")
                    body.extend(part)
                remaining()
                return bytes(body)

        def envelope(body: bytes) -> Dict[str, Any]:
            payload = json.loads(body, parse_constant=_reject_json_constant, object_pairs_hook=_unique_object)
            if not isinstance(payload, dict) or payload.get("code") != 0 or not isinstance(payload.get("data"), dict):
                raise RuntimeError("PaddleOCR returned an unsuccessful or invalid job response.")
            return payload["data"]

        try:
            with httpx.Client(transport=self.transport, follow_redirects=False, trust_env=False) as client:
                suffix = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}[asset.media_type]
                submitted = envelope(request(client, "POST", self.url,
                    data={"model": self.model, "optionalPayload": json.dumps(self.options)},
                    files={"file": ("source." + suffix, data, asset.media_type)}))
                job_id = submitted.get("jobId")
                if not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", job_id):
                    raise ValueError("PaddleOCR returned an invalid job identifier.")
                log_event(logger, logging.INFO, "rag.image.job.submitted", job_id=job_id, model=self.model)
                interval = 1.0
                previous_state = None
                while True:
                    status = envelope(request(client, "GET", self.url + "/" + job_id))
                    state = status.get("state")
                    if state != previous_state:
                        log_event(logger, logging.INFO, "rag.image.job.progress", job_id=job_id, state=state if state in {"done", "failed", "pending", "running"} else "unknown")
                        previous_state = state
                    if state == "done":
                        break
                    if state == "failed":
                        raise RuntimeError("PaddleOCR job failed; no partial result was accepted.")
                    if state not in {"pending", "running"}:
                        raise ValueError("PaddleOCR returned an unknown job state.")
                    time.sleep(min(interval, remaining()))
                    interval = min(5.0, interval * 1.5)
                result_url = status.get("resultUrl", {}).get("jsonUrl")
                parsed_url = urlsplit(result_url)
                origin = urlsplit(self.url)
                if (parsed_url.scheme != "https" or not parsed_url.hostname or parsed_url.username or parsed_url.password
                    or parsed_url.port not in {None, 443} or parsed_url.fragment
                    or not (parsed_url.hostname.endswith(".bcebos.com") or parsed_url.netloc == origin.netloc)):
                    raise ValueError("PaddleOCR returned an untrusted result URL.")
                raw = request(client, "GET", result_url, authenticated=False)
                records = [json.loads(line, parse_constant=_reject_json_constant, object_pairs_hook=_unique_object) for line in raw.splitlines() if line.strip()]
                result = self._normalize(records, asset)
                remaining()
                return result
        except httpx.TimeoutException:
            raise PaddleOCRPendingJob(job_id) from None
        except httpx.HTTPError:
            raise RuntimeError("PaddleOCR network request failed; credentials and provider details were omitted.") from None
        except (KeyError, TypeError, json.JSONDecodeError, UnicodeError, AttributeError, RecursionError):
            raise ValueError("PaddleOCR returned a malformed result payload.") from None

    def _normalize(self, records: List[Any], asset: SourceAsset) -> ParsedDocument:
        blocks: List[ContentBlock] = []
        warnings = ["Image extraction requires review: verify text, table headers, units, and omissions against the original."]
        page_number = 0

        def add(text: str, kind: str, page: int, box: Any = None, method: str = "ocr") -> None:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("PaddleOCR returned an empty or invalid text block.")
            if len(blocks) >= self.limits.max_blocks or len(text) > self.limits.max_output_chars:
                raise ValueError("PaddleOCR output exceeds parsing limits.")
            if "<table" in text.lower():
                text = _table_text(text, warnings)
                kind = "table"
            region = _region({"page": page, **({"bbox": box} if box is not None else {})}, self.limits)
            blocks.append(ContentBlock(text=text, block_type=kind,
                block_id=hashlib.sha256(f"{asset.sha256}:{len(blocks)}".encode()).hexdigest()[:12],
                source_regions=[region], extraction_method=method))

        for record in records:
            if record.get("errorCode", 0) != 0:
                raise ValueError("PaddleOCR returned an unsuccessful page result.")
            result = record["result"]
            if "layoutParsingResults" in result:
                for page in result["layoutParsingResults"]:
                    page_number += 1
                    parsed = page.get("prunedResult") or {}
                    regions = parsed.get("parsing_res_list")
                    if regions:
                        for block in regions:
                            label = block.get("block_label", "text")
                            kind = "table" if label == "table" else "text"
                            add(block["block_content"], kind, page_number, block.get("block_bbox"), "ocr_document_unverified")
                    else:
                        add(page["markdown"]["text"], "markdown", page_number, method="ocr_document_unverified")
            elif "ocrResults" in result:
                warnings.append("OCR returned text lines, not verified table cell structure.")
                for page in result["ocrResults"]:
                    page_number += 1
                    parsed = page["prunedResult"]
                    texts = parsed["rec_texts"]
                    boxes = parsed.get("rec_boxes")
                    if not isinstance(texts, list) or boxes is not None and len(boxes) != len(texts):
                        raise ValueError("PaddleOCR text and coordinate counts disagree.")
                    for index, text in enumerate(texts):
                        add(text, "text", page_number, boxes[index] if boxes is not None else None)
            else:
                raise ValueError("PaddleOCR result has no recognized OCR or document layout payload.")
        if not blocks:
            raise ValueError("PaddleOCR returned no extracted text.")
        output = ParsedDocument(deepcopy(asset), "paddleocr", "jobs-v1/" + self.model, blocks,
            list(dict.fromkeys(warnings)), True,
            {"configuration_fingerprint": hashlib.sha256(json.dumps([self.url, self.model, self.options, "jobs-v1"], sort_keys=True).encode()).hexdigest()})
        output.validate(self.limits)
        return output
