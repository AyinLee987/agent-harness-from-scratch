"""Expose request-scoped retrieval diagnostics without changing model context."""

from __future__ import annotations

import json
import math
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple
from urllib.parse import urlsplit

from .models import Evidence, EvidenceBundle, EvidenceContext

_MAX_TEXT_CHARS = 8000
_MAX_CANDIDATES = 60
_MAX_EVIDENCE = 16
_MAX_DELIVERY_IDS = 60
_MAX_SOURCE_SPANS = 64
_MAX_PAYLOAD_BYTES = 256 * 1024
_OBSERVER: ContextVar[Optional[Tuple[Callable[[Dict[str, Any]], None], str]]] = ContextVar(
    "rag_trace_observer", default=None,
)
_ORIGIN: ContextVar[str] = ContextVar("rag_trace_origin", default="unknown")
_DEFERRED: ContextVar[bool] = ContextVar("rag_trace_deferred", default=False)


@contextmanager
def capture_retrieval_trace(
    observer: Callable[[Dict[str, Any]], None], *, agent_name: str = "leader",
) -> Iterator[None]:
    """Bind one observer to the current request, including copied async contexts."""
    token = _OBSERVER.set((observer, agent_name))
    try:
        yield
    finally:
        _OBSERVER.reset(token)


@contextmanager
def retrieval_origin(origin: str) -> Iterator[None]:
    """Distinguish initial context retrieval from an explicit tool search."""
    token = _ORIGIN.set(origin)
    try:
        yield
    finally:
        _ORIGIN.reset(token)


@contextmanager
def defer_retrieval_trace() -> Iterator[None]:
    """Let an adapter finish budget selection before emitting one delivery trace.

    Suppressed events are not queued or replayed. The adapter explicitly emits
    its completed context after leaving this scope, while its origin is bound.
    """
    token = _DEFERRED.set(True)
    try:
        yield
    finally:
        _DEFERRED.reset(token)


def emit_retrieval_trace(bundle: EvidenceBundle, context: Optional[EvidenceContext] = None) -> None:
    """Emit at most once per logical retrieval; diagnostics never block an answer."""
    if _DEFERRED.get():
        return
    binding = _OBSERVER.get()
    if binding is None:
        return
    observer, agent_name = binding
    try:
        observer(_build_payload(bundle, agent_name, _ORIGIN.get(), context))
    except Exception:
        # Display diagnostics are best-effort, including a failing observer.
        # Do not log the payload: it can contain sensitive medical questions.
        pass


def _bounded(value: Any, limit: int) -> Tuple[str, bool]:
    text = "" if value is None else str(value)
    return text[:limit], len(text) > limit


def _finite_score(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _row(item: Evidence, rank: int) -> Dict[str, Any]:
    row: Dict[str, Any] = {"rank": rank}
    metadata_truncated = False
    for key, value, limit in (
        ("chunk_id", item.chunk.id, 256),
        ("document_id", item.document.id, 256),
        ("parent_chunk_id", item.chunk.parent_chunk_id, 256),
        ("title", item.document.title, 512),
        ("publisher", item.document.publisher, 256),
        ("version", item.document.version, 128),
    ):
        row[key], truncated = _bounded(value, limit)
        metadata_truncated = metadata_truncated or truncated
    if item.chunk.parent_chunk_id is None:
        row["parent_chunk_id"] = None
    row["section_path"] = []
    for section in item.chunk.section_path[:16]:
        text, truncated = _bounded(section, 128)
        row["section_path"].append(text)
        metadata_truncated = metadata_truncated or truncated
    metadata_truncated = metadata_truncated or len(item.chunk.section_path) > 16
    url, truncated = _bounded(item.document.source_url, 2048)
    metadata_truncated = metadata_truncated or truncated
    try:
        parsed = urlsplit(url)
        safe_url = parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)
    except ValueError:
        safe_url = False
    # Never expose a truncated URL as a working link to a different resource.
    row["source_url"] = url if safe_url and not truncated else ""
    parsing = item.chunk.metadata.get("parsing")
    if isinstance(parsing, dict):
        row["asset_id"], truncated = _bounded(parsing.get("asset_id"), 128)
        metadata_truncated = metadata_truncated or truncated
        methods = parsing.get("extraction_methods", [])
        row["extraction_methods"] = []
        if not isinstance(methods, list):
            methods = []
            metadata_truncated = True
        metadata_truncated = metadata_truncated or len(methods) > 16
        for method in methods[:16]:
            if not isinstance(method, str):
                metadata_truncated = True
                continue
            value, truncated = _bounded(method, 128)
            row["extraction_methods"].append(value)
            metadata_truncated = metadata_truncated or truncated
        for key in ("page_start", "page_end"):
            page = getattr(item.chunk, key)
            valid = type(page) is int and 0 < page <= 1_000_000
            row[key] = page if valid else None
            metadata_truncated = metadata_truncated or page is not None and not valid
    row["text"], row["text_truncated"] = _bounded(item.chunk.text, _MAX_TEXT_CHARS)
    row["metadata_truncated"] = metadata_truncated
    for key in ("bm25_score", "dense_score", "rrf_score", "rerank_score"):
        row[key] = _finite_score(getattr(item, key))
    return row


def _payload_size(payload: Dict[str, Any]) -> int:
    # ASCII escaping also bounds the common default JSON encoder, even for
    # non-BMP text, control characters, and unpaired Unicode surrogates.
    return len(json.dumps(payload, ensure_ascii=True, allow_nan=False).encode("ascii"))


def _bounded_ids(values: Any) -> Tuple[List[str], bool]:
    if not isinstance(values, list):
        return [], True
    result = []
    truncated = len(values) > _MAX_DELIVERY_IDS
    for value in values[:_MAX_DELIVERY_IDS]:
        if not isinstance(value, str):
            truncated = True
            continue
        text, shortened = _bounded(value, 256)
        result.append(text)
        truncated = truncated or shortened
    return result, truncated


def _offset(value: Any) -> Optional[int]:
    return value if type(value) is int and 0 <= value <= 1_000_000_000_000 else None


def _source_window(raw: Dict[str, Any]) -> Dict[str, Any]:
    row: Dict[str, Any] = {}
    metadata_truncated = False
    for key in ("document_id", "parent_chunk_id"):
        value = raw.get(key)
        row[key], shortened = _bounded(value, 256)
        if key == "parent_chunk_id" and value is None:
            row[key] = None
        metadata_truncated = metadata_truncated or shortened
    row["chunk_ids"], row["chunk_ids_truncated"] = _bounded_ids(raw.get("chunk_ids", []))
    metadata_truncated = metadata_truncated or row["chunk_ids_truncated"]
    start, end = _offset(raw.get("start")), _offset(raw.get("end"))
    if start is None or end is None or start >= end:
        start, end = None, None
        metadata_truncated = True
    row["start"], row["end"] = start, end
    citation_index = raw.get("citation_index")
    if type(citation_index) is int and 0 < citation_index <= 1_000_000_000:
        row["citation_index"] = citation_index
    elif citation_index is not None:
        metadata_truncated = True
    row["text"], row["text_truncated"] = _bounded(raw.get("text"), _MAX_TEXT_CHARS)
    raw_spans = raw.get("source_spans", [])
    row["source_spans"] = []
    spans_truncated = not isinstance(raw_spans, list)
    if isinstance(raw_spans, list):
        spans_truncated = len(raw_spans) > _MAX_SOURCE_SPANS
        for span in raw_spans[:_MAX_SOURCE_SPANS]:
            if not isinstance(span, dict):
                spans_truncated = True
                continue
            left, right = _offset(span.get("start")), _offset(span.get("end"))
            if (left is None or right is None or left >= right or start is None
                    or end is None or left < start or right > end):
                spans_truncated = True
                continue
            bounded_span: Dict[str, Any] = {"start": left, "end": right}
            if "chunk_id" in span:
                if not isinstance(span["chunk_id"], str):
                    spans_truncated = True
                else:
                    bounded_span["chunk_id"], shortened = _bounded(span["chunk_id"], 256)
                    spans_truncated = spans_truncated or shortened
            row["source_spans"].append(bounded_span)
    row["source_spans_truncated"] = spans_truncated
    if any(key in raw for key in ("asset_id", "extraction_methods", "page_start", "page_end")):
        row["asset_id"], shortened = _bounded(raw.get("asset_id"), 128)
        metadata_truncated = metadata_truncated or shortened
        methods = raw.get("extraction_methods", [])
        row["extraction_methods"] = []
        if not isinstance(methods, list):
            methods = []
            metadata_truncated = True
        metadata_truncated = metadata_truncated or len(methods) > 16
        for method in methods[:16]:
            if not isinstance(method, str):
                metadata_truncated = True
                continue
            text, shortened = _bounded(method, 128)
            row["extraction_methods"].append(text)
            metadata_truncated = metadata_truncated or shortened
        for key in ("page_start", "page_end"):
            page = raw.get(key)
            valid = type(page) is int and 0 < page <= 1_000_000
            row[key] = page if valid else None
            metadata_truncated = metadata_truncated or page is not None and not valid
        if row["page_start"] is not None and row["page_end"] is not None and row["page_end"] < row["page_start"]:
            row["page_start"] = row["page_end"] = None
            metadata_truncated = True
    row["metadata_truncated"] = metadata_truncated or spans_truncated
    return row


def _delivery(context: EvidenceContext) -> Dict[str, Any]:
    selected, selected_truncated = _bounded_ids(context.selected_ids)
    omitted, omitted_truncated = _bounded_ids(context.omitted_ids)
    status, status_truncated = _bounded(context.status.value, 64)
    raw_windows = context.source_windows
    windows = []
    windows_truncated = not isinstance(raw_windows, list)
    if isinstance(raw_windows, list):
        windows_truncated = len(raw_windows) > _MAX_EVIDENCE
        for raw in raw_windows[:_MAX_EVIDENCE]:
            if not isinstance(raw, dict):
                windows_truncated = True
                continue
            windows.append(_source_window(raw))
    return {
        "status": status,
        "selected_count": len(context.selected_ids) if isinstance(context.selected_ids, list) else 0,
        "omitted_count": len(context.omitted_ids) if isinstance(context.omitted_ids, list) else 0,
        "source_window_count": len(raw_windows) if isinstance(raw_windows, list) else 0,
        "selected_ids": selected, "omitted_ids": omitted, "source_windows": windows,
        "selected_ids_truncated": selected_truncated, "omitted_ids_truncated": omitted_truncated,
        "source_windows_truncated": windows_truncated,
        "truncated": (status_truncated or selected_truncated or omitted_truncated or windows_truncated
                      or any(row["text_truncated"] or row["metadata_truncated"] for row in windows)),
    }


def _build_payload(
    bundle: EvidenceBundle, agent_name: str, origin: str, context: Optional[EvidenceContext] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "retrieval_id": uuid.uuid4().hex[:8],
        "evidence_count": len(bundle.evidence),
        "candidate_count": len(bundle.candidates),
        "candidates": [_row(item, rank + 1) for rank, item in enumerate(bundle.candidates[:_MAX_CANDIDATES])],
        "evidence": [_row(item, rank + 1) for rank, item in enumerate(bundle.evidence[:_MAX_EVIDENCE])],
        "payload_truncated": False,
        "candidates_truncated": len(bundle.candidates) > _MAX_CANDIDATES,
        "evidence_truncated": len(bundle.evidence) > _MAX_EVIDENCE,
    }
    for key, value, limit in (
        ("agent_name", agent_name, 128),
        ("origin", origin, 32),
        ("query", bundle.query.original, 4000),
        ("status", (context.status if context is not None else bundle.status).value, 64),
    ):
        payload[key], truncated = _bounded(value, limit)
        payload["payload_truncated"] = payload["payload_truncated"] or truncated
    if context is not None:
        payload["retrieval_status"], truncated = _bounded(bundle.status.value, 64)
        payload["delivery"] = _delivery(context)
        payload["payload_truncated"] = payload["payload_truncated"] or truncated or payload["delivery"]["truncated"]
    for key, values, limit in (
        ("degraded_components", bundle.degraded_components, 128),
        ("missing_information", bundle.missing_information, 512),
    ):
        payload[key] = []
        payload["payload_truncated"] = payload["payload_truncated"] or len(values) > 16
        for value in values[:16]:
            text, truncated = _bounded(value, limit)
            payload[key].append(text)
            payload["payload_truncated"] = payload["payload_truncated"] or truncated
    payload["payload_truncated"] = (
        payload["payload_truncated"] or payload["candidates_truncated"] or payload["evidence_truncated"]
        or any(row["text_truncated"] or row["metadata_truncated"]
               for row in payload["candidates"] + payload["evidence"])
    )
    # Selected and delivered evidence take priority over diagnostic candidates.
    # Shorten bodies before removing rows, marking every lossy display operation.
    # Delivery metadata also participates in the same cap; it is not a sidecar
    # through which an unbounded source window can enter the event stream.
    while _payload_size(payload) > _MAX_PAYLOAD_BYTES:
        payload["payload_truncated"] = True
        if payload["candidates"]:
            payload["candidates"].pop()
            payload["candidates_truncated"] = True
            continue
        delivery = payload.get("delivery")
        windows = delivery["source_windows"] if delivery else []
        with_text = [row for row in payload["evidence"] + windows if row["text"]]
        if with_text:
            row = max(with_text, key=lambda item: len(item["text"]))
            row["text"] = row["text"][:len(row["text"]) // 2]
            row["text_truncated"] = True
            if delivery and any(row is window for window in windows):
                delivery["truncated"] = True
        elif payload["evidence"]:
            payload["evidence"].pop()
            payload["evidence_truncated"] = True
        elif windows:
            windows.pop()
            delivery["source_windows_truncated"] = delivery["truncated"] = True
        elif delivery and (delivery["selected_ids"] or delivery["omitted_ids"]):
            field = "omitted_ids" if delivery["omitted_ids"] else "selected_ids"
            delivery[field].pop()
            delivery[field + "_truncated"] = delivery["truncated"] = True
        else:
            # The bounded envelope alone is below the cap by construction.
            break
    return payload
