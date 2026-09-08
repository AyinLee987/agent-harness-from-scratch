"""Expose request-scoped retrieval diagnostics without changing model context."""

from __future__ import annotations

import json
import math
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple
from urllib.parse import urlsplit

from .models import Evidence, EvidenceBundle

_MAX_TEXT_CHARS = 8000
_MAX_CANDIDATES = 60
_MAX_EVIDENCE = 16
_MAX_PAYLOAD_BYTES = 256 * 1024
_OBSERVER: ContextVar[Optional[Tuple[Callable[[Dict[str, Any]], None], str]]] = ContextVar(
    "rag_trace_observer", default=None,
)
_ORIGIN: ContextVar[str] = ContextVar("rag_trace_origin", default="unknown")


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


def emit_retrieval_trace(bundle: EvidenceBundle) -> None:
    """Emit at most once per logical retrieval; diagnostics never block an answer."""
    binding = _OBSERVER.get()
    if binding is None:
        return
    observer, agent_name = binding
    try:
        observer(_build_payload(bundle, agent_name, _ORIGIN.get()))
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


def _build_payload(bundle: EvidenceBundle, agent_name: str, origin: str) -> Dict[str, Any]:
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
        ("status", bundle.status.value, 64),
    ):
        payload[key], truncated = _bounded(value, limit)
        payload["payload_truncated"] = payload["payload_truncated"] or truncated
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
    # Evidence used for the answer takes priority over diagnostic candidates.
    # When even evidence is too large, preserve its rows by shortening bodies
    # first; remove rows only if their bounded metadata alone exceeds the cap.
    while _payload_size(payload) > _MAX_PAYLOAD_BYTES:
        payload["payload_truncated"] = True
        if payload["candidates"]:
            payload["candidates"].pop()
            payload["candidates_truncated"] = True
            continue
        with_text = [row for row in payload["evidence"] if row["text"]]
        if with_text:
            row = max(with_text, key=lambda item: len(item["text"]))
            row["text"] = row["text"][:len(row["text"]) // 2]
            row["text_truncated"] = True
        elif payload["evidence"]:
            payload["evidence"].pop()
            payload["evidence_truncated"] = True
        else:
            # The bounded envelope alone is below the cap by construction.
            break
    return payload
