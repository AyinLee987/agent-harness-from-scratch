"""Keep an answer's delivered evidence inspectable after its live trace disappears.

This is a bounded display snapshot, not a new source of model context. Citation
numbers come only from delivered windows; retrieval rank never identifies a
citation, and conflicting numbers deliberately remain unresolved.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

_MAX_RECORDS = 128
_MAX_WINDOWS = 64
_MAX_EVIDENCE = 64
_MAX_SOURCES = 128
_MAX_TEXT_CHARS = 8000
_MAX_PAYLOAD_BYTES = 512 * 1024
_MAX_INDEX = 1_000_000_000


def _text(value: Any, limit: int) -> Tuple[str, bool]:
    if value is None:
        return "", False
    if not isinstance(value, str):
        return "", True
    return value[:limit], len(value) > limit


def _strings(value: Any, count: int, chars: int) -> Tuple[List[str], bool]:
    if not isinstance(value, list):
        return [], True
    result: List[str] = []
    truncated = len(value) > count
    for raw in value[:count]:
        text, shortened = _text(raw, chars)
        if text:
            result.append(text)
        truncated = truncated or shortened or not isinstance(raw, str)
    return result, truncated


def _integer(value: Any, maximum: int, *, minimum: int = 0) -> Optional[int]:
    return value if type(value) is int and minimum <= value <= maximum else None


def _safe_url(value: Any) -> Tuple[str, bool]:
    url, truncated = _text(value, 2048)
    if not url or truncated:
        return "", truncated
    try:
        parsed = urlsplit(url)
        valid = parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)
        valid = valid and not any(character.isspace() or ord(character) < 32 for character in url)
    except ValueError:
        valid = False
    return (url, False) if valid else ("", True)


def _source(
    window: Dict[str, Any], record: Dict[str, Any], evidence: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    index = _integer(window.get("citation_index"), _MAX_INDEX, minimum=1)
    if index is None:
        return None
    document_id = window.get("document_id")
    if not isinstance(document_id, str) or not document_id or len(document_id) > 256:
        return None
    chunk_ids = window.get("chunk_ids", [])
    if (not isinstance(chunk_ids, list) or len(chunk_ids) > 64
            or any(not isinstance(value, str) or not value or len(value) > 256 for value in chunk_ids)):
        return None
    source: Dict[str, Any] = {"citation_index": index}
    metadata_truncated = bool(window.get("metadata_truncated"))
    for field in ("document_id", "parent_chunk_id"):
        source[field], shortened = _text(window.get(field), 256)
        metadata_truncated = metadata_truncated or shortened
    if window.get("parent_chunk_id") is None:
        source["parent_chunk_id"] = None
    source["retrieval_id"], shortened = _text(record.get("retrieval_id"), 128)
    metadata_truncated = metadata_truncated or shortened
    source["chunk_ids"], shortened = _strings(window.get("chunk_ids", []), 64, 256)
    metadata_truncated = metadata_truncated or shortened or bool(window.get("chunk_ids_truncated"))
    matched = [row for row in evidence
               if row.get("document_id") == window.get("document_id")
               and row.get("chunk_id") in source["chunk_ids"]]
    metadata = matched[0] if matched else {}
    # Missing trace metadata does not invalidate a delivered window, but must
    # not make its display appear complete. Adjacent text can extend past the
    # matched chunks, so their page range is intentionally not a window range.
    metadata_truncated = metadata_truncated or not matched
    for row in matched:
        metadata_truncated = metadata_truncated or bool(row.get("metadata_truncated"))
    for field, limit in (("version", 128), ("title", 512), ("publisher", 256)):
        source[field], shortened = _text(metadata.get(field), limit)
        metadata_truncated = metadata_truncated or shortened
    metadata_truncated = metadata_truncated or not source["version"]
    source["section_path"], shortened = _strings(metadata.get("section_path", []), 16, 128)
    metadata_truncated = metadata_truncated or shortened
    source["source_url"], shortened = _safe_url(metadata.get("source_url"))
    metadata_truncated = metadata_truncated or shortened
    source["text"], shortened = _text(window.get("text"), _MAX_TEXT_CHARS)
    source["text_truncated"] = shortened or bool(window.get("text_truncated"))
    start = _integer(window.get("start"), 1_000_000_000_000)
    end = _integer(window.get("end"), 1_000_000_000_000)
    if start is None or end is None or start >= end:
        start, end = None, None
        metadata_truncated = True
    source["start"], source["end"] = start, end
    source["source_spans"] = []
    spans = window.get("source_spans", [])
    metadata_truncated = metadata_truncated or bool(window.get("source_spans_truncated"))
    if not isinstance(spans, list):
        spans = []
        metadata_truncated = True
    metadata_truncated = metadata_truncated or len(spans) > 64
    for span in spans[:64]:
        if not isinstance(span, dict):
            metadata_truncated = True
            continue
        left = _integer(span.get("start"), 1_000_000_000_000)
        right = _integer(span.get("end"), 1_000_000_000_000)
        if (left is None or right is None or start is None or end is None
                or not start <= left < right <= end):
            metadata_truncated = True
            continue
        clean_span: Dict[str, Any] = {"start": left, "end": right}
        if "chunk_id" in span:
            clean_span["chunk_id"], shortened = _text(span["chunk_id"], 256)
            metadata_truncated = metadata_truncated or shortened
        source["source_spans"].append(clean_span)
    window_parsing = "extraction_methods" in window
    if window_parsing or metadata.get("asset_id") is not None:
        parsing = window if window_parsing else metadata
        source["asset_id"], shortened = _text(parsing.get("asset_id"), 128)
        metadata_truncated = metadata_truncated or shortened
        source["extraction_methods"], shortened = _strings(parsing.get("extraction_methods", []), 16, 128)
        metadata_truncated = metadata_truncated or shortened or not window_parsing
        # Only explicit window page metadata may describe an expanded window.
        for field in ("page_start", "page_end"):
            page = _integer(window.get(field), 1_000_000, minimum=1)
            source[field] = page
            metadata_truncated = metadata_truncated or window.get(field) is not None and page is None
        if source["page_start"] is not None and source["page_end"] is not None and source["page_end"] < source["page_start"]:
            source["page_start"] = source["page_end"] = None
            metadata_truncated = True
    source["metadata_truncated"] = metadata_truncated
    return source


def _size(payload: Dict[str, Any]) -> int:
    return len(json.dumps(payload, ensure_ascii=True, allow_nan=False).encode("ascii"))


def build_citation_snapshot(records: Any, *, truncated: bool = False) -> Dict[str, Any]:
    """Copy Leader delivery windows into a bounded, answer-scoped snapshot.

    Callers supply only this Leader result's retrieval records. Worker results
    have independent numbering and must not be flattened into the same scope.
    Old traces without delivery windows cannot establish a citation mapping.
    """
    result: Dict[str, Any] = {
        "version": 1, "sources": [], "truncated": bool(truncated), "ambiguous_indices": [],
    }
    if not isinstance(records, (list, tuple)):
        result["truncated"] = True
        return result
    result["truncated"] = result["truncated"] or len(records) > _MAX_RECORDS
    sources: Dict[int, Dict[str, Any]] = {}
    windows_by_index: Dict[int, Dict[str, Any]] = {}
    ambiguous = set()
    for record in records[:_MAX_RECORDS]:
        if not isinstance(record, dict):
            result["truncated"] = True
            continue
        delivery = record.get("delivery")
        if not isinstance(delivery, dict):
            continue
        result["truncated"] = (result["truncated"] or bool(record.get("payload_truncated"))
                               or bool(delivery.get("truncated")))
        windows = delivery.get("source_windows", [])
        evidence = record.get("evidence", [])
        if not isinstance(windows, list) or not isinstance(evidence, list):
            result["truncated"] = True
            continue
        result["truncated"] = result["truncated"] or len(windows) > _MAX_WINDOWS or len(evidence) > _MAX_EVIDENCE
        rows = [row for row in evidence[:_MAX_EVIDENCE] if isinstance(row, dict)]
        for window in windows[:_MAX_WINDOWS]:
            source = _source(window, record, rows) if isinstance(window, dict) else None
            if source is None:
                result["truncated"] = True
                index = _integer(window.get("citation_index"), _MAX_INDEX, minimum=1) if isinstance(window, dict) else None
                if index is not None and (index in sources or len(sources) + len(ambiguous) < _MAX_SOURCES):
                    sources.pop(index, None)
                    windows_by_index.pop(index, None)
                    ambiguous.add(index)
                continue
            index = source["citation_index"]
            if index in ambiguous:
                continue
            previous = sources.get(index)
            if previous is not None:
                # Replayed events may have the same or a new retrieval id. The
                # complete bounded source must agree before reusing a number.
                same = all(value == previous.get(key) for key, value in source.items() if key != "retrieval_id")
                # Compare original identity/body too: display truncation must
                # not make two different source windows appear identical.
                same = same and all(window.get(key) == windows_by_index[index].get(key)
                                    for key in ("document_id", "parent_chunk_id", "chunk_ids", "start", "end", "text"))
                if not same:
                    del sources[index]
                    del windows_by_index[index]
                    ambiguous.add(index)
                continue
            if len(sources) + len(ambiguous) >= _MAX_SOURCES:
                result["truncated"] = True
                continue
            sources[index] = source
            windows_by_index[index] = window
            result["truncated"] = (result["truncated"] or source["text_truncated"]
                                   or source["metadata_truncated"])
    result["sources"] = [sources[index] for index in sorted(sources)]
    result["ambiguous_indices"] = sorted(ambiguous)
    # Keep every retained body verbatim until the payload ceiling forces an
    # explicit truncation. Metadata and JSON escaping count towards the cap.
    while _size(result) > _MAX_PAYLOAD_BYTES:
        result["truncated"] = True
        with_text = [source for source in result["sources"] if source["text"]]
        if with_text:
            for source in with_text:
                source["text"] = source["text"][:len(source["text"]) // 2]
                source["text_truncated"] = True
        elif result["sources"]:
            result["sources"].pop()
        else:
            break
    return result
