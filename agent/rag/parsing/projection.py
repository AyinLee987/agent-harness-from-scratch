"""Project parsed blocks onto normalized text without losing their original locations."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from bisect import bisect_left, bisect_right
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Sequence, Tuple

from ..chunking import normalize_document_text
from ..models import Chunk
from .models import ParseLimits, ParsedDocument


@dataclass
class ProjectedBlock:
    block_id: str
    start: int
    end: int
    block_type: str
    extraction_method: str
    source_regions: List[Dict[str, Any]]


@dataclass
class ParsedProjection:
    text: str
    blocks: List[ProjectedBlock]
    asset_id: str
    fingerprint: str

    def enrich_chunks(self, chunks: Sequence[Chunk]) -> None:
        starts = [block.start for block in self.blocks]
        ends = [block.end for block in self.blocks]
        for chunk in chunks:
            spans = chunk.metadata.get("source_spans") or [
                {"start": chunk.char_start, "end": chunk.char_end}
            ]
            indices = set()
            for span in spans:
                indices.update(range(bisect_right(ends, span["start"]), bisect_left(starts, span["end"])))
            matched = [self.blocks[index] for index in sorted(indices)]
            if not matched:
                raise ValueError(f"Chunk {chunk.id} has no parsed source block.")
            regions = [
                {**copy.deepcopy(region), "block_id": block.block_id}
                for block in matched for region in block.source_regions
            ]
            pages = [region["page"] for region in regions if region.get("page") is not None]
            chunk.page_start = min(pages) if pages else None
            chunk.page_end = max(pages) if pages else None
            chunk.metadata["parsing"] = {
                "asset_id": self.asset_id,
                "block_ids": [block.block_id for block in matched],
                "block_types": list(dict.fromkeys(block.block_type for block in matched)),
                "extraction_methods": list(dict.fromkeys(block.extraction_method for block in matched)),
                "source_regions": regions,
                # These offsets refer only to normalized text, never PDF coordinates.
                "block_spans": [
                    {"block_id": block.block_id, "start": max(block.start, span["start"]),
                     "end": min(block.end, span["end"])}
                    for block in matched for span in spans
                    if block.start < span["end"] and span["start"] < block.end
                ],
            }
            context_spans = chunk.metadata.get("context_spans")
            if context_spans is not None:
                context_indices = set()
                for span in context_spans:
                    context_indices.update(range(bisect_right(ends, span["start"]), bisect_left(starts, span["end"])))
                context_blocks = [self.blocks[index] for index in sorted(context_indices)]
                if not context_blocks:
                    raise ValueError(f"Chunk {chunk.id} has no parsed source for its context window.")
                context_regions = [
                    {**copy.deepcopy(region), "block_id": block.block_id}
                    for block in context_blocks for region in block.source_regions
                ]
                context_pages = [region["page"] for region in context_regions if region.get("page") is not None]
                chunk.metadata["context_parsing"] = {
                    "asset_id": self.asset_id,
                    "block_ids": [block.block_id for block in context_blocks],
                    "extraction_methods": list(dict.fromkeys(block.extraction_method for block in context_blocks)),
                    "source_regions": context_regions,
                    "page_start": min(context_pages) if context_pages else None,
                    "page_end": max(context_pages) if context_pages else None,
                    "block_spans": [
                        {"block_id": block.block_id, "start": max(block.start, span["start"]),
                         "end": min(block.end, span["end"])}
                        for block in context_blocks for span in context_spans
                        if block.start < span["end"] and span["start"] < block.end
                    ],
                }


def _fingerprint(parsed: ParsedDocument) -> str:
    payload = copy.deepcopy(parsed.to_dict())
    asset = payload["asset"]
    for key in ("asset_id", "storage_key", "filename"):
        asset.pop(key, None)
    for block in payload["blocks"]:
        block.pop("block_id", None)
    canonical = json.dumps(payload, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def project_parsed_document(
    parsed: ParsedDocument, *, limits: ParseLimits = ParseLimits(),
) -> ParsedProjection:
    parsed.validate(limits)
    pieces: List[str] = []
    blocks: List[ProjectedBlock] = []
    cursor = 0
    current_path: Tuple[str, ...] = ()
    previous_type = ""

    def append(text: str, *, separator: str = "\n\n") -> Tuple[int, int]:
        nonlocal cursor
        if pieces:
            pieces.append(separator)
            cursor += len(separator)
        start = cursor
        pieces.append(text)
        cursor += len(text)
        if cursor > limits.max_output_chars:
            raise ValueError("Parsed projection exceeds max_output_chars including section headings.")
        return start, cursor

    for block in parsed.blocks:
        text = normalize_document_text(block.text)
        if not text.strip():
            continue
        path = tuple(normalize_document_text(name).replace("\n", " ").strip() for name in block.section_path)
        path = tuple(name for name in path if name)
        if path and path != current_path:
            common = 0
            while common < min(len(path), len(current_path)) and path[common] == current_path[common]:
                common += 1
            # Returning to an ancestor needs a heading too, to close the child section.
            for level in range(common if common < len(path) else len(path) - 1, len(path)):
                append(f"{'#' * min(level + 1, 6)} {path[level]}")
            current_path = path
        if block.block_type == "heading" and not re.match(r"^ {0,3}#{1,6}\s", text):
            text = f"{'#' * min(len(path) + 1, 6)} {text.replace(chr(10), ' ')}"
        # Only declared consecutive table fragments are joined as rows. No OCR
        # whitespace or column layout is guessed into a trustworthy table.
        separator = "\n" if block.block_type == previous_type == "table" else "\n\n"
        start, end = append(text, separator=separator)
        blocks.append(ProjectedBlock(
            block_id=block.block_id, start=start, end=end,
            block_type=block.block_type, extraction_method=block.extraction_method,
            source_regions=[asdict(region) for region in block.source_regions],
        ))
        previous_type = block.block_type
    projected = "".join(pieces)
    if not blocks or not projected.strip():
        raise ValueError("Cannot ingest a parsed document without textual content blocks.")
    if projected != normalize_document_text(projected):
        raise ValueError("Parsed projection did not preserve normalized source offsets.")
    return ParsedProjection(projected, blocks, parsed.asset.asset_id, _fingerprint(parsed))
