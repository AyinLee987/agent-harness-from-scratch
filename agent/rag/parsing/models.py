"""Keep extracted content separate from its source and its retrieval chunks."""

from __future__ import annotations

import json
import math
import re
import uuid
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Dict, List, Mapping, Optional


@dataclass(frozen=True)
class ParseLimits:
    max_file_bytes: int = 20 * 1024 * 1024
    max_pages: int = 200
    max_output_chars: int = 1_000_000
    max_blocks: int = 2000
    timeout_seconds: float = 60.0
    max_response_bytes: int = 4 * 1024 * 1024

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{item.name} must be a positive number.")
            if value <= 0 or (isinstance(value, float) and not math.isfinite(value)):
                raise ValueError(f"{item.name} must be a positive finite number.")
            if item.name != "timeout_seconds" and not isinstance(value, int):
                raise ValueError(f"{item.name} must be a positive integer.")


@dataclass
class SourceAsset:
    filename: str
    media_type: str
    sha256: str
    size_bytes: int
    asset_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    storage_key: Optional[str] = None


@dataclass
class SourceRegion:
    page: Optional[int] = None
    bbox: Optional[List[float]] = None
    start_seconds: Optional[float] = None
    end_seconds: Optional[float] = None


@dataclass
class ContentBlock:
    text: str
    block_type: str = "text"
    block_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    section_path: List[str] = field(default_factory=list)
    source_regions: List[SourceRegion] = field(default_factory=list)
    extraction_method: str = "native_text"
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedDocument:
    asset: SourceAsset
    parser_name: str
    parser_version: str
    blocks: List[ContentBlock] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    requires_review: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def validate(self, limits: ParseLimits = ParseLimits()) -> None:
        validate_asset(self.asset, limits)
        _string(self.parser_name, "parser_name", 128, nonempty=True)
        _string(self.parser_version, "parser_version", 256, nonempty=True)
        if not isinstance(self.requires_review, bool):
            raise ValueError("requires_review must be a boolean.")
        _list(self.blocks, "blocks", limits.max_blocks)
        _list(self.warnings, "warnings", limits.max_blocks + 10)
        for warning in self.warnings:
            _string(warning, "warning", 4000)
        _metadata(self.metadata)
        identifiers = set()
        total_chars = 0
        for block in self.blocks:
            if not isinstance(block, ContentBlock):
                raise ValueError("blocks must contain ContentBlock values.")
            _identifier(block.block_id, "block_id")
            if block.block_id in identifiers:
                raise ValueError("block_id values must be unique.")
            identifiers.add(block.block_id)
            _string(block.text, "block.text", limits.max_output_chars)
            total_chars += len(block.text)
            if total_chars > limits.max_output_chars:
                raise ValueError("Parsed text exceeds max_output_chars.")
            _string(block.block_type, "block_type", 64, nonempty=True)
            _string(block.extraction_method, "extraction_method", 128, nonempty=True)
            _list(block.section_path, "section_path", 32)
            for section in block.section_path:
                _string(section, "section_path item", 2000)
            _list(block.source_regions, "source_regions", limits.max_pages)
            for region in block.source_regions:
                _validate_region(region, limits)
            _metadata(block.metadata)
        # Metadata is bounded too; text-only budgets do not bound parser responses.
        try:
            encoded = json.dumps(asdict(self), ensure_ascii=True, allow_nan=False)
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError("Parsed document must contain finite JSON data.") from exc
        if len(encoded.encode("ascii")) > limits.max_response_bytes:
            raise ValueError("Parsed document exceeds max_response_bytes.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(
        cls, value: Mapping[str, Any], limits: ParseLimits = ParseLimits(),
    ) -> ParsedDocument:
        _object(value, cls)
        if "asset" not in value:
            raise ValueError("Parsed document is missing its source asset.")
        _object(value["asset"], SourceAsset)
        try:
            asset = SourceAsset(**value["asset"])
            raw_blocks = value.get("blocks", [])
            _list(raw_blocks, "blocks", limits.max_blocks)
            blocks = []
            for raw in raw_blocks:
                _object(raw, ContentBlock)
                raw_regions = raw.get("source_regions", [])
                _list(raw_regions, "source_regions", limits.max_pages)
                regions = []
                for region in raw_regions:
                    _object(region, SourceRegion)
                    regions.append(SourceRegion(**region))
                block = dict(raw)
                block["source_regions"] = regions
                blocks.append(ContentBlock(**block))
            payload = dict(value)
            payload.update(asset=asset, blocks=blocks)
            result = cls(**payload)
        except (TypeError, KeyError) as exc:
            raise ValueError("Malformed parsed document.") from exc
        result.validate(limits)
        return deepcopy(result)


def validate_asset(asset: SourceAsset, limits: ParseLimits = ParseLimits()) -> None:
    if not isinstance(asset, SourceAsset):
        raise ValueError("asset must be a SourceAsset.")
    _string(asset.filename, "filename", 255, nonempty=True)
    if any(char in asset.filename for char in ("/", "\\", "\x00")):
        raise ValueError("filename must be a basename, not a filesystem path.")
    _string(asset.media_type, "media_type", 128, nonempty=True)
    if not isinstance(asset.sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", asset.sha256):
        raise ValueError("sha256 must be a lowercase SHA-256 digest.")
    if type(asset.size_bytes) is not int or not 0 <= asset.size_bytes <= limits.max_file_bytes:
        raise ValueError("Source size exceeds max_file_bytes or is invalid.")
    _identifier(asset.asset_id, "asset_id")
    if asset.storage_key is not None:
        _string(asset.storage_key, "storage_key", 512, nonempty=True)
        parts = asset.storage_key.replace("\\", "/").split("/")
        if any(part in ("", ".", "..") for part in parts) or ":" in asset.storage_key or "\x00" in asset.storage_key:
            raise ValueError("storage_key must be a relative key without traversal.")


def _validate_region(region: SourceRegion, limits: ParseLimits) -> None:
    if not isinstance(region, SourceRegion):
        raise ValueError("source_regions must contain SourceRegion values.")
    if region.page is not None and (type(region.page) is not int or not 1 <= region.page <= limits.max_pages):
        raise ValueError("Source page must be one-based and within max_pages.")
    if region.bbox is not None:
        _list(region.bbox, "bbox", 4)
        if len(region.bbox) != 4:
            raise ValueError("bbox must contain four finite coordinates.")
        for coordinate in region.bbox:
            _finite(coordinate, "bbox coordinate")
        if region.bbox[2] < region.bbox[0] or region.bbox[3] < region.bbox[1]:
            raise ValueError("bbox coordinates are inverted.")
    for name in ("start_seconds", "end_seconds"):
        value = getattr(region, name)
        if value is not None:
            _finite(value, name)
            if value < 0:
                raise ValueError(f"{name} cannot be negative.")
    if region.start_seconds is not None and region.end_seconds is not None:
        if region.end_seconds < region.start_seconds:
            raise ValueError("Source end time cannot precede its start.")


def _object(value: Any, cls: Any) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{cls.__name__} must be a JSON object.")
    if set(value) - {item.name for item in fields(cls)}:
        raise ValueError(f"Unknown fields in {cls.__name__}.")


def _string(value: Any, name: str, maximum: int, *, nonempty: bool = False) -> None:
    if not isinstance(value, str) or len(value) > maximum or (nonempty and not value.strip()):
        raise ValueError(f"{name} must be a string within {maximum} characters.")


def _identifier(value: Any, name: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", value):
        raise ValueError(f"{name} must be a bounded identifier without path separators.")


def _list(value: Any, name: str, maximum: int) -> None:
    if not isinstance(value, list) or len(value) > maximum:
        raise ValueError(f"{name} must be a list with at most {maximum} items.")


def _finite(value: Any, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number.")
    if (isinstance(value, float) and not math.isfinite(value)) or (isinstance(value, int) and value.bit_length() > 1024):
        raise ValueError(f"{name} must be a finite number.")


def _metadata(value: Any) -> None:
    if not isinstance(value, dict):
        raise ValueError("metadata must be a JSON object.")
    budget = [20_000]

    def visit(item: Any, depth: int) -> None:
        budget[0] -= 1
        if depth > 8 or budget[0] < 0:
            raise ValueError("metadata nesting or item budget exceeded.")
        if isinstance(item, dict):
            for key, child in item.items():
                _string(key, "metadata key", 256)
                visit(child, depth + 1)
        elif isinstance(item, list):
            for child in item:
                visit(child, depth + 1)
        elif isinstance(item, str):
            _string(item, "metadata value", 64_000)
        elif item is None or isinstance(item, bool):
            return
        else:
            _finite(item, "metadata number")

    visit(value, 0)
