"""Explicit parser selection keeps unknown file types off network services."""

from __future__ import annotations

import hashlib
from copy import deepcopy
from typing import Dict, List, Mapping, Optional, Protocol

from .models import ContentBlock, ParsedDocument, ParseLimits, SourceAsset, validate_asset


class DocumentParser(Protocol):
    def parse(self, data: bytes, asset: SourceAsset) -> ParsedDocument: ...


def validate_input(data: bytes, asset: SourceAsset, limits: ParseLimits) -> None:
    validate_asset(asset, limits)
    if not isinstance(data, bytes):
        raise ValueError("Parser input must be bytes.")
    if len(data) > limits.max_file_bytes:
        raise ValueError("Input exceeds max_file_bytes.")
    if len(data) != asset.size_bytes or hashlib.sha256(data).hexdigest() != asset.sha256:
        raise ValueError("Source asset size or checksum does not match the input.")


class ParserRegistry:
    def __init__(self, parsers: Mapping[str, DocumentParser]) -> None:
        self.parsers: Dict[str, DocumentParser] = dict(parsers)

    def parse(self, data: bytes, asset: SourceAsset) -> ParsedDocument:
        parser = self.parsers.get(asset.media_type)
        if parser is None:
            raise ValueError(f"Unsupported media type: {asset.media_type!r}; configure an explicit parser.")
        original_asset = deepcopy(asset)
        result = parser.parse(data, deepcopy(asset))
        if not isinstance(result, ParsedDocument) or result.asset != original_asset:
            raise ValueError("Parser must preserve the supplied source asset.")
        return result


class InMemoryDocumentParser:
    """A constructor-supplied result makes ingestion tests independent of codecs."""

    def __init__(
        self, result: Optional[ParsedDocument] = None,
        limits: ParseLimits = ParseLimits(),
    ) -> None:
        self.result = result
        self.limits = limits
        self.calls: List[SourceAsset] = []

    def parse(self, data: bytes, asset: SourceAsset) -> ParsedDocument:
        validate_input(data, asset, self.limits)
        self.calls.append(deepcopy(asset))
        if self.result is not None:
            result = deepcopy(self.result)
            result.asset = deepcopy(asset)
        else:
            result = ParsedDocument(
                asset=deepcopy(asset), parser_name="in-memory", parser_version="1",
                blocks=[ContentBlock(text=data.decode("utf-8"))],
            )
        result.validate(self.limits)
        return result
