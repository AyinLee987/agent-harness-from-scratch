"""Multimodal extraction produces reviewable content before RAG publication."""

from __future__ import annotations

from .base import DocumentParser, InMemoryDocumentParser, ParserRegistry
from .assets import AssetStore, InMemoryAssetStore, LocalAssetStore
from .local import LocalTextParser, PypdfParser
from .models import ContentBlock, ParsedDocument, ParseLimits, SourceAsset, SourceRegion
from .remote import HTTPDocumentParser

__all__ = [
    "AssetStore",
    "ContentBlock",
    "DocumentParser",
    "HTTPDocumentParser",
    "InMemoryDocumentParser",
    "InMemoryAssetStore",
    "LocalAssetStore",
    "LocalTextParser",
    "ParsedDocument",
    "ParseLimits",
    "ParserRegistry",
    "PypdfParser",
    "SourceAsset",
    "SourceRegion",
]
