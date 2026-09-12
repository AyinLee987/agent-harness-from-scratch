"""Multimodal extraction produces reviewable content before RAG publication."""

from __future__ import annotations

from .base import DocumentParser, InMemoryDocumentParser, ParserRegistry
from .assets import AssetStore, InMemoryAssetStore, LocalAssetStore
from .local import LocalTextParser, PypdfParser
from .models import ContentBlock, ParsedDocument, ParseLimits, SourceAsset, SourceRegion
from .paddle import PaddleOCRParser, PaddleOCRPendingJob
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
    "PaddleOCRParser",
    "PaddleOCRPendingJob",
    "ParsedDocument",
    "ParseLimits",
    "ParserRegistry",
    "PypdfParser",
    "SourceAsset",
    "SourceRegion",
]
