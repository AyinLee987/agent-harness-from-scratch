"""Fail-closed ingestion and version publishing for the RAG corpus."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any, Mapping, Optional, Protocol, Sequence

from .chunking import MedicalParentChildChunker, normalize_document_text
from .models import Chunk, Document, DocumentStatus, IngestionResult
from .repository import RAGRepository, content_checksum

if TYPE_CHECKING:
    from .parsing.models import ParseLimits, ParsedDocument
    from .parsing.projection import ParsedProjection


class DocumentIndexer(Protocol):
    def index_document(self, document: Document, chunks: Sequence[Chunk]) -> None: ...


class RAGIngestionService:
    def __init__(
        self,
        repository: RAGRepository,
        chunker: MedicalParentChildChunker,
        indexers: Sequence[DocumentIndexer] = (),
    ) -> None:
        self.repository = repository
        self.chunker = chunker
        self.indexers = list(indexers)
        self._lock = threading.RLock()

    def ingest_text(
        self,
        *,
        logical_id: str,
        title: str,
        content: str,
        source_url: str = "",
        publisher: str = "unknown",
        document_type: str = "reference",
        jurisdiction: str = "",
        language: str = "zh-CN",
        version: str = "1",
        metadata: Optional[Mapping[str, Any]] = None,
        **dates: Any,
    ) -> IngestionResult:
        if metadata and "parsing" in metadata:
            raise ValueError("The parsing metadata namespace is reserved for ingest_parsed().")
        with self._lock:
            return self._ingest_text(
                logical_id=logical_id, title=title, content=content,
                source_url=source_url, publisher=publisher,
                document_type=document_type, jurisdiction=jurisdiction,
                language=language, version=version, metadata=metadata, **dates,
            )

    def ingest_parsed(
        self,
        parsed: ParsedDocument,
        *,
        logical_id: str,
        title: str,
        reviewed: bool = False,
        parse_limits: Optional[ParseLimits] = None,
        source_url: str = "",
        publisher: str = "unknown",
        document_type: str = "reference",
        jurisdiction: str = "",
        language: str = "zh-CN",
        version: str = "1",
        metadata: Optional[Mapping[str, Any]] = None,
        **dates: Any,
    ) -> IngestionResult:
        from .parsing.models import ParseLimits
        from .parsing.projection import project_parsed_document

        if type(reviewed) is not bool:
            raise ValueError("reviewed must be an explicit boolean.")
        if metadata and "parsing" in metadata:
            raise ValueError("The parsing metadata namespace is reserved for ingest_parsed().")
        if not reviewed and (
            parsed.requires_review or parsed.asset.media_type.startswith(("image/", "audio/"))
            or parsed.asset.media_type == "application/pdf"
        ):
            raise ValueError("Parsed media must be reviewed before publication.")
        projection = project_parsed_document(parsed, limits=parse_limits or ParseLimits())
        document_metadata = dict(metadata or {})
        document_metadata["parsing"] = {
            "asset_id": parsed.asset.asset_id,
            "source_sha256": parsed.asset.sha256,
            "media_type": parsed.asset.media_type,
            "parser_name": parsed.parser_name,
            "parser_version": parsed.parser_version,
            "fingerprint": projection.fingerprint,
            "reviewed": reviewed,
            "requires_review": parsed.requires_review,
            "warnings": list(parsed.warnings),
        }
        with self._lock:
            result = self._ingest_text(
                logical_id=logical_id, title=title, content=projection.text,
                source_url=source_url, publisher=publisher,
                document_type=document_type, jurisdiction=jurisdiction,
                language=language, version=version, metadata=document_metadata,
                parser_version=f"{parsed.parser_name}:{parsed.parser_version}",
                projection=projection, **dates,
            )
        result.warnings.extend(warning for warning in parsed.warnings if warning not in result.warnings)
        return result

    def _ingest_text(
        self,
        *,
        logical_id: str,
        title: str,
        content: str,
        source_url: str,
        publisher: str,
        document_type: str,
        jurisdiction: str,
        language: str,
        version: str,
        metadata: Optional[Mapping[str, Any]],
        parser_version: str = "plain-structure-v1",
        projection: Optional[ParsedProjection] = None,
        **dates: Any,
    ) -> IngestionResult:
        normalized = normalize_document_text(content)
        if not normalized:
            raise ValueError("Cannot ingest an empty document.")
        checksum = content_checksum(normalized)
        duplicate = self.repository.find_by_checksum(checksum)
        # Only a re-ingest of what is *currently live* is a no-op. Matching
        # on content alone was wrong: publishing v1=alpha, then v2=beta,
        # then v3=alpha returned the superseded v1 with skipped=True and
        # left v2 active -- a legitimate rollback silently did nothing, and
        # the caller was handed a document that was not the effective one.
        # Version and effective dates are part of a document's identity in a
        # governed corpus, not just its bytes. See BUGS.md #20.
        if (
            duplicate
            and duplicate.logical_id == logical_id
            and duplicate.chunker_version == self.chunker.version
            and duplicate.status == DocumentStatus.ACTIVE
            and duplicate.version == version
            and duplicate.parser_version == parser_version
            and (
                projection is None and "parsing" not in duplicate.metadata
                or projection is not None
                and isinstance(duplicate.metadata.get("parsing"), dict)
                and duplicate.metadata.get("parsing", {}).get("fingerprint") == projection.fingerprint
            )
        ):
            return IngestionResult(
                document=duplicate,
                chunks=self.repository.chunks_for_document(duplicate.id),
                skipped=True,
                warnings=["Identical normalized content is already indexed."],
            )
        reused_from = (
            duplicate
            if duplicate is not None and duplicate.logical_id == logical_id
            else None
        )
        document = Document(
            logical_id=logical_id,
            title=title,
            raw_content=content,
            normalized_content=normalized,
            checksum=checksum,
            source_url=source_url,
            publisher=publisher,
            document_type=document_type,
            jurisdiction=jurisdiction,
            language=language,
            version=version,
            parser_version=parser_version,
            chunker_version=self.chunker.version,
            metadata=dict(metadata or {}),
            **dates,
        )
        self.repository.insert_document(document)
        chunks: list[Chunk] = []
        try:
            chunks = self.chunker.chunk(document)
            validation = self.chunker.validate(document, chunks)
            if not validation.valid:
                raise ValueError("; ".join(validation.errors))
            if projection is not None:
                projection.enrich_chunks(chunks)
            self.repository.insert_chunks(chunks)
            for indexer in self.indexers:
                indexer.index_document(document, chunks)
            published = self.repository.publish(document.id)
            warnings = list(validation.warnings)
            if reused_from is not None:
                # Not an error -- a rollback or a re-publish under new
                # effective dates is a normal governance operation -- but
                # the operator should be able to see it happened.
                warnings.append(
                    f"Content is byte-identical to version {reused_from.version!r} "
                    f"({reused_from.status.value}); published as a new version "
                    f"{version!r} rather than skipped."
                )
            return IngestionResult(published, chunks, warnings=warnings)
        except Exception:
            failed = self.repository.get_document(document.id)
            if failed is not None and failed.status == DocumentStatus.STAGING:
                failed.status = DocumentStatus.FAILED
                self.repository.update_document(failed)
            raise
