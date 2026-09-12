"""Rebuild active RAG documents without changing their original source database.

A read-only online snapshot retains history; exported parent spans and source
gaps make the new chunking reviewable before any document is published.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sqlite3
import sys
import time
import uuid
from contextlib import closing
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from agent.rag.chunking import MedicalParentChildChunker
from agent.rag.limits import conservative_tokens
from agent.rag.models import Chunk, Document, DocumentStatus, utc_now
from agent.rag.repository import SQLiteRAGRepository, content_checksum

from .rag_backends import build_bm25


_MAX_DOCUMENTS = 100_000
_MAX_CHUNKS = 1_000_000
_MAX_NORMALIZED_BYTES = 512 * 1024 * 1024
_MAX_SNAPSHOT_BYTES = 8 * 1024 * 1024 * 1024
_BACKUP_DEADLINE_SECONDS = 300
_CHUNKER_VERSION = "medical-parent-child-v5"
_RESERVED_EXPORT_PATHS = {
    "source.snapshot.sqlite", "manifest.json", "documents.jsonl", "parents.jsonl",
    "documents", ".manifest.tmp",
}


class _RebuildStatus(str, Enum):
    EXPORTING = "exporting"
    PREFLIGHT = "preflight"
    BUILDING = "building"
    COMPLETE = "complete"
    FAILED = "failed"


@dataclass
class _PreparedDocument:
    document: Document
    chunks: List[Chunk]


def _new_paths(source_db: Path, export_dir: Path, target_db: Path) -> Tuple[Path, Path, Path]:
    source = source_db.resolve(strict=True)
    if not source.is_file():
        raise ValueError("source_db must be an existing SQLite file.")
    for label, path in (("export_dir", export_dir), ("target_db", target_db)):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"{label} must be new; refusing existing path: {path}")
        if os.name == "nt" and any(
            part.endswith((".", " ")) or ":" in part
            for part in path.parts if part != path.anchor
        ):
            raise ValueError(f"{label} contains an ambiguous Windows path component.")
    export = export_dir.resolve(strict=False)
    target = target_db.resolve(strict=False)
    if source in (export, target) or export == target:
        raise ValueError("Source, export directory, and target must be distinct paths.")
    if target in export.parents:
        raise ValueError("The target database cannot contain the export directory.")
    if export in target.parents:
        first_part = target.relative_to(export).parts[0].casefold()
        if first_part in _RESERVED_EXPORT_PATHS:
            raise ValueError("target_db aliases a reserved export artifact.")
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = Path(str(target) + suffix)
        if sidecar.exists() or sidecar.is_symlink():
            raise FileExistsError(f"Refusing an existing target sidecar: {sidecar}")
    return source, export, target


def _read_only(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=30)
    connection.row_factory = sqlite3.Row
    return connection


def _quick_check(connection: sqlite3.Connection) -> None:
    result = [row[0] for row in connection.execute("PRAGMA quick_check")]
    if result != ["ok"]:
        raise ValueError(f"SQLite quick_check failed: {result[:10]}")


def _snapshot(source: Path, destination: Path) -> None:
    with destination.open("xb"):
        pass
    started = time.monotonic()
    with closing(_read_only(source)) as reader, closing(sqlite3.connect(destination)) as writer:
        page_size = reader.execute("PRAGMA page_size").fetchone()[0]

        def progress(status: int, remaining: int, total: int) -> None:
            if total * page_size > _MAX_SNAPSHOT_BYTES:
                raise ValueError("Source snapshot exceeds the 8 GiB safety limit.")
            if time.monotonic() - started > _BACKUP_DEADLINE_SECONDS:
                raise TimeoutError("SQLite backup exceeded its 300 second deadline.")

        reader.backup(writer, pages=1024, progress=progress, sleep=0.1)
        _quick_check(writer)


def _file_checksum(path: Path) -> str:
    import hashlib

    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for _ in range(_MAX_SNAPSHOT_BYTES // (1024 * 1024) + 1):
            block = stream.read(1024 * 1024)
            if not block:
                return checksum.hexdigest()
            checksum.update(block)
    raise ValueError("Artifact exceeds the 8 GiB checksum safety limit.")


def _write_manifest(export: Path, manifest: Dict[str, Any]) -> None:
    temporary = export / f".manifest-{uuid.uuid4().hex[:12]}.tmp"
    created = False
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            created = True
            json.dump(manifest, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary, export / "manifest.json")
    finally:
        if created:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                # Cleanup must not hide the write error. A later manifest write
                # uses its own temporary path even if this artifact remains.
                pass


def _export_rows(
    snapshot: Path, export: Path,
) -> Tuple[List[sqlite3.Row], Dict[str, List[sqlite3.Row]], Dict[str, Any]]:
    with closing(_read_only(snapshot)) as reader:
        _quick_check(reader)
        statuses = {
            row["status"]: row["count"] for row in reader.execute(
                "SELECT status, COUNT(*) AS count FROM rag_documents GROUP BY status"
            )
        }
        document_count = sum(statuses.values())
        chunk_count = reader.execute("SELECT COUNT(*) FROM rag_chunks").fetchone()[0]
        if document_count > _MAX_DOCUMENTS or chunk_count > _MAX_CHUNKS:
            raise ValueError("Source exceeds the 100,000 document or 1,000,000 chunk safety limit.")
        unknown_statuses = set(statuses) - {status.value for status in DocumentStatus}
        if unknown_statuses:
            raise ValueError(f"Source contains unknown document statuses: {sorted(unknown_statuses)}")
        documents = reader.execute(
            "SELECT id, logical_id, checksum, status, payload FROM rag_documents "
            "WHERE status=? ORDER BY rowid", (DocumentStatus.ACTIVE.value,),
        ).fetchall()
        parents = reader.execute(
            "SELECT c.* FROM rag_chunks c JOIN rag_documents d ON c.document_id=d.id "
            "WHERE d.status=? AND c.chunk_type='parent' ORDER BY d.rowid, c.sequence_no, c.id",
            (DocumentStatus.ACTIVE.value,),
        ).fetchall()
        active_child_count = reader.execute(
            "SELECT COUNT(*) FROM rag_chunks c JOIN rag_documents d ON c.document_id=d.id "
            "WHERE d.status=? AND c.chunk_type='child'", (DocumentStatus.ACTIVE.value,),
        ).fetchone()[0]
    for filename, rows in (("documents.jsonl", documents), ("parents.jsonl", parents)):
        with (export / filename).open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(json.loads(row["payload"]), ensure_ascii=False) + "\n")
    parents_by_document: Dict[str, List[sqlite3.Row]] = {}
    for row in parents:
        parents_by_document.setdefault(row["document_id"], []).append(row)
    counts = {
        "total_documents": document_count,
        "active_documents": len(documents),
        "history_documents": document_count - len(documents),
        "document_statuses": statuses,
        "total_chunks": chunk_count,
        "active_parent_chunks": len(parents),
        "active_child_chunks": active_child_count,
    }
    return documents, parents_by_document, counts


def _restore_document(document: Document, rows: Sequence[sqlite3.Row]) -> Tuple[str, List[Dict[str, Any]]]:
    if not rows:
        raise ValueError(f"Document {document.id} has missing parent chunks.")
    parents = []
    for row in rows:
        parent = SQLiteRAGRepository._decode_chunk(row["payload"])
        if (
            parent.id != row["id"] or parent.document_id != document.id
            or parent.document_id != row["document_id"] or parent.chunk_type != "parent"
            or parent.sequence != row["sequence_no"]
        ):
            raise ValueError(f"Parent {row['id']} payload does not match its indexed source fields.")
        if any(key in parent.metadata for key in ("parsing", "context_parsing")):
            raise ValueError("Parsed parent metadata requires rebuilt provenance; plain-text rebuild is unsupported.")
        if (
            type(parent.char_start) is not int or type(parent.char_end) is not int
            or not 0 <= parent.char_start < parent.char_end <= len(document.normalized_content)
        ):
            raise ValueError(f"Parent {parent.id} has invalid source offsets.")
        if parent.text != document.normalized_content[parent.char_start:parent.char_end]:
            raise ValueError(f"Parent {parent.id} text does not match its source slice.")
        parents.append(parent)
    parents.sort(key=lambda parent: (parent.char_start, parent.char_end))
    cursor = 0
    pieces: List[str] = []
    gaps: List[Dict[str, Any]] = []
    for parent in parents:
        if parent.char_start < cursor:
            raise ValueError(f"Document {document.id} has overlapping parent chunks.")
        if cursor < parent.char_start:
            gap = document.normalized_content[cursor:parent.char_start]
            pieces.append(gap)
            gaps.append(_gap(cursor, parent.char_start, gap))
        pieces.append(parent.text)
        cursor = parent.char_end
    if cursor < len(document.normalized_content):
        gap = document.normalized_content[cursor:]
        pieces.append(gap)
        gaps.append(_gap(cursor, len(document.normalized_content), gap))
    return "".join(pieces), gaps


def _gap(start: int, end: int, text: str) -> Dict[str, Any]:
    return {
        "start": start, "end": end, "characters": len(text),
        "utf8_bytes": len(text.encode("utf-8")), "sha256": content_checksum(text),
        "source": "Document.normalized_content",
    }


def _validate_gap_coverage(document: Document, chunks: Sequence[Chunk], gaps: Sequence[Dict[str, Any]]) -> None:
    # V5 already recognizes fenced code, ATX/Setext and Chinese headings. Reuse
    # its body spans instead of treating any line starting with '#' as a gap.
    parents = [chunk for chunk in chunks if chunk.chunk_type == "parent"]
    for gap in gaps:
        for parent in parents:
            start, end = max(gap["start"], parent.char_start), min(gap["end"], parent.char_end)
            if start < end and document.normalized_content[start:end].strip():
                raise ValueError(f"Document {document.id} has missing parent coverage at [{start},{end}).")


def _preflight(
    rows: Sequence[sqlite3.Row], parents: Dict[str, List[sqlite3.Row]],
    source: Path, export: Path, chunker: MedicalParentChildChunker, manifest: Dict[str, Any],
) -> List[_PreparedDocument]:
    prepared: List[_PreparedDocument] = []
    logical_ids = set()
    document_ids = {row["id"] for row in rows}
    chunk_ids: set[str] = set()
    total_bytes = 0
    for index, row in enumerate(rows, 1):
        document = SQLiteRAGRepository._decode_document(row["payload"])
        if (
            document.id != row["id"] or document.logical_id != row["logical_id"]
            or document.checksum != row["checksum"] or document.status.value != row["status"]
        ):
            raise ValueError(f"Document {row['id']} payload does not match its indexed source fields.")
        if document.logical_id in logical_ids:
            raise ValueError(f"Duplicate ACTIVE logical_id: {document.logical_id!r}.")
        logical_ids.add(document.logical_id)
        if any(key in document.metadata for key in ("parsing", "context_parsing")):
            raise ValueError("Parsed document metadata requires rebuilt provenance; plain-text rebuild is unsupported.")
        total_bytes += len(document.normalized_content.encode("utf-8"))
        if total_bytes > _MAX_NORMALIZED_BYTES:
            raise ValueError("Active normalized source exceeds the 512 MiB safety limit.")
        restored, gaps = _restore_document(document, parents.get(document.id, []))
        checksum = content_checksum(restored)
        if restored != document.normalized_content or checksum != document.checksum:
            raise ValueError(f"Document {document.id} normalized checksum does not match its source.")
        filename = f"documents/{index:05d}.md"
        with (export / filename).open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(restored)
        new_id = uuid.uuid4().hex[:12]
        if new_id in document_ids:
            raise ValueError("Generated document id collision; use fresh output paths and retry.")
        document_ids.add(new_id)
        metadata = copy.deepcopy(document.metadata)
        history = metadata.setdefault("rag_rebuild_history", [])
        if not isinstance(history, list):
            raise ValueError("Existing rag_rebuild_history metadata must be a list.")
        rebuilt_at = utc_now()
        history.append({
            "source_document_id": document.id, "source_db": str(source),
            "source_snapshot": str(export / "source.snapshot.sqlite"),
            "source_chunker_version": document.chunker_version,
            "rebuilt_at": rebuilt_at.isoformat(),
        })
        rebuilt = replace(
            document, id=new_id, normalized_content=restored, checksum=checksum,
            status=DocumentStatus.STAGING, chunker_version=_CHUNKER_VERSION,
            ingested_at=rebuilt_at, supersedes_id=None, superseded_by_id=None, metadata=metadata,
        )
        chunks = chunker.chunk(rebuilt)
        validation = chunker.validate(rebuilt, chunks)
        if not validation.valid:
            raise ValueError(f"V5 validation failed for {document.id}: {'; '.join(validation.errors[:10])}")
        _validate_gap_coverage(document, chunks, gaps)
        if len(chunk_ids) + len(chunks) > _MAX_CHUNKS:
            raise ValueError("Rebuilt chunks exceed the 1,000,000 chunk safety limit.")
        for chunk in chunks:
            if chunk.id in chunk_ids:
                raise ValueError("Generated chunk id collision; use fresh output paths and retry.")
            chunk_ids.add(chunk.id)
            if chunk.chunk_type == "child" and conservative_tokens(chunk.contextual_text) > chunker.max_context_tokens:
                raise ValueError(f"Child {chunk.id} exceeds the complete embedding input budget.")
        parent_count = sum(chunk.chunk_type == "parent" for chunk in chunks)
        manifest["documents"].append({
            "old_document_id": document.id, "new_document_id": new_id,
            "logical_id": document.logical_id, "version": document.version,
            "source_chunker_version": document.chunker_version, "file": filename,
            "source_parent_ids": [parent["id"] for parent in parents[document.id]],
            "source_parent_count": len(parents[document.id]),
            "parent_count": parent_count, "child_count": len(chunks) - parent_count,
            "normalized_characters": len(restored), "normalized_sha256": checksum,
            "source_checksum": document.checksum, "normalized_checksum_equal": True,
            "raw_sha256": content_checksum(document.raw_content),
            "gap_count": len(gaps), "gap_characters": sum(gap["characters"] for gap in gaps),
            "gaps": gaps, "validation_warnings": validation.warnings,
        })
        prepared.append(_PreparedDocument(rebuilt, chunks))
    return prepared


def export_and_rebuild(
    source_db: Path, export_dir: Path, target_db: Path, *, max_context_tokens: int = 8192,
) -> Dict[str, Any]:
    """Rebuild active plain-text documents from a stable snapshot in a fresh V5 database.

    No embedding or model provider is constructed. Errors are raised and recorded
    in the newly owned export directory; a failed target must not serve traffic.
    Parsed provenance is unsupported and rejected during preflight.
    """
    source, export, target = _new_paths(Path(source_db), Path(export_dir), Path(target_db))
    chunker = MedicalParentChildChunker(version=_CHUNKER_VERSION, max_context_tokens=max_context_tokens)
    export.mkdir(parents=True, exist_ok=False)
    manifest: Dict[str, Any] = {
        "format_version": 1, "status": _RebuildStatus.EXPORTING.value,
        "source_db": str(source), "snapshot": "source.snapshot.sqlite",
        "target_db": str(target), "started_at": utc_now().isoformat(),
        "chunker_version": _CHUNKER_VERSION,
        "chunker_parameters": {"target_tokens": 250, "min_tokens": 80, "max_tokens": 400,
                               "max_context_tokens": max_context_tokens, "input_counter": "UTF-8 bytes"},
        "documents": [], "published_documents": 0, "embeddings_built": False,
        "target_ready": False,
    }
    try:
        _write_manifest(export, manifest)
        (export / "documents").mkdir()
        snapshot = export / "source.snapshot.sqlite"
        _snapshot(source, snapshot)
        manifest["snapshot_sha256"] = _file_checksum(snapshot)
        rows, parents, counts = _export_rows(snapshot, export)
        manifest["source_counts"] = counts
        manifest["status"] = _RebuildStatus.PREFLIGHT.value
        _write_manifest(export, manifest)
        prepared = _preflight(rows, parents, source, export, chunker, manifest)
        manifest["status"] = _RebuildStatus.BUILDING.value
        manifest["preflight_documents"] = len(prepared)
        _write_manifest(export, manifest)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb"):
            pass
        with closing(SQLiteRAGRepository(target)) as repository:
            for item in prepared:
                repository.insert_document(item.document)
                repository.insert_chunks(item.chunks)
            for item in prepared:
                repository.publish(item.document.id)
                manifest["published_documents"] += 1
            active = repository.list_documents(DocumentStatus.ACTIVE)
            if len(active) != len(prepared):
                raise ValueError("Target active document count differs from the preflight count.")
            lexical = build_bm25(repository)
            lexical.rebuild()
            manifest["lexical_backend"] = type(lexical).__name__
        with closing(_read_only(target)) as reader:
            _quick_check(reader)
        manifest.update({
            "status": _RebuildStatus.COMPLETE.value, "completed_at": utc_now().isoformat(),
            "target_ready": True, "target_sha256": _file_checksum(target),
            "parent_count": sum(item["parent_count"] for item in manifest["documents"]),
            "child_count": sum(item["child_count"] for item in manifest["documents"]),
            "sqlite_quick_check": "ok",
        })
        _write_manifest(export, manifest)
        return manifest
    except BaseException as error:
        manifest.update({
            "status": _RebuildStatus.FAILED.value, "failed_at": utc_now().isoformat(),
            "target_ready": False, "error": {"type": type(error).__name__, "message": str(error)},
        })
        try:
            _write_manifest(export, manifest)
        except Exception as manifest_error:
            if hasattr(error, "add_note"):
                error.add_note(f"Failed to persist the failure manifest: {manifest_error}")
        raise


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Export source parents and rebuild a fresh V5 RAG database offline.")
    parser.add_argument("--source-db", type=Path, required=True)
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--target-db", type=Path, required=True)
    parser.add_argument("--max-context-tokens", type=int, default=8192)
    arguments = parser.parse_args(argv)
    try:
        manifest = export_and_rebuild(
            arguments.source_db, arguments.export_dir, arguments.target_db,
            max_context_tokens=arguments.max_context_tokens,
        )
    except Exception as error:
        print(f"RAG rebuild failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps({
        "status": manifest["status"], "published_documents": manifest["published_documents"],
        "parent_count": manifest["parent_count"], "child_count": manifest["child_count"],
        "manifest": str(arguments.export_dir / "manifest.json"),
        "target_db": manifest["target_db"], "embeddings_built": False,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
