"""An offline rebuild must preserve source evidence and fail before unsafe publication."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest

from agent.rag.chunking import MedicalParentChildChunker, normalize_document_text
from agent.rag.limits import conservative_tokens
from agent.rag.models import Chunk, Document, DocumentStatus
from agent.rag.repository import SQLiteRAGRepository, content_checksum
from app import rag_rebuild


def _document(
    raw: str = "# Source heading\n\nFirst source paragraph.\n\n## Second heading\n\nSecond source paragraph.\n",
    *, logical_id: str = "source-one", status: DocumentStatus = DocumentStatus.ACTIVE,
    metadata: Optional[Dict[str, Any]] = None,
) -> Document:
    normalized = normalize_document_text(raw)
    return Document(
        logical_id=logical_id, title="Source heading", raw_content=raw,
        normalized_content=normalized, checksum=content_checksum(normalized),
        status=status, version="2024.7", source_url="https://example.invalid/original",
        publisher="Original publisher", document_type="guideline", jurisdiction="test",
        language="en", parser_version="plain-structure-v1", chunker_version="medical-parent-child-v2",
        published_at=datetime(2020, 1, 2, tzinfo=timezone.utc),
        effective_at=datetime(2021, 3, 4, tzinfo=timezone.utc),
        reviewed_at=datetime(2022, 5, 6, tzinfo=timezone.utc),
        ingested_at=datetime(2023, 7, 8, tzinfo=timezone.utc),
        metadata=metadata if metadata is not None else {"license": "fixture", "nested": {"keep": [1, "原文"]}},
    )


def _parents(document: Document) -> List[Chunk]:
    return [chunk for chunk in MedicalParentChildChunker().chunk(document) if chunk.chunk_type == "parent"]


def _write_source(
    path: Path, documents: Sequence[Document], *, parents: Optional[Dict[str, List[Chunk]]] = None,
) -> None:
    with closing(SQLiteRAGRepository(path)) as repository:
        for document in documents:
            repository.insert_document(document)
            selected = parents[document.id] if parents is not None else _parents(document)
            repository.insert_chunks(selected)
            repository.insert_chunks([
                replace(parent, id=f"old-child-{index}-{document.id}", chunk_type="child", parent_chunk_id=parent.id)
                for index, parent in enumerate(selected)
            ])


def _paths(tmp_path: Path) -> Tuple[Path, Path, Path]:
    return tmp_path / "source.sqlite", tmp_path / "exports", tmp_path / "target.sqlite"


def _manifest(export: Path) -> Dict[str, Any]:
    return json.loads((export / "manifest.json").read_text(encoding="utf-8"))


def test_rebuild_retains_full_source_payload_history_snapshot_and_exact_heading_gaps(tmp_path: Path) -> None:
    source, export, target = _paths(tmp_path)
    historical = _document("Retired body.", status=DocumentStatus.SUPERSEDED)
    active = _document(
        "# Source heading\r\n\r\nFirst source paragraph.  \r\n\r\n## Second heading\r\n\r\nSecond source paragraph.\r\n",
    )
    active.supersedes_id = historical.id
    active.superseded_by_id = "retained-only-in-export"
    historical.superseded_by_id = active.id
    failed = _document("Failed source.", logical_id="failed", status=DocumentStatus.FAILED)
    withdrawn = _document("Withdrawn source.", logical_id="withdrawn", status=DocumentStatus.WITHDRAWN)
    _write_source(source, [historical, active, failed, withdrawn])
    original_bytes = source.read_bytes()
    original_checksum = rag_rebuild._file_checksum(source)

    result = rag_rebuild.export_and_rebuild(source, export, target)

    assert result == _manifest(export)
    assert result["status"] == "complete"
    assert result["source_counts"]["active_documents"] == result["published_documents"] == 1
    assert result["source_counts"]["history_documents"] == 3
    assert result["source_counts"]["document_statuses"] == {
        "active": 1, "superseded": 1, "failed": 1, "withdrawn": 1,
    }
    assert result["embeddings_built"] is False
    assert result["sqlite_quick_check"] == "ok"
    assert source.read_bytes() == original_bytes
    assert rag_rebuild._file_checksum(source) == original_checksum
    document_payloads = [json.loads(line) for line in (export / "documents.jsonl").read_text(encoding="utf-8").splitlines()]
    assert document_payloads == [json.loads(SQLiteRAGRepository._json(active))]
    parent_payloads = [json.loads(line) for line in (export / "parents.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(parent_payloads) == 2
    assert {item["document_id"] for item in parent_payloads} == {active.id}
    exported = (export / "documents" / "00001.md").read_bytes().decode("utf-8")
    assert exported == active.normalized_content
    assert exported != "".join(item["text"] for item in parent_payloads)
    detail = result["documents"][0]
    assert detail["old_document_id"] == active.id
    assert detail["gap_characters"] > 0 and detail["gap_count"] > 0
    assert detail["normalized_checksum_equal"] is True
    assert detail["normalized_sha256"] == active.checksum
    for gap in detail["gaps"]:
        expected = active.normalized_content[gap["start"]:gap["end"]]
        assert gap["sha256"] == content_checksum(expected)
        assert gap["characters"] == len(expected)
    with closing(sqlite3.connect((export / "source.snapshot.sqlite").as_uri() + "?mode=ro", uri=True)) as snapshot:
        assert snapshot.execute("SELECT COUNT(*) FROM rag_documents").fetchone()[0] == 4
        assert snapshot.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    with closing(SQLiteRAGRepository(target)) as repository:
        documents = repository.list_documents()
        assert len(documents) == 1
        rebuilt = documents[0]
        assert rebuilt.id == detail["new_document_id"] != active.id
        assert rebuilt.status == DocumentStatus.ACTIVE
        assert rebuilt.chunker_version == "medical-parent-child-v5"
        assert rebuilt.supersedes_id is None and rebuilt.superseded_by_id is None
        assert rebuilt.ingested_at > active.ingested_at
        for field in (
            "logical_id", "title", "raw_content", "normalized_content", "checksum", "version",
            "source_url", "publisher", "document_type", "jurisdiction", "language",
            "parser_version", "published_at", "effective_at", "reviewed_at",
        ):
            assert getattr(rebuilt, field) == getattr(active, field)
        assert all(rebuilt.metadata[key] == value for key, value in active.metadata.items())
        assert rebuilt.metadata["rag_rebuild_history"][-1]["source_document_id"] == active.id
        chunks = repository.chunks_for_document(rebuilt.id)
        assert MedicalParentChildChunker().validate(rebuilt, chunks).valid
        for parent in (item for item in chunks if item.chunk_type == "parent"):
            children = sorted((item for item in chunks if item.parent_chunk_id == parent.id), key=lambda item: item.char_start)
            assert "".join(item.text for item in children) == parent.text


@pytest.mark.parametrize("fault", ["wrong_text", "overlap", "missing_all", "missing_one", "checksum"])
def test_invalid_parent_sources_fail_before_creating_or_publishing_target(tmp_path: Path, fault: str) -> None:
    source, export, target = _paths(tmp_path)
    valid = _document(logical_id="valid")
    invalid = _document(logical_id="invalid")
    bad_parents = _parents(invalid)
    if fault == "wrong_text":
        bad_parents[0].text = "Changed source text."
    elif fault == "overlap":
        bad_parents.append(replace(bad_parents[0], id="overlapping-parent"))
    elif fault == "missing_all":
        bad_parents = []
    elif fault == "missing_one":
        bad_parents.pop()
    elif fault == "checksum":
        invalid.checksum = "0" * 64
    _write_source(source, [valid, invalid], parents={valid.id: _parents(valid), invalid.id: bad_parents})
    original = source.read_bytes()
    with pytest.raises(ValueError, match="source slice|overlapping|missing parent|checksum"):
        rag_rebuild.export_and_rebuild(source, export, target)
    result = _manifest(export)
    assert result["status"] == "failed" and result["target_ready"] is False
    assert result["published_documents"] == 0
    assert not target.exists()
    assert (export / "source.snapshot.sqlite").is_file()
    assert len((export / "documents.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    assert (export / "documents" / "00001.md").is_file()
    assert source.read_bytes() == original


def test_duplicate_active_logical_ids_are_rejected_before_publish(tmp_path: Path) -> None:
    source, export, target = _paths(tmp_path)
    _write_source(source, [_document(), _document("Another active version.")])
    with pytest.raises(ValueError, match="Duplicate ACTIVE logical_id"):
        rag_rebuild.export_and_rebuild(source, export, target)
    assert not target.exists()
    assert _manifest(export)["published_documents"] == 0


@pytest.mark.parametrize("location,key", [("document", "parsing"), ("document", "context_parsing"), ("parent", "context_parsing")])
def test_parsed_sources_require_explicit_provenance_rebuild(tmp_path: Path, location: str, key: str) -> None:
    source, export, target = _paths(tmp_path)
    document = _document()
    parents = _parents(document)
    if location == "document":
        document.metadata[key] = {}
    else:
        parents[0].metadata[key] = {"source_format": "pdf"}
    _write_source(source, [document], parents={document.id: parents})
    with pytest.raises(ValueError, match="requires rebuilt provenance"):
        rag_rebuild.export_and_rebuild(source, export, target)
    assert not target.exists()
    assert _manifest(export)["status"] == "failed"


@pytest.mark.parametrize("existing", ["export", "target", "source_as_target", "source_as_export", "same_outputs", "snapshot_target", "target_sidecar", "hardlink"])
def test_existing_and_aliased_paths_cannot_overwrite_source_or_user_files(tmp_path: Path, existing: str) -> None:
    source, export, target = _paths(tmp_path)
    _write_source(source, [_document()])
    original = source.read_bytes()
    protected: Optional[Path] = None
    if existing == "export":
        export.mkdir()
        protected = export / "user.txt"
    elif existing == "target":
        protected = target
    elif existing == "source_as_target":
        target = source.parent / "." / source.name
    elif existing == "source_as_export":
        export = source
    elif existing == "same_outputs":
        target = export
    elif existing == "snapshot_target":
        target = export / "source.snapshot.sqlite"
    elif existing == "target_sidecar":
        protected = Path(str(target) + "-wal")
    elif existing == "hardlink":
        os.link(source, target)
    if protected is not None:
        protected.write_text("Keep the user's file.", encoding="utf-8")
    with pytest.raises((ValueError, FileExistsError)):
        rag_rebuild.export_and_rebuild(source, export, target)
    assert source.read_bytes() == original
    if protected is not None:
        assert protected.read_text(encoding="utf-8") == "Keep the user's file."


def test_rebuild_preserves_prior_provenance_entries(tmp_path: Path) -> None:
    source, export, target = _paths(tmp_path)
    previous = {"source_document_id": "earlier", "source_chunker_version": "v1"}
    document = _document(metadata={"rag_rebuild_history": [previous], "ordinary": "unchanged"})
    _write_source(source, [document])
    rag_rebuild.export_and_rebuild(source, export, target)
    with closing(SQLiteRAGRepository(target)) as repository:
        rebuilt = repository.list_documents()[0]
    assert rebuilt.metadata["rag_rebuild_history"][0] == previous
    assert rebuilt.metadata["rag_rebuild_history"][1]["source_document_id"] == document.id
    assert document.metadata["rag_rebuild_history"] == [previous]
    assert rebuilt.metadata["ordinary"] == "unchanged"


def test_rebuild_rejects_reserved_metadata_collision_without_overwriting_it(tmp_path: Path) -> None:
    source, export, target = _paths(tmp_path)
    _write_source(source, [_document(metadata={"rag_rebuild_history": "User-authored value"})])
    with pytest.raises(ValueError, match="must be a list"):
        rag_rebuild.export_and_rebuild(source, export, target)
    payload = json.loads((export / "documents.jsonl").read_text(encoding="utf-8"))
    assert payload["metadata"]["rag_rebuild_history"] == "User-authored value"
    assert not target.exists()


def test_long_old_parent_is_fully_covered_by_bounded_v5_children(tmp_path: Path) -> None:
    source, export, target = _paths(tmp_path)
    document = _document("甲乙丙丁" * 3000)
    parent = Chunk(
        document_id=document.id, text=document.normalized_content, contextual_text=document.normalized_content,
        section_path=[document.title], sequence=0, chunk_type="parent",
        char_start=0, char_end=len(document.normalized_content),
    )
    _write_source(source, [document], parents={document.id: [parent]})
    result = rag_rebuild.export_and_rebuild(source, export, target, max_context_tokens=2048)
    with closing(SQLiteRAGRepository(target)) as repository:
        rebuilt = repository.list_documents()[0]
        children = sorted(repository.active_chunks(), key=lambda chunk: chunk.char_start)
    assert result["child_count"] > 1
    assert "".join(chunk.text for chunk in children) == document.normalized_content
    assert rebuilt.raw_content == document.raw_content
    assert all(chunk.token_count <= 400 and conservative_tokens(chunk.contextual_text) <= 2048 for chunk in children)
    assert all(chunk.metadata.get("context_spans") for chunk in children)


def test_online_read_only_backup_includes_committed_wal_content(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, export, target = _paths(tmp_path)
    document = _document()
    connection_calls: List[Tuple[str, bool]] = []
    original_connect = sqlite3.connect

    def recorded_connect(database: Any, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        connection_calls.append((str(database), kwargs.get("uri", False)))
        return original_connect(database, *args, **kwargs)

    with closing(SQLiteRAGRepository(source)) as repository:
        repository._connection.execute("PRAGMA journal_mode=WAL")
        repository.insert_document(document)
        repository.insert_chunks(_parents(document))
        assert Path(str(source) + "-wal").stat().st_size > 0
        original_bytes = source.read_bytes()
        monkeypatch.setattr(sqlite3, "connect", recorded_connect)
        result = rag_rebuild.export_and_rebuild(source, export, target)
        assert source.read_bytes() == original_bytes
    assert result["published_documents"] == 1
    source_calls = [call for call in connection_calls if source.as_uri() in call[0]]
    assert source_calls == [(source.as_uri() + "?mode=ro", True)]
    assert all("immutable" not in database for database, _ in connection_calls)
    with closing(SQLiteRAGRepository(target)) as repository:
        assert repository.list_documents()[0].normalized_content == document.normalized_content


def test_publish_failure_keeps_artifacts_and_explicit_failed_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, export, target = _paths(tmp_path)
    _write_source(source, [_document(logical_id="first"), _document(logical_id="second")])
    original = source.read_bytes()

    class FailingPublishRepository(SQLiteRAGRepository):
        def publish(self, document_id: str) -> Document:
            if self.list_documents(DocumentStatus.ACTIVE):
                raise RuntimeError("Synthetic second publish failure.")
            return super().publish(document_id)

    monkeypatch.setattr(rag_rebuild, "SQLiteRAGRepository", FailingPublishRepository)
    with pytest.raises(RuntimeError, match="Synthetic second publish failure"):
        rag_rebuild.export_and_rebuild(source, export, target)
    result = _manifest(export)
    assert result["status"] == "failed"
    assert result["target_ready"] is False
    assert result["preflight_documents"] == 2 and result["published_documents"] == 1
    assert result["error"]["type"] == "RuntimeError"
    assert target.is_file() and (export / "source.snapshot.sqlite").is_file()
    assert source.read_bytes() == original


@pytest.mark.parametrize("can_write_failure_manifest", [True, False])
def test_partial_manifest_write_cannot_mask_original_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, can_write_failure_manifest: bool,
) -> None:
    source, export, target = _paths(tmp_path)
    _write_source(source, [_document()])
    original = source.read_bytes()
    original_dump = json.dump
    failure = OSError("Synthetic initial manifest write failure.")
    calls = 0

    def fail_initial_dump(value: Any, stream: Any, *args: Any, **kwargs: Any) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            stream.write('{"unfinished":')
            raise failure
        if not can_write_failure_manifest:
            raise RuntimeError("Synthetic failure while recording the original error.")
        original_dump(value, stream, *args, **kwargs)

    monkeypatch.setattr(rag_rebuild.json, "dump", fail_initial_dump)
    with pytest.raises(OSError, match="Synthetic initial manifest write failure") as captured:
        rag_rebuild.export_and_rebuild(source, export, target)
    assert captured.value is failure
    assert calls == 2
    assert not list(export.glob("*.tmp"))
    assert not target.exists()
    assert source.read_bytes() == original
    if can_write_failure_manifest:
        result = _manifest(export)
        assert result["status"] == "failed" and result["target_ready"] is False
        assert result["error"] == {"type": "OSError", "message": str(failure)}
    else:
        assert not (export / "manifest.json").exists()


def test_cli_runs_the_offline_rebuild_and_reports_its_manifest(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source, export, target = _paths(tmp_path)
    _write_source(source, [_document()])
    arguments = ["--source-db", str(source), "--export-dir", str(export), "--target-db", str(target)]
    assert rag_rebuild.main(arguments) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "complete" and report["embeddings_built"] is False
    assert Path(report["manifest"]).is_file()
    assert rag_rebuild.main(arguments) == 1
    assert "must be new" in capsys.readouterr().err
