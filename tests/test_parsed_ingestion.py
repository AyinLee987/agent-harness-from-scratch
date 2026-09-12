from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path

import pytest

from agent import MockLLM
from agent.memory import LLMEmbeddingProvider
from agent.rag import (
    BM25Retriever, DenseRetriever, DocumentStatus, InMemoryRAGRepository,
    MedicalParentChildChunker, RAGIngestionService, SQLiteRAGRepository,
)
from agent.rag.parsing.models import ContentBlock, ParseLimits, ParsedDocument, SourceAsset, SourceRegion
from agent.rag.parsing.projection import project_parsed_document
from agent.rag.models import MedicalQuery


def _parsed(blocks=None, *, media_type="application/pdf", requires_review=True):
    return ParsedDocument(
        asset=SourceAsset("guide.pdf", media_type, "a" * 64, 200, "asset-1"),
        parser_name="fake-pdf", parser_version="1",
        blocks=blocks if blocks is not None else [
            ContentBlock("First page source text.", block_id="block-1",
                         source_regions=[SourceRegion(page=1)]),
        ],
        requires_review=requires_review,
    )


def _runtime(repository=None):
    repository = repository or InMemoryRAGRepository()
    bm25 = BM25Retriever(repository)
    dense = DenseRetriever(repository, LLMEmbeddingProvider(MockLLM(), model_id="test:parsed"))
    service = RAGIngestionService(
        repository, MedicalParentChildChunker(target_tokens=20, min_tokens=5, max_tokens=40),
        [bm25, dense],
    )
    return repository, bm25, dense, service


def _ingest(service, parsed, **kwargs):
    return service.ingest_parsed(parsed, logical_id="parsed/guide", title="指南", reviewed=True, **kwargs)


def test_unknown_image_extraction_is_not_rendered_as_verified_original():
    from agent.rag import RAGPipeline, format_evidence_context

    parsed = _parsed(media_type="image/png")
    parsed.blocks[0].extraction_method = "image_unverified"
    repository, bm25, dense, service = _runtime()
    _ingest(service, parsed)
    text = format_evidence_context(RAGPipeline(repository, bm25, dense).retrieve("First page source"))
    assert "the image extraction method is unverified" in text
    assert "do not treat this as verified source text" in text


def test_nfkc_projection_maps_both_parent_and_child_to_original_pages():
    parsed = _parsed([
        ContentBlock("ＡＢＣ ﬁ 跨页正文。  \r\n第二行。", block_id="page-one",
                     source_regions=[SourceRegion(page=1, bbox=[10, 20, 200, 300])]),
        ContentBlock("第二页的补充证据。", block_id="page-two",
                     source_regions=[SourceRegion(page=2)]),
    ])
    repository, _, _, service = _runtime()
    result = _ingest(service, parsed)
    normalized = result.document.normalized_content
    assert "ABC fi" in normalized
    assert "\r" not in normalized
    assert any(chunk.chunk_type == "parent" for chunk in result.chunks)
    assert any(chunk.chunk_type == "child" for chunk in result.chunks)
    for chunk in result.chunks:
        provenance = chunk.metadata["parsing"]
        assert provenance["asset_id"] == "asset-1"
        assert provenance["block_ids"]
        assert normalized[chunk.char_start:chunk.char_end] == chunk.text
        for span in provenance["block_spans"]:
            assert normalized[span["start"]:span["end"]] in chunk.text
        assert chunk.page_start in (1, 2)
        assert chunk.page_end in (1, 2)
    parent = next(chunk for chunk in result.chunks if chunk.chunk_type == "parent")
    assert (parent.page_start, parent.page_end) == (1, 2)
    assert parent.metadata["parsing"]["source_regions"][0]["bbox"] == [10, 20, 200, 300]
    assert repository.get_chunk(parent.id).metadata == parent.metadata


def test_explicit_table_spans_do_not_attribute_intermediate_rows_to_later_chunks():
    parsed = _parsed([
        ContentBlock("| Population | Recommendation |\n| --- | --- |", block_type="table",
                     block_id="table-header", source_regions=[SourceRegion(page=1)]),
        ContentBlock("| One | first recommendation |", block_type="table",
                     block_id="table-row-one", source_regions=[SourceRegion(page=2)]),
        ContentBlock("| Two | second recommendation |", block_type="table",
                     block_id="table-row-two", source_regions=[SourceRegion(page=3)]),
    ])
    _, _, _, service = _runtime()
    service.chunker = MedicalParentChildChunker(target_tokens=20, min_tokens=5, max_tokens=25)
    result = _ingest(service, parsed)
    last = next(chunk for chunk in result.chunks if chunk.chunk_type == "child" and "second recommendation" in chunk.text)
    assert last.metadata["source_format"] == "markdown_table"
    assert last.metadata["parsing"]["block_ids"] == ["table-header", "table-row-two"]
    assert {region["page"] for region in last.metadata["parsing"]["source_regions"]} == {1, 3}
    assert (last.page_start, last.page_end) == (1, 3)
    assert "table-row-one" not in last.metadata["parsing"]["block_ids"]


def test_structural_sections_remain_in_context_and_ocr_columns_are_not_invented():
    parsed = _parsed([
        ContentBlock("成人信息。", block_id="adult", section_path=["指南", "成人"]),
        ContentBlock("A       B\n10      20", block_id="ocr", section_path=["指南", "儿童"],
                     extraction_method="ocr"),
    ])
    _, _, _, service = _runtime()
    result = _ingest(service, parsed)
    child = next(chunk for chunk in result.chunks if chunk.chunk_type == "child" and "10" in chunk.text)
    assert child.section_path == ["指南", "儿童"]
    assert "markdown_table" != child.metadata.get("source_format")
    assert child.metadata["parsing"]["extraction_methods"] == ["ocr"]
    assert "10      20" in child.text
    assert child.page_start is None and child.page_end is None


@pytest.mark.parametrize("media_type", ["application/pdf", "image/png", "audio/wav"])
@pytest.mark.parametrize("requires_review", [True, False])
def test_media_requires_explicit_review_even_if_parser_forgets_flag(media_type, requires_review):
    repository, _, _, service = _runtime()
    with pytest.raises(ValueError, match="reviewed"):
        service.ingest_parsed(_parsed(media_type=media_type, requires_review=requires_review),
                              logical_id="blocked", title="Unreviewed")
    assert repository.list_documents() == []


def test_reviewed_media_is_indexed_with_provenance_and_warnings():
    _, bm25, dense, service = _runtime()
    parsed = _parsed()
    parsed.warnings = ["Please review the source layout."]
    result = _ingest(service, parsed, publisher="Test publisher", metadata={"license": "test"})
    assert result.document.status == DocumentStatus.ACTIVE
    assert result.document.parser_version == "fake-pdf:1"
    assert result.document.metadata["license"] == "test"
    assert result.document.metadata["parsing"]["reviewed"] is True
    assert parsed.warnings[0] in result.warnings
    query = MedicalQuery("source", "source", ["source"], ["source"])
    assert bm25.search(query)
    assert dense.search(query)


@pytest.mark.parametrize("blocks", [[], [ContentBlock(" \n ")], [ContentBlock("", block_type="image")]])
def test_empty_extraction_is_never_published_even_when_reviewed(blocks):
    repository, _, _, service = _runtime()
    with pytest.raises(ValueError, match="textual content"):
        _ingest(service, _parsed(blocks))
    assert repository.list_documents() == []


def test_identical_reparse_is_idempotent_despite_new_runtime_identifiers():
    repository, _, _, service = _runtime()
    parsed = _parsed()
    first = _ingest(service, parsed)
    reparse = copy.deepcopy(parsed)
    reparse.asset.asset_id = "another-asset"
    reparse.asset.filename = "renamed.pdf"
    reparse.asset.storage_key = "other/path.pdf"
    reparse.blocks[0].block_id = "another-block"
    second = _ingest(service, reparse)
    assert second.skipped
    assert second.document.id == first.document.id
    assert len(repository.list_documents()) == 1


@pytest.mark.parametrize("change", ["parser_version", "source_sha", "page", "bbox", "method", "metadata", "block_metadata"])
def test_same_text_republishes_when_parser_or_source_structure_changes(change):
    repository, _, _, service = _runtime()
    parsed = _parsed()
    first = _ingest(service, parsed)
    changed = copy.deepcopy(parsed)
    if change == "parser_version":
        changed.parser_version = "2"
    elif change == "source_sha":
        changed.asset.sha256 = "b" * 64
    elif change == "page":
        changed.blocks[0].source_regions[0].page = 2
    elif change == "bbox":
        changed.blocks[0].source_regions[0].bbox = [1, 2, 3, 4]
    elif change == "method":
        changed.blocks[0].extraction_method = "ocr"
    elif change == "metadata":
        changed.metadata["config_fingerprint"] = "changed-model"
    else:
        changed.blocks[0].metadata["quality_flags"] = ["uncertain_layout"]
    second = _ingest(service, changed)
    assert not second.skipped
    assert second.document.checksum == first.document.checksum
    assert second.document.metadata["parsing"]["fingerprint"] != first.document.metadata["parsing"]["fingerprint"]
    assert repository.get_document(first.document.id).status == DocumentStatus.SUPERSEDED
    assert second.document.supersedes_id == first.document.id


def test_plain_and_parsed_identity_do_not_silently_reuse_each_others_document():
    _, _, _, service = _runtime()
    parsed = _parsed()
    plain = service.ingest_text(logical_id="parsed/guide", title="指南", content=parsed.blocks[0].text)
    media = _ingest(service, parsed)
    assert not media.skipped
    assert media.document.supersedes_id == plain.document.id
    text_again = service.ingest_text(logical_id="parsed/guide", title="指南", content=parsed.blocks[0].text)
    assert not text_again.skipped
    assert text_again.document.supersedes_id == media.document.id
    assert service.ingest_text(logical_id="parsed/guide", title="指南", content=parsed.blocks[0].text).skipped


def test_failed_index_does_not_replace_previously_published_parsed_document():
    class FailingIndexer:
        def index_document(self, document, chunks):
            raise RuntimeError("index unavailable")

    repository, _, _, service = _runtime()
    parsed = _parsed()
    first = _ingest(service, parsed)
    parsed.parser_version = "2"
    service.indexers.append(FailingIndexer())
    with pytest.raises(RuntimeError, match="index unavailable"):
        _ingest(service, parsed)
    assert repository.get_document(first.document.id).status == DocumentStatus.ACTIVE
    assert len(repository.list_documents(DocumentStatus.FAILED)) == 1
    assert all(chunk.document_id == first.document.id for chunk in repository.active_chunks())


def test_caller_metadata_cannot_forge_reserved_parsing_identity():
    repository, _, _, service = _runtime()
    forged = {"parsing": {"fingerprint": "fake", "reviewed": True}}
    with pytest.raises(ValueError, match="reserved"):
        _ingest(service, _parsed(), metadata=forged)
    with pytest.raises(ValueError, match="reserved"):
        service.ingest_text(logical_id="test", title="Test", content="text", metadata=forged)
    assert not repository.list_documents()


def test_audio_locations_preserve_timestamps_without_fabricated_page_numbers():
    parsed = _parsed([
        ContentBlock("Transcribed source.", block_id="segment-1", block_type="transcript",
                     extraction_method="speech_to_text",
                     source_regions=[SourceRegion(start_seconds=1.2, end_seconds=3.4)]),
    ], media_type="audio/wav")
    _, _, _, service = _runtime()
    result = _ingest(service, parsed)
    for chunk in result.chunks:
        assert chunk.page_start is None and chunk.page_end is None
        region = chunk.metadata["parsing"]["source_regions"][0]
        assert (region["start_seconds"], region["end_seconds"]) == (1.2, 3.4)


def test_sqlite_round_trip_preserves_parsed_provenance(tmp_path: Path):
    path = tmp_path / "parsed.sqlite"
    repository = SQLiteRAGRepository(path)
    try:
        _, _, _, service = _runtime(repository)
        result = _ingest(service, _parsed())
    finally:
        repository.close()
    reopened = SQLiteRAGRepository(path)
    try:
        document = reopened.get_document(result.document.id)
        assert document.metadata["parsing"] == result.document.metadata["parsing"]
        assert reopened.chunks_for_document(document.id)[0].metadata == result.chunks[0].metadata
    finally:
        reopened.close()


def test_configured_limits_are_respected_by_direct_parsed_ingestion():
    _, _, _, service = _runtime()
    parsed = _parsed()
    parsed.blocks[0].source_regions[0].page = 250
    with pytest.raises(ValueError, match="page"):
        _ingest(service, parsed)
    result = _ingest(service, parsed, parse_limits=replace(ParseLimits(), max_pages=300))
    assert result.chunks[0].page_start == 250


def test_projection_does_not_mutate_parser_output():
    parsed = _parsed()
    before = parsed.to_dict()
    projection = project_parsed_document(parsed)
    assert projection.text == parsed.blocks[0].text
    assert parsed.to_dict() == before


@pytest.mark.parametrize("reviewed", ["false", "true", 1, None])
def test_review_flag_cannot_be_coerced_from_truthy_values(reviewed):
    repository, _, _, service = _runtime()
    with pytest.raises(ValueError, match="boolean"):
        service.ingest_parsed(_parsed(), logical_id="blocked", title="Blocked", reviewed=reviewed)
    assert repository.list_documents() == []


def test_projection_budget_includes_synthetic_section_headings():
    parsed = _parsed([ContentBlock("body", section_path=["Heading exceeding tiny limit"])])
    with pytest.raises(ValueError, match="projection exceeds"):
        project_parsed_document(parsed, limits=replace(ParseLimits(), max_output_chars=10))


@pytest.mark.parametrize("legacy_metadata", [None, "unstructured legacy value", []])
def test_legacy_parsing_metadata_cannot_break_new_parsed_publication(legacy_metadata):
    repository, _, _, service = _runtime()
    parsed = _parsed()
    first = service.ingest_text(logical_id="parsed/guide", title="指南", content=parsed.blocks[0].text,
                                parser_version="fake-pdf:1")
    stored = repository.get_document(first.document.id)
    stored.metadata["parsing"] = legacy_metadata
    repository.update_document(stored)
    result = _ingest(service, parsed)
    assert not result.skipped
    assert result.document.supersedes_id == first.document.id
