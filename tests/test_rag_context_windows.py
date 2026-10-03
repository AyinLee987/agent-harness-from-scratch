"""Neighbor text must retain provenance and never change the original evidence."""

from __future__ import annotations

from dataclasses import replace
from typing import List

import pytest

from agent.rag.chunking import MedicalParentChildChunker
from agent.rag.context import RAGContextProvider
from agent.rag.ingestion import RAGIngestionService
from agent.rag.models import EvidenceStatus, MedicalQuery, RetrievalFilters, RetrievalHit
from agent.rag.parsing.models import ContentBlock, ParsedDocument, SourceAsset, SourceRegion
from agent.rag.pipeline import CitationCounter, RAGPipeline, assemble_evidence_context
from agent.rag.repository import InMemoryRAGRepository
from agent.rag.retrieval import BM25Retriever
from agent.rag.trace import capture_retrieval_trace
from app.citations import build_citation_snapshot


class _Retriever:
    name = "pinned"

    def __init__(self, ids: List[str]) -> None:
        self.ids = ids

    def search(self, query: MedicalQuery, limit: int = 20) -> List[RetrievalHit]:
        return [RetrievalHit(chunk_id, 1.0, index + 1, self.name)
                for index, chunk_id in enumerate(self.ids[:limit])]


def _parsed_bundle():
    repository = InMemoryRAGRepository()
    parsed = ParsedDocument(
        asset=SourceAsset("record.pdf", "application/pdf", "a" * 64, 100, "asset"),
        parser_name="offline", parser_version="1", requires_review=True,
        blocks=[
            ContentBlock("Instrument Atlas uses the named protocol.", block_id="native",
                         extraction_method="native_text", source_regions=[SourceRegion(page=1)]),
            ContentBlock("The described protocol includes a purple marker.", block_id="generated",
                         extraction_method="image_model_description", source_regions=[SourceRegion(page=2)]),
        ],
    )
    service = RAGIngestionService(repository, MedicalParentChildChunker(target_tokens=12, min_tokens=2, max_tokens=16))
    result = service.ingest_parsed(parsed, logical_id="parsed", title="Record", reviewed=True)
    child = next(chunk for chunk in result.chunks if chunk.chunk_type == "child" and "Atlas" in chunk.text)
    assert "purple" not in child.text
    assert child.metadata["parsing"]["extraction_methods"] == ["native_text"]
    pipeline = RAGPipeline(repository, _Retriever([child.id]), None)
    return repository, child, pipeline


def test_expanded_parsed_window_preserves_neighbor_generated_warning_and_page_range() -> None:
    repository, child, pipeline = _parsed_bundle()
    bundle = pipeline.retrieve("What protocol does Atlas use?")
    assembled = assemble_evidence_context(bundle)
    assert "purple" in assembled.text
    assert "image_model_description" in assembled.text
    assert "not direct source text" in assembled.text
    assert "Original pages: 1-2" in assembled.text
    assert repository.get_chunk(child.id).text == child.text
    assert bundle.evidence[0].chunk.page_end == 1
    assert child.metadata["context_parsing"]["block_ids"] == ["native", "generated"]


def test_initial_delivery_trace_matches_actual_expanded_prompt_once() -> None:
    _, child, pipeline = _parsed_bundle()
    traces = []
    with capture_retrieval_trace(traces.append):
        messages = RAGContextProvider(pipeline).prepare("What protocol does Atlas use?")
    assert len(traces) == 1
    delivery = traces[0]["delivery"]
    assert delivery["selected_ids"] == [child.id]
    assert "purple" not in traces[0]["evidence"][0]["text"]
    assert "purple" in delivery["source_windows"][0]["text"]
    assert delivery["source_windows"][0]["text"] in messages[0]["content"]


@pytest.mark.parametrize("merge_children", [False, True])
def test_answer_snapshot_keeps_neighbor_generated_warning_and_full_window_pages(merge_children: bool) -> None:
    repository, child, pipeline = _parsed_bundle()
    if merge_children:
        ids = [chunk.id for chunk in repository.chunks_for_document(child.document_id) if chunk.chunk_type == "child"]
        pipeline = RAGPipeline(repository, _Retriever(ids), None)
    traces = []
    with capture_retrieval_trace(traces.append):
        messages = RAGContextProvider(pipeline).prepare("What protocol does Atlas use?")
    result = build_citation_snapshot(traces)
    assert len(result["sources"]) == 1
    source = result["sources"][0]
    assert source["asset_id"] == "asset"
    assert source["extraction_methods"] == ["native_text", "image_model_description"]
    assert (source["page_start"], source["page_end"]) == (1, 2)
    assert "purple" in source["text"]
    assert source["text"] in messages[0]["content"]
    assert not source["metadata_truncated"]
    assert not result["truncated"]
    if merge_children:
        assert len(source["chunk_ids"]) > 1


def test_unexpanded_parsed_window_uses_its_chunk_provenance_and_pages() -> None:
    _, _, pipeline = _parsed_bundle()
    bundle = pipeline.retrieve("Atlas")
    bundle.evidence[0].chunk.metadata.pop("context_spans")
    assembled = assemble_evidence_context(bundle)
    window = assembled.source_windows[0]
    assert window["asset_id"] == "asset"
    assert window["extraction_methods"] == ["native_text"]
    assert (window["page_start"], window["page_end"]) == (1, 1)
    assert "purple" not in window["text"]


@pytest.mark.parametrize("corruption", ["outside-parent", "wrong-document", "missing-provenance"])
def test_unverifiable_neighbor_source_is_omitted_instead_of_reading_other_text(corruption: str) -> None:
    _, _, pipeline = _parsed_bundle()
    bundle = pipeline.retrieve("Atlas")
    item = bundle.evidence[0]
    if corruption == "outside-parent":
        item.chunk.metadata["context_spans"] = [{"start": 0, "end": len(item.document.normalized_content) + 1}]
    elif corruption == "wrong-document":
        item.parent_chunk = replace(item.parent_chunk, document_id="another-document")
    else:
        item.chunk.metadata.pop("context_parsing")
    assembled = assemble_evidence_context(bundle)
    assert assembled.status == EvidenceStatus.INSUFFICIENT
    assert assembled.omitted_ids == [item.chunk.id]
    assert not assembled.source_windows
    assert "purple" not in assembled.text


def test_identical_words_from_distinct_documents_keep_both_sources() -> None:
    repository = InMemoryRAGRepository()
    service = RAGIngestionService(repository, MedicalParentChildChunker())
    ids = []
    for name in ("First source", "Second source"):
        result = service.ingest_text(logical_id=name, title=name, content="Same observation.")
        ids.append(next(chunk.id for chunk in result.chunks if chunk.chunk_type == "child"))
    bundle = RAGPipeline(repository, _Retriever(ids), None).retrieve("observation")
    assert {item.chunk.id for item in bundle.evidence} == set(ids)
    counter = CitationCounter(8)
    context = assemble_evidence_context(bundle, counter)
    assert set(context.selected_ids) == set(ids)
    assert len(context.source_windows) == 2
    assert "[E8]" in context.text and "[E9]" in context.text
    assert counter.take(0) == 10


def test_missing_budget_does_not_hide_an_existing_conflict_status() -> None:
    _, _, pipeline = _parsed_bundle()
    bundle = pipeline.retrieve("Atlas")
    bundle.status = EvidenceStatus.CONFLICTING
    context = assemble_evidence_context(bundle, max_tokens=300)
    assert context.status == EvidenceStatus.CONFLICTING
    assert context.omitted_ids
    assert "Evidence omitted" in context.text


def test_complete_merged_window_fits_without_an_interim_omission_notice() -> None:
    repository = InMemoryRAGRepository()
    result = RAGIngestionService(repository, MedicalParentChildChunker()).ingest_text(
        logical_id="exact-budget", title="Notes", content="## Notes\n" + "甲" * 500,
    )
    ids = [chunk.id for chunk in result.chunks if chunk.chunk_type == "child"]
    assert len(ids) == 2
    bundle = RAGPipeline(repository, _Retriever(ids), None).retrieve("甲")
    complete = assemble_evidence_context(bundle, max_tokens=20000, count_tokens=len)
    exact = assemble_evidence_context(bundle, max_tokens=len(complete.text), count_tokens=len)
    assert exact.text == complete.text
    assert exact.status == EvidenceStatus.SUFFICIENT
    assert set(exact.selected_ids) == set(ids)
    assert not exact.omitted_ids


def test_population_mention_across_cut_does_not_filter_out_the_answer_core() -> None:
    repository = InMemoryRAGRepository()
    lexical = BM25Retriever(repository)
    result = RAGIngestionService(repository, MedicalParentChildChunker(), [lexical]).ingest_text(
        logical_id="population", title="Notes", content="## Notes\n儿童" + "甲" * 398 + "关键证据乙。",
    )
    answer = next(chunk for chunk in result.chunks if chunk.chunk_type == "child" and "关键证据" in chunk.text)
    assert not answer.population
    bundle = RAGPipeline(repository, lexical, None).retrieve("关键证据", RetrievalFilters(populations=["pediatric"]))
    assert answer.id in [item.chunk.id for item in bundle.evidence]
    context = assemble_evidence_context(bundle)
    assert "儿童" in context.text and "关键证据乙。" in context.text
