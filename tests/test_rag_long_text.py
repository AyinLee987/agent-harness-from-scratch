"""Long-text retrieval must deliver bounded, source-backed context across cuts.

All inputs and providers are synthetic and offline. The two-fact answer model
is a context-delivery check, not a measurement of real-model answer accuracy.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest

from agent import LLMResponse, MockLLM, ReActAgent, ToolRegistry, Usage
from agent.rag.chunking import MedicalParentChildChunker
from agent.rag.context import RAGContextProvider
from agent.rag.ingestion import RAGIngestionService
from agent.rag.limits import conservative_tokens
from agent.rag.models import (
    Chunk, DocumentStatus, EvidenceStatus, IngestionResult,
    MedicalQuery, RetrievalHit,
)
from agent.rag.pipeline import (
    RAGConfig, RAGPipeline, assemble_evidence_context, format_evidence_context,
)
from agent.rag.repository import InMemoryRAGRepository
from agent.rag.retrieval import BM25Retriever, DenseRetriever


FACT_A = "The instrument Helios is registered under identifier QZ-417."
FACT_B = "Identifier QZ-417 has calibration value 73 nanounits."
FACT_C = "The calibration record was reviewed by the laboratory on Tuesday."
QUESTION = "What is the calibration value for Helios?"
ANSWER = "73 nanounits [E1]"


class BoundedEmbeddings:
    model_id = "test:bounded-long-text"
    dimension = 2

    def __init__(self, maximum_bytes: int = 8192) -> None:
        self.maximum_bytes = maximum_bytes
        self.documents: List[str] = []

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        assert all(len(text.encode("utf-8")) <= self.maximum_bytes for text in texts)
        self.documents.extend(texts)
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> List[float]:
        assert len(text.encode("utf-8")) <= self.maximum_bytes
        return [1.0, 0.0]


class PinnedRetriever:
    """Select exact core ids so no neighboring hit can hide a context failure."""

    name = "pinned"

    def __init__(self, chunk_ids: Sequence[str]) -> None:
        self.chunk_ids = list(chunk_ids)
        self.returned_ids: List[List[str]] = []

    def search(self, query: MedicalQuery, limit: int = 20) -> List[RetrievalHit]:
        selected = self.chunk_ids[:limit]
        self.returned_ids.append(list(selected))
        return [RetrievalHit(chunk_id, 1.0, index + 1, self.name) for index, chunk_id in enumerate(selected)]


class BothFactsLLM(MockLLM):
    """Produce the synthetic answer only when both original facts were delivered."""

    def __init__(self) -> None:
        super().__init__()
        self.evidence_context = ""

    def chat(
        self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None,
    ) -> LLMResponse:
        self.evidence_context = "\n".join(
            message.get("content", "") for message in messages
            if message.get("role") == "system" and "Evidence status:" in message.get("content", "")
        )
        both = FACT_A in self.evidence_context and FACT_B in self.evidence_context
        return LLMResponse(content=ANSWER if both else "INSUFFICIENT_EVIDENCE", usage=Usage(1, 1))


def _runtime(
    chunker: Optional[MedicalParentChildChunker] = None,
) -> Tuple[InMemoryRAGRepository, BoundedEmbeddings, RAGIngestionService]:
    repository = InMemoryRAGRepository()
    embeddings = BoundedEmbeddings()
    lexical = BM25Retriever(repository)
    dense = DenseRetriever(repository, embeddings)
    ingestion = RAGIngestionService(
        repository, chunker or MedicalParentChildChunker(), [lexical, dense],
    )
    return repository, embeddings, ingestion


def _small_chunker() -> MedicalParentChildChunker:
    return MedicalParentChildChunker(target_tokens=16, min_tokens=5, max_tokens=24)


def _children(result: IngestionResult) -> List[Chunk]:
    return sorted(
        (chunk for chunk in result.chunks if chunk.chunk_type == "child"),
        key=lambda chunk: chunk.char_start,
    )


def _hit_pipeline(repository: InMemoryRAGRepository, chunk_ids: Sequence[str]) -> Tuple[RAGPipeline, PinnedRetriever]:
    retriever = PinnedRetriever(chunk_ids)
    pipeline = RAGPipeline(repository, retriever, None, config=RAGConfig(evidence_limit=8))
    return pipeline, retriever


def _assert_source_windows(assembled, repository: InMemoryRAGRepository) -> None:
    assert assembled.source_windows
    for window in assembled.source_windows:
        document = repository.get_document(window["document_id"])
        parent = repository.get_chunk(window["parent_chunk_id"])
        assert document is not None and parent is not None
        assert parent.document_id == document.id
        assert parent.char_start <= window["start"] < window["end"] <= parent.char_end
        assert window["text"] == document.normalized_content[window["start"]:window["end"]]
        assert f"[E{window['citation_index']}]" in assembled.text
        assert f"parent_chunk_id={parent.id}" in assembled.text
        assert f"normalized_chars=[{window['start']},{window['end']})" in assembled.text
        for chunk_id in window["chunk_ids"]:
            core = repository.get_chunk(chunk_id)
            assert core is not None and core.document_id == document.id
            assert core.parent_chunk_id == parent.id
            assert window["start"] <= core.char_start < core.char_end <= window["end"]


@pytest.mark.parametrize("content", [
    "样本甲与样本乙在不同批次接受观察。每次记录均按原始次序保存。" * 400,
    "The sensor records a stable reading. The laboratory retains the original observation. " * 500,
    "甲乙丙丁" * 2500,
    "成人剂量记录仅供结构测试，不作临床建议。示例剂量为 5 mg；仅由负责人员核对。" * 300,
], ids=["long-chinese", "long-english", "unpunctuated", "protected-dose-paragraph"])
def test_long_paragraph_ingestion_preserves_every_source_character_with_bounded_embeddings(content: str) -> None:
    repository, embeddings, ingestion = _runtime()
    result = ingestion.ingest_text(logical_id="long/source", title="Long source", content=content)
    children = _children(result)
    assert result.document.status == DocumentStatus.ACTIVE
    assert repository.get_document(result.document.id).status == DocumentStatus.ACTIVE
    assert len(children) > 1
    assert len(embeddings.documents) == len(children)
    assert all(chunk.token_count <= ingestion.chunker.max_tokens for chunk in children)
    assert all(len(text.encode("utf-8")) <= 8192 for text in embeddings.documents)
    source = result.document.normalized_content
    assert "".join(child.text for child in children) == source
    cursor = 0
    for child in children:
        assert cursor <= child.char_start
        assert not source[cursor:child.char_start].strip(), "Non-whitespace source was lost between cores."
        assert source[child.char_start:child.char_end] == child.text
        cursor = child.char_end
    assert not source[cursor:].strip(), "The tail of the paragraph was lost."
    assert ingestion.chunker.validate(result.document, result.chunks).valid


def _assert_single_hit_delivers_both_facts(
    repository: InMemoryRAGRepository, result: IngestionResult, hit_fact: str,
) -> None:
    children = _children(result)
    mapping = next(chunk for chunk in children if FACT_A in chunk.text)
    answer = next(chunk for chunk in children if FACT_B in chunk.text)
    assert mapping.id != answer.id
    assert mapping.parent_chunk_id == answer.parent_chunk_id
    assert FACT_B not in mapping.text and FACT_A not in answer.text
    hit = mapping if hit_fact == FACT_A else answer
    pipeline, retriever = _hit_pipeline(repository, [hit.id])
    bundle = pipeline.retrieve(QUESTION)
    assert [item.chunk.id for item in bundle.evidence] == [hit.id]
    original_core = bundle.evidence[0].chunk.text
    original_citation = replace(bundle.evidence[0].citation)
    assembled = assemble_evidence_context(bundle)
    assert assembled.status == EvidenceStatus.SUFFICIENT
    assert assembled.selected_ids == [hit.id]
    assert assembled.omitted_ids == []
    assert FACT_A in assembled.text and FACT_B in assembled.text
    assert bundle.evidence[0].chunk.text == original_core
    assert bundle.evidence[0].citation == original_citation
    _assert_source_windows(assembled, repository)
    assert format_evidence_context(bundle) == assembled.text

    llm = BothFactsLLM()
    core_only_item = replace(
        bundle.evidence[0], chunk=replace(
            bundle.evidence[0].chunk,
            metadata={key: value for key, value in bundle.evidence[0].chunk.metadata.items() if key != "context_spans"},
        ),
    )
    core_only = format_evidence_context(replace(bundle, evidence=[core_only_item]))
    missing_fact = FACT_B if hit_fact == FACT_A else FACT_A
    assert hit_fact in core_only and missing_fact not in core_only
    assert llm.chat([{"role": "system", "content": core_only}]).content == "INSUFFICIENT_EVIDENCE"
    agent = ReActAgent(
        llm=llm, tools=ToolRegistry(), context_providers=[RAGContextProvider(pipeline)],
    )
    response = agent.run(QUESTION)
    assert response.success and response.answer == ANSWER
    assert FACT_A in llm.evidence_context and FACT_B in llm.evidence_context
    assert all(ids == [hit.id] for ids in retriever.returned_ids)


@pytest.mark.parametrize("hit_fact", [FACT_A, FACT_B], ids=["retrieve-mapping", "retrieve-answer"])
def test_one_retrieved_core_delivers_both_neighbor_facts_to_the_answer_model(hit_fact: str) -> None:
    repository, _, ingestion = _runtime(_small_chunker())
    result = ingestion.ingest_text(
        logical_id="two-facts", title="Instrument record", content=f"{FACT_A}\n\n{FACT_B}",
    )
    _assert_single_hit_delivers_both_facts(repository, result, hit_fact)


@pytest.mark.parametrize("hit_fact", [FACT_A, FACT_B], ids=["retrieve-mapping", "retrieve-answer"])
def test_two_facts_across_a_sentence_cut_inside_one_long_paragraph_reach_the_answer_model(hit_fact: str) -> None:
    repository, _, ingestion = _runtime(_small_chunker())
    source = (
        "A stored sample has a stable signal. " * 200
        + FACT_A + " " + FACT_B + " "
        + "Another sample remains in the laboratory. " * 200
    )
    assert len(source) > 10000 and "\n" not in source
    result = ingestion.ingest_text(logical_id="long/two-facts", title="Long instrument record", content=source)
    assert len(_children(result)) > 100
    _assert_single_hit_delivers_both_facts(repository, result, hit_fact)


@pytest.mark.parametrize("hit_fact", [FACT_A, FACT_B], ids=["retrieve-mapping", "retrieve-answer"])
def test_default_chunk_budget_delivers_both_facts_across_a_long_paragraph_cut(hit_fact: str) -> None:
    repository, _, ingestion = _runtime()
    assert ingestion.chunker.target_tokens == 250 and ingestion.chunker.max_tokens == 400
    source = "普通记录。" * 2000 + "甲" * 230 + FACT_A + " " + FACT_B + " " + "后续记录。" * 2000
    assert len(source) > 20000 and "\n" not in source
    result = ingestion.ingest_text(
        logical_id="default-long/two-facts", title="Default long instrument record", content=source,
    )
    assert "".join(child.text for child in _children(result)) == result.document.normalized_content
    _assert_single_hit_delivers_both_facts(repository, result, hit_fact)


def test_overlapping_neighbor_windows_merge_without_duplicate_source_or_extra_evidence_ids() -> None:
    repository, _, ingestion = _runtime(_small_chunker())
    result = ingestion.ingest_text(
        logical_id="overlap", title="Instrument record", content="\n\n".join((FACT_A, FACT_B, FACT_C)),
    )
    children = _children(result)
    mapping = next(chunk for chunk in children if FACT_A in chunk.text)
    answer = next(chunk for chunk in children if FACT_B in chunk.text)
    pipeline, _ = _hit_pipeline(repository, [mapping.id, answer.id])
    bundle = pipeline.retrieve(QUESTION)
    assembled = assemble_evidence_context(bundle)
    assert set(assembled.selected_ids) == {mapping.id, answer.id}
    assert len(assembled.selected_ids) == 2
    assert len(assembled.source_windows) == 1
    assert set(assembled.source_windows[0]["chunk_ids"]) == {mapping.id, answer.id}
    for fact in (FACT_A, FACT_B, FACT_C):
        assert assembled.text.count(fact) == 1
    assert len(bundle.evidence) == 2
    _assert_source_windows(assembled, repository)


def test_neighbor_context_does_not_cross_parent_sections_or_use_an_old_document_version() -> None:
    repository, _, ingestion = _runtime(_small_chunker())
    old = ingestion.ingest_text(
        logical_id="versioned", title="Instrument record", version="1",
        content="OBSOLETE_VERSION_MARKER: Helios has calibration value 999 nanounits.",
    )
    current = ingestion.ingest_text(
        logical_id="versioned", title="Instrument record", version="2",
        content=(
            "## Previous section\nFOREIGN_PARENT_BEFORE: unrelated content.\n"
            f"## Instrument\n{FACT_A}\n\n{FACT_B}\n"
            "## Next section\nFOREIGN_PARENT_AFTER: unrelated content."
        ),
    )
    assert repository.get_document(old.document.id).status == DocumentStatus.SUPERSEDED
    hit = next(chunk for chunk in _children(current) if FACT_B in chunk.text)
    pipeline, _ = _hit_pipeline(repository, [hit.id])
    assembled = assemble_evidence_context(pipeline.retrieve(QUESTION))
    assert FACT_A in assembled.text and FACT_B in assembled.text
    assert "OBSOLETE_VERSION_MARKER" not in assembled.text
    assert "FOREIGN_PARENT_BEFORE" not in assembled.text
    assert "FOREIGN_PARENT_AFTER" not in assembled.text
    assert all(window["document_id"] == current.document.id for window in assembled.source_windows)
    assert all(window["parent_chunk_id"] == hit.parent_chunk_id for window in assembled.source_windows)
    _assert_source_windows(assembled, repository)


def test_omitting_a_required_whole_window_cannot_leave_unrelated_short_evidence_marked_sufficient() -> None:
    repository, _, ingestion = _runtime()
    long_result = ingestion.ingest_text(
        logical_id="budget/long", title="Long target",
        content="\n\n".join(f"Window segment {index}: " + chr(65 + index) * 1100 + "." for index in range(4)),
    )
    short_result = ingestion.ingest_text(
        logical_id="budget/short", title="Short source", content="UNRELATED_SMALL_FACT: the room is blue.",
    )
    hit = _children(long_result)[1]
    short_hit = _children(short_result)[0]
    long_pipeline, _ = _hit_pipeline(repository, [hit.id])
    long_bundle = long_pipeline.retrieve("Window segment")
    whole = assemble_evidence_context(long_bundle)
    assert whole.selected_ids == [hit.id]
    budget = conservative_tokens(whole.text) - 100
    short_pipeline, _ = _hit_pipeline(repository, [short_hit.id])
    short_only = assemble_evidence_context(short_pipeline.retrieve("Window segment"))
    assert conservative_tokens(short_only.text) < budget
    combined = replace(long_bundle, evidence=[long_bundle.evidence[0], short_pipeline.retrieve("Window segment").evidence[0]])
    assembled = assemble_evidence_context(combined, max_tokens=budget)
    assert assembled.status == EvidenceStatus.INSUFFICIENT
    assert hit.id in assembled.omitted_ids and hit.id not in assembled.selected_ids
    assert short_hit.id in assembled.selected_ids
    assert hit.text not in assembled.text, "A missing full window must not be replaced with a misleading isolated core."
    assert "UNRELATED_SMALL_FACT" in assembled.text
    assert "Evidence status: insufficient" in assembled.text
    assert "omitted" in assembled.text.lower()
    assert conservative_tokens(assembled.text) <= budget
