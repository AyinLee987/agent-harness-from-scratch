"""Table retrieval must preserve values, qualifiers, budgets, and provenance."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import List, Optional, Tuple

import pytest

from agent.rag import BM25Retriever, DenseRetriever, InMemoryRAGRepository, MedicalParentChildChunker, RAGIngestionService, SQLiteRAGRepository
from agent.rag.chunking import normalize_document_text
from agent.rag.limits import conservative_tokens
from agent.rag.models import Citation, Evidence, EvidenceBundle, EvidenceStatus, IngestionResult, MedicalQuery
from agent.rag.repository import RAGRepository
from agent.rag.pipeline import CitationCounter, format_evidence_context
from agent.rag.tables import table_cells
from test_rag_table_audit import RecordingEmbeddings


@pytest.mark.parametrize("line, expected", [
    ("||20|y|", ["", "20", "y"]),
    ("|Beta|20||", ["Beta", "20", ""]),
    ("|||", ["", ""]),
    (r"|Beta|A\|B|", ["Beta", r"A\|B"]),
    (r"|Beta|A\\|B|", ["Beta", "A\\\\", "B"]),
    (r"Beta|A\|", ["Beta", "A\\|"]),
])
def test_cell_scanner_preserves_edges_and_escape_parity(line: str, expected: List[str]) -> None:
    assert table_cells(line) == expected


def _ingest(
    content: str, *, max_tokens: int = 400, repository: Optional[RAGRepository] = None,
) -> Tuple[IngestionResult, BM25Retriever, RecordingEmbeddings, MedicalParentChildChunker]:
    repository = repository or InMemoryRAGRepository()
    embeddings = RecordingEmbeddings()
    bm25 = BM25Retriever(repository)
    dense = DenseRetriever(repository, embeddings)
    chunker = MedicalParentChildChunker(target_tokens=min(250, max_tokens), min_tokens=min(80, max_tokens), max_tokens=max_tokens)
    service = RAGIngestionService(repository, chunker, [bm25, dense])
    result = service.ingest_text(logical_id="table/test", title="Device guide", content=content)
    return result, bm25, embeddings, chunker


def _bundle(result: IngestionResult) -> EvidenceBundle:
    parents = {item.id: item for item in result.chunks if item.chunk_type == "parent"}
    evidence = []
    for chunk in result.chunks:
        if chunk.chunk_type != "child":
            continue
        citation = Citation(result.document.id, chunk.id, result.document.title, result.document.publisher, "1", chunk.section_path)
        evidence.append(Evidence(result.document, chunk, parents[chunk.parent_chunk_id], citation))
    return EvidenceBundle(EvidenceStatus.SUFFICIENT, MedicalQuery("Beta", "Beta", ["Beta"], ["Beta"]), evidence)


def test_small_table_stays_intact_and_search_uses_description_and_row_ids() -> None:
    table = "Table: Device performance\nScope: Lab A\nUnits: GB\n\n| Model | Memory |\n| --- | --- |\n| Alpha | 16 |\n| Beta | 32 |\n\nNote: Values are measured, not advertised."
    result, bm25, embeddings, chunker = _ingest("Unrelated introduction.\n\n" + table + "\n\nUnrelated closing paragraph.")
    child = next(item for item in result.chunks if item.chunk_type == "child" and item.metadata.get("table_id"))
    assert child.text == table
    assert child.metadata["table_complete"]
    assert child.contextual_text != child.text
    assert "Beta" in child.contextual_text and "Memory" in child.contextual_text
    assert "| Beta | 32 |" not in child.contextual_text
    assert "Unrelated" not in child.contextual_text
    for query in ("Device performance", "Memory", "Beta", "32"):
        hits = bm25.search(MedicalQuery(query, query, [query], [query]))
        assert hits and hits[0].chunk_id == child.id
    assert chunker.validate(result.document, result.chunks).valid
    rendered = format_evidence_context(_bundle(result))
    assert table in rendered and "table_id=" in rendered
    assert "Scope: Lab A" in rendered and "Note: Values" in rendered


def test_large_table_repeats_qualifiers_and_covers_every_row_once() -> None:
    rows = [f"| Model{i:03} | {i} |" for i in range(150)]
    result, _, _, chunker = _ingest("Table: Results\nUnits: GB\n\n| Model | Value |\n| --- | --- |\n" + "\n".join(rows) + "\n\nNote: Test conditions apply.")
    children = [item for item in result.chunks if item.chunk_type == "child"]
    assert len(children) > 1
    assert len({item.parent_chunk_id for item in children}) == 1
    for row in rows:
        assert sum(row in child.text for child in children) == 1
    for child in children:
        assert "Units: GB" in child.text and "Note: Test conditions apply." in child.text
        assert "| Model | Value |" in child.text
        assert not child.metadata["table_complete"]
    assert chunker.validate(result.document, result.chunks).valid
    assert not chunker.validate(result.document, [item for item in result.chunks if item.id != children[1].id]).valid
    assert "Partial table:" in format_evidence_context(_bundle(result), max_tokens=100000)


def test_distinct_adjacent_tables_do_not_share_ids_or_qualifiers() -> None:
    result, _, _, _ = _ingest("Table: First\n| Key | Value |\n| --- | --- |\n| Alpha | 1 |\n| Other | Count |\n| --- | --- |\n| Beta | 2 |")
    children = [item for item in result.chunks if item.chunk_type == "child"]
    assert len(children) == 2 and children[0].parent_chunk_id != children[1].parent_chunk_id
    assert "Table: First" not in children[1].text
    assert "Alpha" not in children[1].text


def test_unlabelled_prose_is_not_invented_as_a_table_footnote() -> None:
    result, _, _, _ = _ingest("| Key | Value |\n| --- | --- |\n| Alpha | 1 |\n\nAn unrelated observation follows.")
    table = next(item for item in result.chunks if item.chunk_type == "child" and item.metadata.get("table_id"))
    assert "unrelated" not in table.text
    assert any("unrelated" in item.text for item in result.chunks if item.chunk_type == "child")


def test_labelled_footnote_retains_pipes_and_indented_continuations() -> None:
    note = "[^a]: A | B describes the categories.\n    Only these samples qualify."
    result, _, _, _ = _ingest("| Key | Value |\n| --- | --- |\n| Alpha | 1[^a] |\n" + note)
    child = next(item for item in result.chunks if item.chunk_type == "child")
    assert note in child.text and note in child.contextual_text
    assert child.metadata["table_row_count"] == 1


def test_normalization_preserves_literal_unicode_table_syntax_idempotently() -> None:
    text = "ＡＢＣ ﬁ\n| Key | Value |\n| --- | --- |\n| Beta | A｜B＼|C |"
    normalized = normalize_document_text(text)
    assert normalized.startswith("ABC fi")
    assert "A｜B＼|C" in normalized
    assert normalize_document_text(normalized) == normalized


def test_oversized_embedding_prefix_is_rejected_before_any_provider_call() -> None:
    repository = InMemoryRAGRepository()
    embeddings = RecordingEmbeddings()
    dense = DenseRetriever(repository, embeddings, max_input_tokens=200)
    service = RAGIngestionService(repository, MedicalParentChildChunker(), [dense])
    with pytest.raises(ValueError, match="including contextual prefixes"):
        service.ingest_text(logical_id="prefix", title="Long title " * 100, content="| A | B |\n| --- | --- |\n| C | D |")
    assert not embeddings.inputs
    assert not repository.active_chunks()
    with pytest.raises(ValueError, match="max_input_tokens"):
        dense.search(MedicalQuery("x", "x" * 201, [], []))


def test_evidence_budget_omits_whole_blocks_and_advances_only_used_citations() -> None:
    result, _, _, _ = _ingest("| Key | Value |\n| --- | --- |\n| Alpha | 1 |\n\n| Other | Count |\n| --- | --- |\n| Beta | 2 |")
    bundle = _bundle(result)
    first_only = replace(bundle, evidence=bundle.evidence[:1])
    limit = conservative_tokens(format_evidence_context(first_only, CitationCounter(20))) + 180
    counter = CitationCounter(20)
    rendered = format_evidence_context(bundle, counter, max_tokens=limit)
    assert conservative_tokens(rendered) <= limit
    assert "[E20]" in rendered and "[E21]" not in rendered
    assert bundle.evidence[0].chunk.text in rendered
    assert bundle.evidence[1].chunk.text not in rendered
    assert "Evidence omitted" in rendered
    assert counter.take(0) == 21
    assert len(bundle.evidence) == 2


def test_evidence_budget_without_any_fitting_block_reports_insufficient() -> None:
    result, _, _, _ = _ingest("| Key | Value |\n| --- | --- |\n| Alpha | 1 |")
    text = format_evidence_context(_bundle(result), max_tokens=300)
    assert "Evidence status: insufficient" in text and "[E1]" not in text
    with pytest.raises(ValueError, match="metadata exceeds"):
        format_evidence_context(_bundle(result), max_tokens=5)


def test_sqlite_roundtrip_preserves_table_source_and_search_metadata(tmp_path: Path) -> None:
    path = tmp_path / "tables.sqlite"
    repository = SQLiteRAGRepository(path)
    result, _, _, _ = _ingest("| Model | Memory |\n| --- | --- |\n| Beta | 32 |", repository=repository)
    expected = next(item for item in result.chunks if item.chunk_type == "child")
    repository.close()
    repository = SQLiteRAGRepository(path)
    try:
        actual = repository.get_chunk(expected.id)
        assert actual.text == expected.text
        assert actual.contextual_text == expected.contextual_text
        assert actual.metadata == expected.metadata
    finally:
        repository.close()
