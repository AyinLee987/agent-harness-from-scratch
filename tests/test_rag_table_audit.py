"""Offline table contracts; recording vectors do not claim semantic accuracy."""

from __future__ import annotations

import hashlib
from io import BytesIO
from typing import List, Optional, Sequence, Tuple

import pytest

from agent.rag import DenseRetriever, InMemoryRAGRepository, MedicalParentChildChunker, RAGIngestionService
from agent.rag.chunking import approximate_tokens
from agent.rag.models import DocumentStatus, IngestionResult
from agent.rag.parsing import LocalTextParser, PypdfParser, SourceAsset
from app.rag_parsing import detect_media_type


class RecordingEmbeddings:
    model_id = "offline:table-audit"
    dimension = 2

    def __init__(self, max_input_tokens: Optional[int] = None) -> None:
        self.inputs: List[str] = []
        self.max_input_tokens = max_input_tokens

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        self.inputs.extend(texts)
        if self.max_input_tokens is not None and any(
            approximate_tokens(text) > self.max_input_tokens for text in texts
        ):
            raise ValueError("Synthetic embedding input limit exceeded")
        return [[1.0, 0.5] for _ in texts]

    def embed_query(self, text: str) -> List[float]:
        return [1.0, 0.5]


def _asset(data: bytes, filename: str, media_type: str) -> SourceAsset:
    return SourceAsset(filename, media_type, hashlib.sha256(data).hexdigest(), len(data), "table-audit")


def _runtime(embeddings: RecordingEmbeddings) -> Tuple[InMemoryRAGRepository, RAGIngestionService]:
    repository = InMemoryRAGRepository()
    return repository, RAGIngestionService(
        repository, MedicalParentChildChunker(), [DenseRetriever(repository, embeddings)],
    )


def _ingest(content: str) -> Tuple[IngestionResult, RecordingEmbeddings]:
    data = content.encode("utf-8")
    parsed = LocalTextParser().parse(data, _asset(data, "table.md", "text/markdown"))
    embeddings = RecordingEmbeddings()
    _, service = _runtime(embeddings)
    result = service.ingest_parsed(parsed, logical_id="audit/table", title="Table audit")
    assert embeddings.inputs == [chunk.contextual_text for chunk in result.chunks if chunk.chunk_type == "child"]
    return result, embeddings


def test_hundred_standard_rows_retain_headers_values_and_source_spans() -> None:
    header = "| Item | Value | Unit |"
    rows = [f"| Item{i:03} | {i} | units |" for i in range(100)]
    result, embeddings = _ingest(header + "\n| --- | --- | --- |\n" + "\n".join(rows))
    assert 1 < len(embeddings.inputs) < 100
    assert result.document.status == DocumentStatus.ACTIVE
    assert not result.warnings
    for row in rows:
        child = next(chunk for chunk in result.chunks if chunk.chunk_type == "child" and row in chunk.text)
        assert header in child.contextual_text
        spans = child.metadata["source_spans"]
        original = [result.document.normalized_content[s["start"]:s["end"]] for s in spans]
        assert header in original and row in original


@pytest.mark.parametrize("row", ["|  | 20 | y |", "| Beta |  | y |", "| Beta | 20 |  |", r"| Beta | A\|B | y |"])
def test_spaced_empty_cells_and_escaped_pipes_keep_table_structure(row: str) -> None:
    result, _ = _ingest("| Name | Value | Unit |\n| --- | --- | --- |\n" + row)
    child = next(chunk for chunk in result.chunks if chunk.chunk_type == "child")
    assert row in child.text
    assert "| Name | Value | Unit |" in child.text
    assert child.metadata["table_complete"]


@pytest.mark.parametrize("row", ["||20|y|", "|Beta|20||"])
def test_compact_empty_edge_cells_do_not_remove_later_row_headers(row: str) -> None:
    header = "|Name|Value|Unit|"
    later = [f"|Item{i:03}|{i}|units|" for i in range(100)]
    result, embeddings = _ingest(header + "\n|---|---|---|\n|Alpha|10|x|\n" + row + "\n" + "\n".join(later))
    assert not result.warnings
    matches = [text for text in embeddings.inputs if "Item099" in text]
    assert matches
    assert all(header in text for text in matches)


def test_fullwidth_pipe_inside_cell_does_not_remove_later_row_headers() -> None:
    header = "| Name | Value |"
    later = [f"| Item{i:03} | {i} |" for i in range(100)]
    result, embeddings = _ingest(header + "\n| --- | --- |\n| Alpha | 10 |\n| Beta | A｜B |\n" + "\n".join(later))
    assert not result.warnings
    matches = [text for text in embeddings.inputs if "Item099" in text]
    assert matches
    assert all(header in text for text in matches)


def test_short_row_warns_and_preserves_following_table_headers() -> None:
    header = "| Name | Value | Unit |"
    later = [f"| Item{i:03} | {i} | units |" for i in range(100)]
    result, embeddings = _ingest(header + "\n| --- | --- | --- |\n| Alpha | 10 | x |\n| Beta | 20 |\n" + "\n".join(later))
    assert any("column count" in warning for warning in result.warnings)
    matches = [text for text in embeddings.inputs if "Item099" in text]
    assert matches and all(header in text for text in matches)


def test_explicit_table_scope_and_footnote_are_inherited_by_every_group() -> None:
    scope = "Applies only to samples collected before calibration."
    footnote = "Note: an asterisk means the value must be divided by ten."
    result, embeddings = _ingest(scope + "\n\n| Item | Value |\n| --- | --- |\n| Alpha | 10* |\n| Beta | 20* |\n\n" + footnote)
    parent = next(chunk for chunk in result.chunks if chunk.chunk_type == "parent")
    assert scope in parent.text and footnote in parent.text
    assert all(scope in text and footnote in text for text in embeddings.inputs)


def test_long_atomic_row_is_rejected_before_embedding() -> None:
    embeddings = RecordingEmbeddings()
    repository, service = _runtime(embeddings)
    with pytest.raises(ValueError, match="table row.*exceeds max_tokens"):
        service.ingest_text(logical_id="audit/long", title="Long row", content="| Item | Description |\n| --- | --- |\n| Alpha | " + "value " * 2000 + "|")
    assert not embeddings.inputs
    assert repository.list_documents()[0].status == DocumentStatus.FAILED
    assert not repository.active_chunks()


def test_rejecting_embedding_provider_leaves_document_failed_not_published() -> None:
    embeddings = RecordingEmbeddings(max_input_tokens=50)
    repository, service = _runtime(embeddings)
    with pytest.raises(ValueError, match="Synthetic embedding input limit"):
        service.ingest_text(logical_id="audit/long", title="Long row", content="| Item | Description |\n| --- | --- |\n| Alpha | Sample |", publisher="Publisher " * 30)
    assert embeddings.inputs
    assert repository.list_documents()[0].status == DocumentStatus.FAILED
    assert not repository.active_chunks()


@pytest.mark.parametrize("filename", ["table.csv", "table.xlsx"])
def test_spreadsheet_extensions_are_rejected_before_parsing(filename: str) -> None:
    # Extension rejection is independent of the file body; this is not an XLSX codec test.
    with pytest.raises(ValueError, match="Unsupported file extension"):
        detect_media_type(filename, b"Name,Value\nAlpha,10")


def _column_order_pdf() -> bytes:
    pypdf = pytest.importorskip("pypdf")
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = pypdf.PdfWriter()
    page = writer.add_blank_page(width=300, height=200)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"), NameObject("/BaseFont"): NameObject("/Helvetica")})
    page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)})})
    # Visually two columns and three rows, but the content stream paints by column.
    cells = [(20, 160, "Item"), (20, 130, "Alpha"), (20, 100, "Beta"), (170, 160, "Value"), (170, 130, "10"), (170, 100, "20")]
    stream = DecodedStreamObject()
    stream.set_data("\n".join(f"BT /F1 12 Tf {x} {y} Td ({text}) Tj ET" for x, y, text in cells).encode("ascii"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def test_real_pdf_table_loses_rows_but_is_gated_by_review() -> None:
    data = _column_order_pdf()
    parsed = PypdfParser().parse(data, _asset(data, "table.pdf", "application/pdf"))
    assert parsed.requires_review
    assert not parsed.metadata["layout_preserved"]
    text = parsed.blocks[0].text
    assert text.index("Beta") < text.index("Value") < text.index("10")
    assert all(block.block_type != "table" for block in parsed.blocks)
    embeddings = RecordingEmbeddings()
    repository, service = _runtime(embeddings)
    with pytest.raises(ValueError, match="reviewed"):
        service.ingest_parsed(parsed, logical_id="audit/pdf", title="PDF table")
    assert not repository.list_documents() and not embeddings.inputs
    result = service.ingest_parsed(parsed, logical_id="audit/pdf", title="PDF table", reviewed=True)
    assert result.document.status == DocumentStatus.ACTIVE
    assert any("Alpha\nBeta\nValue\n10\n20" in text for text in embeddings.inputs)
    assert all("Table row:" not in text for text in embeddings.inputs)
