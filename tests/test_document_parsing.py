"""Parser contracts protect source identity and fail closed on partial extraction."""

from __future__ import annotations

import hashlib
import multiprocessing
from dataclasses import replace
from io import BytesIO
from typing import Any, List

import pytest

from agent.rag.parsing import (
    ContentBlock, InMemoryDocumentParser, LocalTextParser, ParsedDocument,
    ParseLimits, ParserRegistry, PypdfParser, SourceAsset, SourceRegion,
)


def _asset(data: bytes, media_type: str = "text/plain") -> SourceAsset:
    return SourceAsset(
        filename="reference.pdf" if media_type == "application/pdf" else "reference.txt",
        media_type=media_type, sha256=hashlib.sha256(data).hexdigest(),
        size_bytes=len(data), asset_id="source123", storage_key="sources/source123",
    )


def _document() -> ParsedDocument:
    return ParsedDocument(
        asset=_asset(b"content"), parser_name="test", parser_version="1",
        blocks=[ContentBlock(text="content", block_id="block123")],
    )


@pytest.mark.parametrize("kwargs", [
    {"max_file_bytes": 0}, {"max_pages": -1}, {"max_blocks": True},
    {"max_output_chars": 1.1}, {"max_response_bytes": float("inf")},
    {"timeout_seconds": float("nan")}, {"timeout_seconds": 0},
])
def test_parse_limits_reject_nonpositive_nonfinite_or_nonintegral_budgets(kwargs: Any) -> None:
    with pytest.raises(ValueError):
        ParseLimits(**kwargs)


def test_parsed_document_roundtrip_keeps_source_and_nested_regions_independent() -> None:
    document = _document()
    document.blocks[0].source_regions = [
        SourceRegion(page=2, bbox=[1, 2, 3, 4], start_seconds=1.5, end_seconds=4.0),
    ]
    document.blocks[0].metadata = {"table": {"columns": ["dose", "unit"]}}
    raw = document.to_dict()
    restored = ParsedDocument.from_dict(raw)
    assert restored == document
    raw["blocks"][0]["metadata"]["table"]["columns"].append("changed")
    assert document.blocks[0].metadata["table"]["columns"] == ["dose", "unit"]
    assert restored.blocks[0].metadata["table"]["columns"] == ["dose", "unit"]


@pytest.mark.parametrize("location", ["root", "asset", "block", "region"])
def test_wire_document_rejects_unknown_fields_instead_of_accepting_paths(location: str) -> None:
    value = _document().to_dict()
    value["blocks"][0]["source_regions"] = [{"page": 1}]
    target = {
        "root": value, "asset": value["asset"], "block": value["blocks"][0],
        "region": value["blocks"][0]["source_regions"][0],
    }[location]
    target["filesystem_path"] = "C:/private/file"
    with pytest.raises(ValueError, match="Unknown fields"):
        ParsedDocument.from_dict(value)


@pytest.mark.parametrize("region", [
    SourceRegion(page=0), SourceRegion(page=True), SourceRegion(page=201),
    SourceRegion(bbox=[1, 2, 3]), SourceRegion(bbox=[3, 2, 1, 4]),
    SourceRegion(bbox=[0, 0, float("inf"), 1]),
    SourceRegion(start_seconds=-1), SourceRegion(start_seconds=3, end_seconds=2),
])
def test_source_regions_reject_invalid_coordinates_pages_and_times(region: SourceRegion) -> None:
    document = _document()
    document.blocks[0].source_regions = [region]
    with pytest.raises(ValueError):
        document.validate()


@pytest.mark.parametrize("key", ["/etc/passwd", "../secret", "C:/secret", "source/../secret", "source//file"])
def test_source_asset_rejects_absolute_or_traversing_storage_keys(key: str) -> None:
    document = _document()
    document.asset.storage_key = key
    with pytest.raises(ValueError, match="storage_key"):
        document.validate()


def test_parsed_document_bounds_block_text_count_metadata_and_serialized_response() -> None:
    document = _document()
    with pytest.raises(ValueError, match="characters"):
        document.validate(ParseLimits(max_output_chars=2))
    document.blocks.append(ContentBlock(text="other"))
    with pytest.raises(ValueError, match="blocks"):
        document.validate(ParseLimits(max_blocks=1))
    document.blocks[1].block_id = document.blocks[0].block_id
    with pytest.raises(ValueError, match="unique"):
        document.validate()
    document.blocks.pop()
    document.metadata = {"confidence": float("nan")}
    with pytest.raises(ValueError, match="finite"):
        document.validate()
    document.metadata = {"details": "x" * 1000}
    with pytest.raises(ValueError, match="max_response_bytes"):
        document.validate(ParseLimits(max_response_bytes=600))


def test_parsed_document_rejects_deep_metadata_without_recursion_failure() -> None:
    document = _document()
    document.metadata = {"key": {}}
    current = document.metadata["key"]
    for _ in range(12):
        current["key"] = {}
        current = current["key"]
    with pytest.raises(ValueError, match="nesting"):
        document.validate()


def test_parsed_document_rejects_huge_numeric_metadata_without_overflow_error() -> None:
    document = _document()
    document.metadata = {"number": 10 ** 10_000}
    with pytest.raises(ValueError, match="finite"):
        document.validate()


def test_local_text_preserves_markdown_utf8_bom_and_stable_blocks() -> None:
    data = b"\xef\xbb\xbf" + "# 药物资料\n\n| 名称 | 单位 |\n|---|---|\n".encode()
    asset = _asset(data, "text/markdown")
    first = LocalTextParser().parse(data, asset)
    second = LocalTextParser().parse(data, asset)
    assert first.blocks[0].text.startswith("# 药物资料")
    assert first.blocks[0].block_type == "markdown"
    assert first.blocks[0].block_id == second.blocks[0].block_id
    assert first.blocks[0].source_regions == []
    assert not first.requires_review


@pytest.mark.parametrize("data", [b"\xff\xfe", b"\x00binary", b" \n\t"])
def test_local_text_rejects_lossy_binary_or_empty_input(data: bytes) -> None:
    with pytest.raises(ValueError):
        LocalTextParser().parse(data, _asset(data))


def test_parser_checks_actual_bytes_and_source_identity() -> None:
    data = b"hello"
    with pytest.raises(ValueError, match="checksum"):
        LocalTextParser().parse(data, replace(_asset(data), sha256="0" * 64))
    with pytest.raises(ValueError, match="size"):
        LocalTextParser().parse(data, replace(_asset(data), size_bytes=1))
    with pytest.raises(ValueError, match="max_file_bytes"):
        LocalTextParser(ParseLimits(max_file_bytes=2)).parse(data, _asset(data))


def test_registry_is_explicit_and_does_not_fallback_to_a_remote_parser() -> None:
    fake = InMemoryDocumentParser()
    registry = ParserRegistry({"text/plain": fake})
    data = b"hello"
    with pytest.raises(ValueError, match="Unsupported media type"):
        registry.parse(data, _asset(data, "image/png"))
    assert fake.calls == []
    result = registry.parse(data, _asset(data))
    assert result.blocks[0].text == "hello"


def test_registry_rejects_in_place_asset_identity_mutation() -> None:
    class ReplacingParser:
        def parse(self, data: bytes, asset: SourceAsset) -> ParsedDocument:
            asset.storage_key = "other/object"
            return ParsedDocument(asset=asset, parser_name="bad", parser_version="1")

    asset = _asset(b"hello")
    registry = ParserRegistry({"text/plain": ReplacingParser()})
    with pytest.raises(ValueError, match="preserve"):
        registry.parse(b"hello", asset)
    assert asset.storage_key == "sources/source123"


def test_memory_parser_copies_result_and_binds_caller_source() -> None:
    prepared = _document()
    parser = InMemoryDocumentParser(prepared)
    first = parser.parse(b"hello", _asset(b"hello"))
    first.blocks[0].text = "changed"
    second = parser.parse(b"world", _asset(b"world"))
    assert second.blocks[0].text == "content"
    assert second.asset.sha256 == hashlib.sha256(b"world").hexdigest()
    assert len(parser.calls) == 2


def _pdf(texts: List[str], *, encrypted: bool = False, image: bool = False, compress: bool = False) -> bytes:
    pypdf = pytest.importorskip("pypdf")
    from pypdf.generic import (
        DecodedStreamObject, DictionaryObject, NameObject, NumberObject,
    )

    writer = pypdf.PdfWriter()
    for text in texts:
        page = writer.add_blank_page(width=300, height=200)
        font = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        })
        resources = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): writer._add_object(font)}),
        })
        if image:
            image_stream = DecodedStreamObject()
            image_stream.set_data(b"\x00\x00\x00")
            image_stream.update({
                NameObject("/Type"): NameObject("/XObject"),
                NameObject("/Subtype"): NameObject("/Image"),
                NameObject("/Width"): NumberObject(1),
                NameObject("/Height"): NumberObject(1),
                NameObject("/ColorSpace"): NameObject("/DeviceRGB"),
                NameObject("/BitsPerComponent"): NumberObject(8),
            })
            resources[NameObject("/XObject")] = DictionaryObject({
                NameObject("/Im0"): writer._add_object(image_stream),
            })
        page[NameObject("/Resources")] = resources
        if text:
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode("ascii"))
            page[NameObject("/Contents")] = writer._add_object(stream)
            if compress:
                page.compress_content_streams()
    if encrypted:
        writer.encrypt("known-test-password")
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def test_pypdf_extracts_real_pages_locally_with_review_and_no_invented_boxes() -> None:
    data = _pdf(["Reference first page.", "Reference second page."])
    asset = _asset(data, "application/pdf")
    result = PypdfParser().parse(data, asset)
    assert len(result.blocks) == 2
    assert result.blocks[0].text.strip() == "Reference first page."
    assert [block.source_regions[0].page for block in result.blocks] == [1, 2]
    assert all(block.source_regions[0].bbox is None for block in result.blocks)
    assert result.requires_review
    assert result.asset == asset
    assert not result.metadata["ocr_performed"]
    assert result.parser_name == "pypdf"
    assert result.blocks[0].block_id == PypdfParser().parse(data, asset).blocks[0].block_id


def test_pypdf_image_and_empty_pages_return_reviewable_empty_blocks_not_fake_ocr() -> None:
    data = _pdf([""], image=True)
    result = PypdfParser().parse(data, _asset(data, "application/pdf"))
    assert result.blocks == []
    assert result.requires_review
    assert result.metadata["empty_pages"] == [1]
    assert any("images" in warning for warning in result.warnings)
    assert any("no extractable text" in warning for warning in result.warnings)


def test_pypdf_rejects_encrypted_input_without_attempting_passwords() -> None:
    data = _pdf(["hidden"], encrypted=True)
    with pytest.raises(ValueError, match="Encrypted PDFs"):
        PypdfParser().parse(data, _asset(data, "application/pdf"))


@pytest.mark.parametrize("limits,match", [
    (ParseLimits(max_pages=1), "max_pages"),
    (ParseLimits(max_blocks=1), "max_blocks"),
    (ParseLimits(max_output_chars=5), "max_output_chars"),
    (ParseLimits(max_response_bytes=300), "max_response_bytes"),
])
def test_pypdf_rejects_budget_overflow_instead_of_returning_partial_document(limits: ParseLimits, match: str) -> None:
    data = _pdf(["First content.", "Second content."])
    with pytest.raises((ValueError, RuntimeError), match=match):
        PypdfParser(limits).parse(data, _asset(data, "application/pdf"))


def test_pypdf_bounded_decompression_rejects_small_compressed_large_stream() -> None:
    data = _pdf([" " * 200_000], compress=True)
    limits = ParseLimits(max_file_bytes=10_000, max_output_chars=10_000)
    assert len(data) < limits.max_file_bytes
    with pytest.raises(ValueError):
        PypdfParser(limits).parse(data, _asset(data, "application/pdf"))


def test_pypdf_timeout_terminates_its_worker() -> None:
    data = _pdf(["short"])
    before = {process.pid for process in multiprocessing.active_children()}
    with pytest.raises(RuntimeError, match="timeout_seconds"):
        PypdfParser(ParseLimits(timeout_seconds=0.001)).parse(data, _asset(data, "application/pdf"))
    assert {process.pid for process in multiprocessing.active_children()} <= before


def test_pypdf_missing_dependency_has_actionable_error(monkeypatch: Any) -> None:
    from agent.rag.parsing import local

    data = b"%PDF-1.7 broken"
    monkeypatch.setattr(local.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(RuntimeError, match="requirements-parsing.txt"):
        PypdfParser().parse(data, _asset(data, "application/pdf"))


def test_pypdf_malformed_document_has_no_partial_result() -> None:
    pytest.importorskip("pypdf")
    data = b"%PDF-1.7 broken"
    with pytest.raises(ValueError, match="no partial result"):
        PypdfParser().parse(data, _asset(data, "application/pdf"))
