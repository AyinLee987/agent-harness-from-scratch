from __future__ import annotations

from dataclasses import replace

from agent.rag import (
    InMemoryRAGRepository, MedicalParentChildChunker, RAGIngestionService,
    normalize_document_text,
)
from agent.rag.models import Document


def _document(content: str, title: str = "Medical reference") -> Document:
    return Document(
        logical_id="test/markdown", title=title, raw_content=content,
        normalized_content=normalize_document_text(content), checksum="test",
    )


def _children(chunker: MedicalParentChildChunker, document: Document):
    return [item for item in chunker.chunk(document) if item.chunk_type == "child"]


def test_sibling_and_skipped_markdown_levels_do_not_inherit_previous_siblings():
    document = _document("## First\nAlpha.\n## Second\nBeta.\n#### Detail\nGamma.\n## Third\nDelta.")
    children = _children(MedicalParentChildChunker(), document)
    assert [item.section_path for item in children] == [
        [document.title, "First"], [document.title, "Second"],
        [document.title, "Second", "Detail"], [document.title, "Third"],
    ]


def test_matching_document_title_is_not_duplicated_in_heading_path():
    document = _document("# Medical reference\n## Symptoms ##\nFatigue.")
    children = _children(MedicalParentChildChunker(), document)
    assert children[0].section_path == ["Medical reference", "Symptoms"]


def test_numbered_medical_lists_and_disease_types_remain_body_text():
    document = _document(
        "## Symptoms\n1. Seek help if symptoms worsen.\n2. Keep a symptom record.\n"
        "\n1 型糖尿病可能起病较快。\n2 型糖尿病可能长期无明显症状。"
    )
    children = _children(MedicalParentChildChunker(), document)
    body = "\n".join(item.text for item in children)
    assert "1. Seek help if symptoms worsen." in body
    assert "2. Keep a symptom record." in body
    assert "1 型糖尿病可能起病较快。" in body
    assert "2 型糖尿病可能长期无明显症状。" in body
    assert all(item.section_path == [document.title, "Symptoms"] for item in children)


def test_paragraph_breaks_repeated_sentences_and_offsets_survive_chunking():
    document = _document("## Symptoms\n\nFatigue. Fever.\n\nFatigue. Fever.\n\nOther symptoms.\n")
    chunker = MedicalParentChildChunker(target_tokens=6, min_tokens=2, max_tokens=12)
    chunks = chunker.chunk(document)
    assert chunker.validate(document, chunks).valid
    assert all(document.normalized_content[item.char_start:item.char_end] == item.text for item in chunks)
    children = [item for item in chunks if item.chunk_type == "child"]
    assert len({item.char_start for item in children}) == len(children)
    assert "\n\n" in next(item.text for item in chunks if item.chunk_type == "parent")


def test_plain_pipe_lines_are_not_mistaken_for_markdown_tables():
    document = _document("## Notes\nA | B is a choice, not a table.\nKeep this explanation.")
    body = "\n".join(item.text for item in _children(MedicalParentChildChunker(), document))
    assert "A | B is a choice, not a table." in body
    assert "Keep this explanation." in body
    assert "Table header:" not in body


def test_table_rows_repeat_headers_and_record_real_source_spans():
    document = _document(
        "## Dosing\n| Population | Instruction |\n| --- | --- |\n"
        "| Adult | Use 5 mg only as prescribed. |\n"
        "| Child | Ask a clinician. |\n\nClosing note."
    )
    chunker = MedicalParentChildChunker(target_tokens=20, min_tokens=5, max_tokens=45)
    chunks = chunker.chunk(document)
    children = [item for item in chunks if item.chunk_type == "child"]
    table_chunks = [item for item in children if item.metadata.get("table_id")]
    assert table_chunks
    assert all("Population | Instruction" in item.text for item in table_chunks)
    for item in table_chunks:
        assert item.metadata["source_format"] == "markdown_table"
        for span in item.metadata["source_spans"]:
            assert item.char_start <= span["start"] < span["end"] <= item.char_end
            assert document.normalized_content[span["start"]:span["end"]] in item.text
    assert chunker.validate(document, chunks).valid
    assert not chunker.validate(document, chunks).warnings


def test_tables_without_rows_and_back_to_back_tables_do_not_lose_headers():
    document = _document(
        "## Results\n| First | Value |\n| --- | --- |\n\n"
        "| Second | Value |\n| --- | --- |\n| A | B |\n\n"
        "| Third | Value |\n| --- | --- |\n| C | D |"
    )
    body = "\n".join(item.text for item in _children(MedicalParentChildChunker(), document))
    assert "First | Value" in body
    assert "Second | Value" in body
    assert "Third | Value" in body
    assert "A | B" in body and "C | D" in body


def test_fenced_markdown_examples_do_not_create_sections_or_tables():
    document = _document(
        "## Notes\n```markdown\n# This is code\n| A | B |\n| --- | --- |\n"
        "| C | D |\n```\n\nStill notes.\n## Next\nNext body."
    )
    children = _children(MedicalParentChildChunker(), document)
    assert children[0].section_path == [document.title, "Notes"]
    assert "# This is code" in children[0].text
    assert "Table header:" not in children[0].text
    assert children[-1].section_path == [document.title, "Next"]


def test_setext_headings_are_reflected_in_section_paths():
    document = _document("Overview\n========\nIntro.\n\nSymptoms\n--------\nFatigue.")
    children = _children(MedicalParentChildChunker(), document)
    assert children[0].section_path == [document.title, "Overview"]
    assert children[-1].section_path == [document.title, "Overview", "Symptoms"]


def test_unpunctuated_plain_text_is_bounded_and_source_complete():
    document = _document("## Text\n" + "甲乙丙丁" * 400)
    chunker = MedicalParentChildChunker(target_tokens=80, min_tokens=20, max_tokens=100)
    children = _children(chunker, document)
    assert len(children) > 1
    assert all(item.token_count <= 100 for item in children)
    assert "".join(item.text for item in children) == "甲乙丙丁" * 400
    assert all(document.normalized_content[item.char_start:item.char_end] == item.text for item in children)


def test_small_tail_does_not_push_previous_chunk_past_maximum():
    document = _document("## Text\n" + "甲" * 95 + "。\n\n" + "乙" * 15 + "。")
    chunker = MedicalParentChildChunker(target_tokens=80, min_tokens=20, max_tokens=100)
    children = _children(chunker, document)
    assert all(item.token_count <= 100 for item in children)


def test_medical_paragraph_uses_bounded_cores_and_neighbor_context():
    content = "成人肾功能不全患者需由医生评估。用法用量：每日 5 mg；若出现不良反应，应暂停并就医。"
    document = _document("## 示例\n" + content)
    chunker = MedicalParentChildChunker(target_tokens=20, min_tokens=5, max_tokens=30)
    children = _children(chunker, document)
    assert len(children) > 1
    assert all(item.token_count <= 30 for item in children)
    assert "".join(item.text for item in children) == normalize_document_text(content)
    window = children[0].metadata["context_spans"][0]
    assert "不良反应" in document.normalized_content[window["start"]:window["end"]]


def test_oversized_protected_paragraph_is_bounded_without_losing_source():
    document = _document("## 示例\n用法用量：" + "甲" * 200 + "；仅按医生处方使用。")
    chunker = MedicalParentChildChunker(target_tokens=40, min_tokens=10, max_tokens=60)
    chunks = chunker.chunk(document)
    children = [item for item in chunks if item.chunk_type == "child"]
    parent = next(item for item in chunks if item.chunk_type == "parent")
    assert len(children) > 1
    assert all(item.token_count <= 60 for item in children)
    assert "".join(item.text for item in children) == parent.text
    assert chunker.validate(document, chunks).valid
    assert not chunker.validate(document, chunks).warnings


def test_medical_heading_and_adjacent_chinese_dose_do_not_bypass_the_limit():
    chunker = MedicalParentChildChunker(target_tokens=20, min_tokens=5, max_tokens=30)
    document = _document("## Contraindications\n" + "Background condition. " * 15)
    assert len(_children(chunker, document)) > 1
    assert all(item.token_count <= 30 for item in _children(chunker, document))
    document = _document("## 示例\n服用5 mg后，" + "甲" * 50 + "；请遵医嘱。")
    assert len(_children(chunker, document)) > 1
    assert all(item.token_count <= 30 for item in _children(chunker, document))


def test_evidence_grade_after_blank_line_is_available_through_neighbor_context():
    document = _document("## 建议\n推荐意见：" + "甲" * 40 + "。\n\n证据等级：A。")
    chunker = MedicalParentChildChunker(target_tokens=20, min_tokens=5, max_tokens=30)
    children = _children(chunker, document)
    assert len(children) > 1
    assert all(item.token_count <= 30 for item in children)
    qualified = next(item for item in children if item.evidence_grade == "A")
    window = qualified.metadata["context_spans"][0]
    assert "推荐意见" in document.normalized_content[window["start"]:window["end"]]
    assert document.normalized_content[qualified.char_start:qualified.char_end] == qualified.text


def test_validation_rejects_in_range_offsets_that_point_to_wrong_text():
    document = _document("## Notes\nSome clinical background.")
    chunker = MedicalParentChildChunker()
    chunks = chunker.chunk(document)
    child = next(item for item in chunks if item.chunk_type == "child")
    malformed = replace(child, char_start=0, char_end=len(child.text))
    assert not chunker.validate(document, [malformed if item.id == child.id else item for item in chunks]).valid


def test_normalization_preserves_markdown_indentation():
    content = "# Title\r\n\r\n- Main item\r\n  - Nested item\r\n\tIndented continuation\r\n"
    normalized = normalize_document_text(content)
    assert "\n  - Nested item\n\tIndented continuation" in normalized


def test_chunker_version_change_reprocesses_existing_identical_document():
    repository = InMemoryRAGRepository()
    previous = RAGIngestionService(repository, MedicalParentChildChunker(version="medical-parent-child-v2"))
    first = previous.ingest_text(logical_id="notes", title="Notes", content="## Notes\nSome background.")
    current = RAGIngestionService(repository, MedicalParentChildChunker())
    second = current.ingest_text(logical_id="notes", title="Notes", content="## Notes\nSome background.")
    assert not second.skipped
    assert second.document.id != first.document.id
    assert second.document.chunker_version == "medical-parent-child-v5"
