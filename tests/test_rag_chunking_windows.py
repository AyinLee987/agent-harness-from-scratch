from __future__ import annotations

from dataclasses import replace

import pytest

from agent.rag.chunking import MedicalParentChildChunker, normalize_document_text
from agent.rag.models import Document


def _document(body: str, title: str = "Audit") -> Document:
    raw = "## Notes\n" + body
    return Document(logical_id="window-test", title=title, raw_content=raw,
                    normalized_content=normalize_document_text(raw), checksum="test")


@pytest.mark.parametrize("body", [
    "甲乙丙丁" * 5000,
    "abcdefghijklmnopqrstuvwxyz" * 1500,
    "剂量说明：" + "甲乙" * 10000 + "；必须经医生评估。",
    ("Evidence grade: A. " + "Supporting context " * 18 + "\n\n") * 25,
    "Start." + "\n" * 10000 + "End.",
    "```text\n" + "x" * 12000 + "\n```",
], ids=["chinese", "ascii", "clinical", "qualifiers", "whitespace", "code"])
def test_long_sources_have_bounded_exact_cores_and_separate_neighbor_windows(body):
    document = _document(body)
    chunker = MedicalParentChildChunker()
    chunks = chunker.chunk(document)
    parent = next(item for item in chunks if item.chunk_type == "parent")
    children = [item for item in chunks if item.chunk_type == "child"]
    assert len(children) > 1
    assert "".join(item.text for item in children) == parent.text
    for index, child in enumerate(children):
        assert child.token_count <= 400
        assert len(child.contextual_text.encode("utf-8")) <= 8192
        assert child.metadata["source_spans"] == [{"start": child.char_start, "end": child.char_end}]
        assert child.metadata["context_spans"] == [{
            "start": children[max(0, index - 1)].char_start,
            "end": children[min(len(children) - 1, index + 1)].char_end,
        }]
        assert child.contextual_text.endswith("Content: " + child.text)
    result = chunker.validate(document, chunks)
    assert result.valid, result.errors
    assert not result.warnings


@pytest.mark.parametrize("corruption", ["missing", "duplicate", "gap", "window"])
def test_validation_rejects_missing_duplicate_or_gapped_plain_cores(corruption):
    document = _document("甲" * 2000)
    chunker = MedicalParentChildChunker()
    chunks = chunker.chunk(document)
    child = [item for item in chunks if item.chunk_type == "child"][2]
    if corruption == "missing":
        chunks = [item for item in chunks if item.id != child.id]
    elif corruption == "duplicate":
        chunks.append(child)
    else:
        if corruption == "gap":
            altered = replace(child, text=child.text[1:], char_start=child.char_start + 1,
                              token_count=child.token_count - 1)
        else:
            altered = replace(child, metadata={**child.metadata, "context_spans": [{"start": 0, "end": len(document.normalized_content)}]})
        chunks = [altered if item.id == child.id else item for item in chunks]
    assert not chunker.validate(document, chunks).valid


def test_legacy_chunks_without_partition_metadata_remain_readable():
    document = _document("Existing source.")
    chunker = MedicalParentChildChunker()
    legacy = [replace(item, metadata={"chunker_version": "medical-parent-child-v4"})
              for item in chunker.chunk(document)]
    assert chunker.validate(document, legacy).valid


@pytest.mark.parametrize("key", ["target_tokens", "min_tokens", "max_tokens", "max_context_tokens"])
@pytest.mark.parametrize("value", [True, False, 0, -1, 2.5, "400"])
def test_chunking_limits_require_positive_integers(key, value):
    with pytest.raises(ValueError, match="positive integers"):
        MedicalParentChildChunker(**{key: value})


@pytest.mark.parametrize("location", ["title", "section"])
def test_long_heading_is_rejected_before_creating_oversized_embedding_input(location):
    document = (_document("Small body.", title="A" * 12000) if location == "title"
                else _document("## " + "A" * 12000 + "\nSmall body."))
    with pytest.raises(ValueError, match="metadata or section heading"):
        MedicalParentChildChunker().chunk(document)


def test_complete_context_uses_the_injected_counter_and_budget():
    document = _document("甲" * 3000)
    chunker = MedicalParentChildChunker(max_context_tokens=200, count_context_tokens=len)
    chunks = chunker.chunk(document)
    children = [item for item in chunks if item.chunk_type == "child"]
    assert all(len(item.contextual_text) <= 200 for item in children)
    assert "".join(item.text for item in children) == "甲" * 3000
    assert chunker.validate(document, chunks).valid


def test_context_budget_too_small_for_one_multibyte_character_fails_without_looping():
    document = _document("甲")
    prefix = "Document: Audit\nPublisher: unknown\nVersion: 1\nSection: Audit > Notes\nContent: "
    chunker = MedicalParentChildChunker(max_context_tokens=len(prefix.encode("utf-8")) + 1)
    with pytest.raises(ValueError, match="cannot fit a source character"):
        chunker.chunk(document)


def test_paragraph_boundary_takes_priority_over_a_later_comma():
    first = "甲" * 50 + "。\n\n"
    document = _document(first + "乙" * 30 + "，" + "丙" * 80)
    chunker = MedicalParentChildChunker(target_tokens=100, min_tokens=20, max_tokens=120)
    children = [item for item in chunker.chunk(document) if item.chunk_type == "child"]
    assert children[0].text == first


def test_sentence_between_target_and_maximum_is_used_before_hard_cutoff():
    first = "甲" * 300 + "。"
    document = _document(first + "乙" * 200)
    chunker = MedicalParentChildChunker()
    chunks = chunker.chunk(document)
    children = [item for item in chunks if item.chunk_type == "child"]
    assert children[0].text == first
    assert children[1].text == "乙" * 200
    assert chunker.validate(document, chunks).valid


def test_normalized_core_coverage_does_not_claim_raw_byte_identity():
    document = _document("ＡＢＣ  \r\n\r\n" + "甲" * 1000)
    chunks = MedicalParentChildChunker().chunk(document)
    parent = next(item for item in chunks if item.chunk_type == "parent")
    rebuilt = "".join(item.text for item in chunks if item.chunk_type == "child")
    assert rebuilt == parent.text
    assert rebuilt.startswith("ABC\n\n")
    assert "ＡＢＣ  \r\n" in document.raw_content


def test_sentence_boundaries_do_not_mistake_decimal_points_or_titles_for_sentence_ends():
    chunker = MedicalParentChildChunker(target_tokens=25, min_tokens=5, max_tokens=30)
    for phrase in (" 2.5 mg. ", " Dr. Smith reports. "):
        document = _document("甲" * 20 + phrase + "乙" * 80)
        children = [item for item in chunker.chunk(document) if item.chunk_type == "child"]
        assert children[0].text == "甲" * 20 + phrase


def test_neighbor_window_contains_complementary_conditions_across_a_core_boundary():
    document = _document("A 条件要求满足甲。" + "背景。" * 120 + "B 条件要求满足乙。")
    chunker = MedicalParentChildChunker(target_tokens=180, min_tokens=10, max_tokens=220)
    children = [item for item in chunker.chunk(document) if item.chunk_type == "child"]
    assert not any("A 条件" in item.text and "B 条件" in item.text for item in children)
    assert any("A 条件" in document.normalized_content[span["start"]:span["end"]]
               and "B 条件" in document.normalized_content[span["start"]:span["end"]]
               for child in children for span in child.metadata["context_spans"])


def test_population_in_adjacent_core_is_recorded_for_window_retrieval():
    document = _document("儿童" + "甲" * 398 + "关键证据乙。")
    children = [item for item in MedicalParentChildChunker().chunk(document) if item.chunk_type == "child"]
    assert children[1].population == []
    assert children[1].metadata["context_populations"] == ["pediatric"]


def test_context_population_labels_do_not_expand_to_the_entire_parent():
    document = _document("成人" + "甲" * 398 + "乙" * 400 + "丙" * 400 + "儿童" + "丁" * 400)
    children = [item for item in MedicalParentChildChunker().chunk(document) if item.chunk_type == "child"]
    assert children[0].metadata["context_populations"] == ["adult"]
    assert children[-1].metadata["context_populations"] == ["pediatric"]
