"""Answer citations preserve delivered source identity instead of retrieval rank."""

from __future__ import annotations

import copy
import json

import pytest

from app import citations
from app.citations import build_citation_snapshot
from agent.rag.models import Citation, Chunk, Document, Evidence
from agent.rag.trace import _row


def _record(index=1, *, retrieval_id="retrieval-1", document_id="document-1"):
    return {
        "retrieval_id": retrieval_id,
        "evidence": [{
            "rank": 1, "document_id": document_id, "chunk_id": "child-1",
            "version": "v2", "title": "A reference", "publisher": "Publisher",
            "source_url": "https://example.org/reference", "section_path": ["Scope"],
            "text": "Matched child only",
        }],
        "delivery": {
            "selected_ids": ["child-1"], "omitted_ids": ["child-omitted"],
            "source_windows": [{
                "citation_index": index, "document_id": document_id,
                "parent_chunk_id": "parent-1", "chunk_ids": ["child-1"],
                "start": 10, "end": 70, "text": "Matched child plus adjacent source text",
                "source_spans": [{"start": 10, "end": 70, "chunk_id": "child-1"}],
            }],
        },
    }


def test_multiple_retrievals_use_delivered_citation_numbers_not_rank():
    first = _record(1)
    second = _record(2, retrieval_id="retrieval-2", document_id="document-2")
    result = build_citation_snapshot([first, second])
    assert [source["citation_index"] for source in result["sources"]] == [1, 2]
    assert [source["retrieval_id"] for source in result["sources"]] == ["retrieval-1", "retrieval-2"]
    assert not result["truncated"]


def test_merged_windows_preserve_delivered_text_and_coordinates():
    record = _record()
    record["delivery"]["source_windows"][0]["chunk_ids"].append("child-2")
    record["evidence"].insert(0, {
        "rank": 1, "chunk_id": "unrelated", "document_id": "document-1", "title": "Wrong title",
    })
    source = build_citation_snapshot([record])["sources"][0]
    assert source["text"] == "Matched child plus adjacent source text"
    assert source["title"] == "A reference"
    assert source["chunk_ids"] == ["child-1", "child-2"]
    assert (source["start"], source["end"]) == (10, 70)
    assert source["source_spans"] == [{"start": 10, "end": 70, "chunk_id": "child-1"}]
    assert source["version"] == "v2"


def test_omitted_evidence_and_legacy_traces_cannot_invent_citations():
    record = _record()
    omitted = dict(record["evidence"][0], chunk_id="child-omitted", rank=2)
    record["evidence"].append(omitted)
    legacy = {"retrieval_id": "old", "evidence": [omitted]}
    result = build_citation_snapshot([record, legacy])
    assert len(result["sources"]) == 1
    assert result["sources"][0]["chunk_ids"] == ["child-1"]
    assert build_citation_snapshot([legacy])["sources"] == []


def test_duplicate_events_are_idempotent_but_same_number_conflicts_are_unresolved():
    first = _record()
    replay = copy.deepcopy(first)
    assert len(build_citation_snapshot([first, replay])["sources"]) == 1
    replay["retrieval_id"] = "replayed-with-new-id"
    assert len(build_citation_snapshot([first, replay])["sources"]) == 1
    conflict = _record(document_id="different-document")
    result = build_citation_snapshot([first, conflict, first])
    assert result["sources"] == []
    assert result["ambiguous_indices"] == [1]


def test_conflicting_version_or_window_text_cannot_reuse_citation_number():
    first = _record()
    changed = copy.deepcopy(first)
    changed["evidence"][0]["version"] = "v3"
    assert build_citation_snapshot([first, changed])["ambiguous_indices"] == [1]
    changed = copy.deepcopy(first)
    changed["delivery"]["source_windows"][0]["text"] = "Different source text"
    assert build_citation_snapshot([first, changed])["ambiguous_indices"] == [1]


def test_truncation_or_invalid_replay_cannot_hide_source_identity_conflicts():
    first = _record()
    first["delivery"]["source_windows"][0]["text"] = "same" * 2000 + "first"
    second = copy.deepcopy(first)
    second["delivery"]["source_windows"][0]["text"] = "same" * 2000 + "second"
    result = build_citation_snapshot([first, second])
    assert result["sources"] == [] and result["ambiguous_indices"] == [1]
    second = _record()
    second["delivery"]["source_windows"][0]["document_id"] = "d" * 1000
    result = build_citation_snapshot([_record(), second])
    assert result["sources"] == [] and result["ambiguous_indices"] == [1]


def test_snapshot_does_not_share_mutable_state_with_trace():
    record = _record()
    source = build_citation_snapshot([record])["sources"][0]
    source["chunk_ids"].append("modified")
    source["section_path"].append("modified")
    source["source_spans"][0]["start"] = 999
    assert record["delivery"]["source_windows"][0]["chunk_ids"] == ["child-1"]
    assert record["evidence"][0]["section_path"] == ["Scope"]
    assert record["delivery"]["source_windows"][0]["source_spans"][0]["start"] == 10


@pytest.mark.parametrize("index", [True, False, "1", 1.0, 0, -1, 1_000_000_001, None])
def test_only_bounded_positive_integer_indices_are_accepted(index):
    result = build_citation_snapshot([_record(index)])
    assert result["sources"] == []
    assert result["truncated"]


@pytest.mark.parametrize("url", ["javascript:alert(1)", "data:text/html,test", "//example.org", "https://", "https://example.org/\nunsafe", "https://example.org/" + "x" * 2048])
def test_invalid_or_shortened_urls_are_never_retained_as_links(url):
    record = _record()
    record["evidence"][0]["source_url"] = url
    source = build_citation_snapshot([record])["sources"][0]
    assert source["source_url"] == ""
    assert source["metadata_truncated"]


def test_upstream_and_local_truncation_remain_explicit():
    record = _record()
    record["delivery"]["source_windows"][0]["text"] = "x" * 9000
    record["evidence"][0]["title"] = "t" * 1000
    result = build_citation_snapshot([record])
    source = result["sources"][0]
    assert len(source["text"]) == 8000 and source["text_truncated"]
    assert len(source["title"]) == 512 and source["metadata_truncated"]
    assert result["truncated"]
    assert build_citation_snapshot([_record()], truncated=True)["truncated"]
    record = _record()
    record["delivery"]["source_windows"][0]["text_truncated"] = True
    assert build_citation_snapshot([record])["sources"][0]["text_truncated"]


def test_total_payload_limit_counts_escaped_unicode_and_marks_loss():
    records = []
    for index in range(1, 129):
        record = _record(index, retrieval_id=f"retrieval-{index}")
        record["delivery"]["source_windows"][0]["text"] = "\U0001f9ea\x00\ud800" * 2600
        records.append(record)
    result = build_citation_snapshot(records)
    assert len(json.dumps(result, ensure_ascii=True).encode("ascii")) <= citations._MAX_PAYLOAD_BYTES
    assert result["truncated"]
    assert len(result["sources"]) == 128
    assert all(source["text_truncated"] for source in result["sources"])


def test_source_count_limit_and_invalid_metadata_are_bounded():
    record = _record()
    window = record["delivery"]["source_windows"][0]
    record["delivery"]["source_windows"] = [dict(window, citation_index=index) for index in range(1, 70)]
    result = build_citation_snapshot([record, None, {"delivery": {"source_windows": "bad"}}])
    assert len(result["sources"]) == citations._MAX_WINDOWS
    assert result["truncated"]


def test_invalid_offsets_and_foreign_spans_do_not_claim_source_coordinates():
    record = _record()
    window = record["delivery"]["source_windows"][0]
    window["source_spans"].append({"start": 0, "end": 999999})
    source = build_citation_snapshot([record])["sources"][0]
    assert source["source_spans"] == [{"start": 10, "end": 70, "chunk_id": "child-1"}]
    assert source["metadata_truncated"]
    window["start"] = True
    source = build_citation_snapshot([record])["sources"][0]
    assert source["start"] is None and source["end"] is None
    assert source["source_spans"] == []


def test_matching_requires_document_identity_and_does_not_guess_window_pages():
    record = _record()
    metadata = record["evidence"][0]
    metadata.update(asset_id="asset-1", extraction_methods=["native_text"], page_start=1, page_end=2)
    source = build_citation_snapshot([record])["sources"][0]
    assert source["asset_id"] == "asset-1"
    assert source["page_start"] is None and source["page_end"] is None
    assert source["metadata_truncated"]
    metadata["document_id"] = "another-document"
    source = build_citation_snapshot([record])["sources"][0]
    assert source["title"] == ""
    assert source["metadata_truncated"]


def test_trace_metadata_retains_bounded_document_version():
    document = Document("logical", "Reference", "source", "source", "checksum", version="v2026")
    chunk = Chunk(document.id, "source", "source", ["Scope"], 1)
    citation = Citation(document.id, chunk.id, document.title, document.publisher, "stale", [])
    evidence = Evidence(document, chunk, None, citation)
    assert _row(evidence, 1)["version"] == "v2026"
    document.version = "v" * 1000
    row = _row(evidence, 1)
    assert len(row["version"]) == 128
    assert row["metadata_truncated"]
