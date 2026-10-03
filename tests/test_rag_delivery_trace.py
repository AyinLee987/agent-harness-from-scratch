"""Distinguish retrieved evidence from the bounded source windows actually delivered."""

from __future__ import annotations

import asyncio
import copy
import json

import pytest

from agent.rag.models import (
    Chunk, Citation, Document, Evidence, EvidenceBundle, EvidenceContext, EvidenceStatus, MedicalQuery,
)
from agent.rag.trace import capture_retrieval_trace, defer_retrieval_trace, emit_retrieval_trace, retrieval_origin


def _bundle(count: int = 2, body: str = "The matching sentence.") -> EvidenceBundle:
    items = []
    for index in range(count):
        document = Document(
            id=f"document-{index}", logical_id=f"source-{index}", title=f"Source {index}",
            raw_content=body, normalized_content=body, checksum=f"checksum-{index}",
        )
        chunk = Chunk(
            id=f"chunk-{index}", document_id=document.id, text=body,
            contextual_text=body, section_path=["Findings"], sequence=index,
            parent_chunk_id=f"parent-{index}", char_end=len(body), content_hash=f"hash-{index}",
        )
        citation = Citation(document.id, chunk.id, document.title, "Publisher", "1", ["Findings"])
        items.append(Evidence(document, chunk, None, citation))
    query = MedicalQuery("Question", "Question", ["Question"], ["Question"])
    return EvidenceBundle(EvidenceStatus.SUFFICIENT, query, items, candidates=list(items))


def _window(index: int = 0, body: str = "Before. The matching sentence. After.") -> dict:
    return {
        "document_id": f"document-{index}", "parent_chunk_id": f"parent-{index}",
        "chunk_ids": [f"before-{index}", f"chunk-{index}", f"after-{index}"],
        "start": 10, "end": 10 + len(body), "text": body,
        "source_spans": [{"start": 10, "end": 10 + len(body), "chunk_id": f"chunk-{index}"}],
    }


def _context() -> EvidenceContext:
    return EvidenceContext(
        text="Rendered prompt with citation metadata.", status=EvidenceStatus.INSUFFICIENT,
        selected_ids=["chunk-0"], omitted_ids=["chunk-1"], source_windows=[_window()],
    )


def _capture(bundle: EvidenceBundle, context: EvidenceContext) -> dict:
    traces = []
    with capture_retrieval_trace(traces.append):
        emit_retrieval_trace(bundle, context)
    assert len(traces) == 1
    return traces[0]


def test_delivery_keeps_retrieval_diagnostics_separate_from_actual_context():
    bundle, context = _bundle(), _context()
    trace = _capture(bundle, context)
    assert trace["retrieval_status"] == "sufficient"
    assert trace["status"] == trace["delivery"]["status"] == "insufficient"
    assert trace["candidate_count"] == trace["evidence_count"] == 2
    assert [row["chunk_id"] for row in trace["evidence"]] == ["chunk-0", "chunk-1"]
    assert trace["evidence"][0]["text"] == bundle.evidence[0].chunk.text
    delivery = trace["delivery"]
    assert delivery["selected_ids"] == ["chunk-0"]
    assert delivery["omitted_ids"] == ["chunk-1"]
    assert delivery["selected_count"] == delivery["omitted_count"] == 1
    assert delivery["source_windows"][0]["text"] == context.source_windows[0]["text"]
    assert delivery["source_windows"][0]["chunk_ids"] == ["before-0", "chunk-0", "after-0"]
    assert delivery["source_windows"][0]["source_spans"] == context.source_windows[0]["source_spans"]
    assert context.text not in json.dumps(trace)
    assert not trace["payload_truncated"] and not delivery["truncated"]


def test_nested_defer_emits_once_after_assembly_with_original_origin(monkeypatch):
    import agent.rag.trace as trace_module

    original = trace_module._build_payload
    serialized = []

    def build(*args, **kwargs):
        serialized.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(trace_module, "_build_payload", build)
    bundle, context, traces = _bundle(), _context(), []
    with capture_retrieval_trace(traces.append), retrieval_origin("initial"):
        with defer_retrieval_trace():
            emit_retrieval_trace(bundle)
            with pytest.raises(ValueError), defer_retrieval_trace():
                emit_retrieval_trace(bundle, context)
                raise ValueError("A nested operation stopped.")
            emit_retrieval_trace(bundle, context)
            assert not serialized
        emit_retrieval_trace(bundle, context)
    assert len(traces) == len(serialized) == 1
    assert traces[0]["origin"] == "initial"
    assert traces[0]["delivery"]["selected_ids"] == ["chunk-0"]


def test_failed_assembly_never_replays_a_suppressed_successful_retrieval():
    traces, bundle = [], _bundle()
    with capture_retrieval_trace(traces.append):
        with pytest.raises(ValueError), defer_retrieval_trace():
            emit_retrieval_trace(bundle)
            raise ValueError("The context budget did not fit metadata.")
        assert traces == []
        emit_retrieval_trace(bundle)
    assert len(traces) == 1
    assert traces[0]["status"] == "sufficient"
    assert "delivery" not in traces[0] and "retrieval_status" not in traces[0]


def test_empty_delivery_reports_no_delivered_windows_despite_retrieved_candidates():
    context = EvidenceContext("Evidence is insufficient.", EvidenceStatus.INSUFFICIENT, omitted_ids=["chunk-0", "chunk-1"])
    trace = _capture(_bundle(), context)
    assert trace["evidence_count"] == 2 and trace["status"] == "insufficient"
    assert trace["delivery"]["selected_ids"] == trace["delivery"]["source_windows"] == []
    assert trace["delivery"]["omitted_count"] == 2


def test_source_windows_only_expose_allowlisted_locations_and_never_raw_regions():
    context = _context()
    context.source_windows[0]["parsing"] = {"raw_json": "private parser output"}
    context.source_windows[0]["source_regions"] = [{"secret": "private parser output"}]
    context.source_windows[0]["source_spans"][0]["private"] = "private parser output"
    trace = _capture(_bundle(), context)
    assert "private parser output" not in json.dumps(trace)
    assert set(trace["delivery"]["source_windows"][0]["source_spans"][0]) == {"start", "end", "chunk_id"}


def test_delivered_window_parsing_metadata_is_bounded_and_independent():
    context = _context()
    raw = context.source_windows[0]
    raw.update(asset_id="a" * 1000, extraction_methods=["m" * 1000] * 30,
               page_start=True, page_end=10 ** 30)
    trace = _capture(_bundle(), context)
    window = trace["delivery"]["source_windows"][0]
    assert len(window["asset_id"]) == 128
    assert len(window["extraction_methods"]) == 16
    assert all(len(method) == 128 for method in window["extraction_methods"])
    assert window["page_start"] is None and window["page_end"] is None
    assert window["metadata_truncated"] and trace["delivery"]["truncated"]
    window["extraction_methods"].clear()
    assert len(raw["extraction_methods"]) == 30


def test_delivery_bounds_preserve_real_counts_and_mark_omitted_diagnostics():
    context = EvidenceContext(
        "unused", EvidenceStatus.SUFFICIENT,
        selected_ids=[f"selected-{index}" for index in range(75)],
        omitted_ids=[f"omitted-{index}" for index in range(75)],
        source_windows=[_window(index, "x" * 8001) for index in range(20)],
    )
    trace = _capture(_bundle(0), context)
    delivery = trace["delivery"]
    assert delivery["selected_count"] == delivery["omitted_count"] == 75
    assert delivery["source_window_count"] == 20
    assert len(delivery["selected_ids"]) <= 60 and len(delivery["omitted_ids"]) <= 60
    assert len(delivery["source_windows"]) <= 16
    assert delivery["selected_ids_truncated"] and delivery["omitted_ids_truncated"]
    assert delivery["source_windows_truncated"] and delivery["truncated"] and trace["payload_truncated"]
    assert all(len(row["text"]) <= 8000 and row["text_truncated"] for row in delivery["source_windows"])
    assert len(context.source_windows) == 20 and len(context.source_windows[0]["text"]) == 8001


def test_delivery_and_original_evidence_share_one_unicode_aware_payload_budget():
    bundle = _bundle(70, "😀" * 9000)
    context = EvidenceContext(
        "unused", EvidenceStatus.SUFFICIENT, selected_ids=[f"chunk-{index}" for index in range(20)],
        source_windows=[_window(index, "😀" * 9000) for index in range(20)],
    )
    trace = _capture(bundle, context)
    assert len(json.dumps(trace, ensure_ascii=True, allow_nan=False).encode("ascii")) <= 256 * 1024
    assert len(json.dumps(trace, ensure_ascii=False, allow_nan=False).encode("utf-8")) <= 256 * 1024
    assert trace["candidates"] == [] and trace["candidates_truncated"]
    assert trace["payload_truncated"] and trace["delivery"]["truncated"]
    assert trace["evidence_count"] == 70 and trace["delivery"]["source_window_count"] == 20


def test_delivery_metadata_cannot_bypass_budget_even_after_every_body_is_removed():
    bundle = _bundle(0)
    bundle.query.original = "😀" * 9000
    bundle.degraded_components = ["😀" * 9000] * 30
    bundle.missing_information = ["😀" * 9000] * 30
    windows = [_window(index, "x") for index in range(20)]
    for window in windows:
        window["document_id"] = window["parent_chunk_id"] = "😀" * 9000
        window["chunk_ids"] = ["😀" * 9000] * 80
        window["source_spans"] = [{"start": 10, "end": 11, "chunk_id": "😀" * 9000}] * 80
    context = EvidenceContext("unused", EvidenceStatus.SUFFICIENT, ["😀" * 9000] * 80, ["😀" * 9000] * 80, windows)
    trace = _capture(bundle, context)
    assert len(json.dumps(trace, ensure_ascii=True, allow_nan=False).encode("ascii")) <= 256 * 1024
    assert trace["payload_truncated"] and trace["delivery"]["truncated"]
    assert trace["delivery"]["selected_count"] == trace["delivery"]["omitted_count"] == 80


def test_invalid_source_offsets_are_not_turned_into_plausible_spans():
    context = _context()
    context.source_windows[0]["source_spans"] = [
        {"start": True, "end": 11}, {"start": 10, "end": float("nan")},
        {"start": -1, "end": 11}, {"start": 10, "end": 10},
        {"start": 9, "end": 11}, {"start": 10, "end": 10 ** 30},
        {"start": 10, "end": 11},
    ]
    trace = _capture(_bundle(), context)
    row = trace["delivery"]["source_windows"][0]
    assert row["source_spans"] == [{"start": 10, "end": 11}]
    assert row["source_spans_truncated"] and row["metadata_truncated"]
    json.dumps(trace, allow_nan=False)


def test_observer_changes_never_mutate_source_windows_or_evidence():
    bundle, context = _bundle(), _context()
    original = copy.deepcopy(context)

    def mutate(payload):
        window = payload["delivery"]["source_windows"][0]
        window["text"] = "Injected text"
        window["chunk_ids"].append("foreign")
        window["source_spans"][0]["start"] = 0

    with capture_retrieval_trace(mutate):
        emit_retrieval_trace(bundle, context)
    assert context == original
    assert bundle.evidence[0].chunk.text == "The matching sentence."


def test_deferred_async_request_does_not_suppress_another_requests_trace():
    async def scenario():
        ready, released = asyncio.Event(), asyncio.Event()
        first, second = [], []

        async def deferred():
            with capture_retrieval_trace(first.append, agent_name="first"):
                with defer_retrieval_trace():
                    emit_retrieval_trace(_bundle())
                    ready.set()
                    await released.wait()
                emit_retrieval_trace(_bundle(), _context())

        async def ordinary():
            await ready.wait()
            with capture_retrieval_trace(second.append, agent_name="second"):
                emit_retrieval_trace(_bundle())
            released.set()

        await asyncio.gather(deferred(), ordinary())
        return first, second

    first, second = asyncio.run(scenario())
    assert len(first) == len(second) == 1
    assert first[0]["agent_name"] == "first" and "delivery" in first[0]
    assert second[0]["agent_name"] == "second" and "delivery" not in second[0]
