"""Retrieval diagnostics stay isolated, bounded, and out of model prompts."""

from __future__ import annotations

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List

import pytest

from agent.rag.context import RAGContextProvider, create_rag_search_tool
from agent.rag.decomposition import QueryDecomposition
from agent.rag.models import (
    Chunk, Citation, Document, Evidence, EvidenceBundle, EvidenceStatus,
    MedicalQuery, RetrievalHit,
)
from agent.rag.pipeline import RAGConfig, RAGPipeline, format_evidence_context
from agent.rag.repository import InMemoryRAGRepository
from agent.rag.trace import capture_retrieval_trace, emit_retrieval_trace, retrieval_origin


def _evidence(index: int, text: str = "完整医学原文") -> Evidence:
    document = Document(
        logical_id=f"logical-{index}", title=f"文档 {index}", raw_content=text,
        normalized_content=text, checksum=f"checksum-{index}", id=f"document-{index}",
        source_url=f"https://example.org/{index}", publisher="医学资料发布者",
    )
    parent = Chunk(
        document_id=document.id, text="父章节", contextual_text="父章节",
        section_path=["章节"], sequence=0, chunk_type="parent", id=f"parent-{index}",
    )
    child = Chunk(
        document_id=document.id, text=text, contextual_text=f"仅检索前缀 {text}",
        section_path=["章节", "子节"], sequence=1, parent_chunk_id=parent.id,
        content_hash=f"hash-{index}", id=f"chunk-{index}",
    )
    return Evidence(
        document, child, parent,
        Citation(document.id, child.id, document.title, document.publisher, "1", child.section_path),
        bm25_score=1.2, dense_score=0.9, rrf_score=0.03,
    )


def _bundle(items: List[Evidence]) -> EvidenceBundle:
    return EvidenceBundle(
        EvidenceStatus.SUFFICIENT if items else EvidenceStatus.INSUFFICIENT,
        MedicalQuery("原始问题", "改写问题", ["关键词"], ["语义"]),
        evidence=list(items), candidates=list(items),
    )


class _FixedRetriever:
    def __init__(self, name: str, items: List[Evidence], *, fail: bool = False) -> None:
        self.name = name
        self.items = items
        self.fail = fail
        self.calls = 0

    def search(self, query: MedicalQuery, limit: int = 20) -> List[RetrievalHit]:
        self.calls += 1
        if self.fail:
            raise RuntimeError("retriever unavailable")
        return [RetrievalHit(item.chunk.id, 1 / (index + 1), index + 1, self.name)
                for index, item in enumerate(self.items[:limit])]


class _ReverseReranker:
    def __init__(self, *, fail: bool = False) -> None:
        self.calls = 0
        self.fail = fail

    def rerank(self, query: MedicalQuery, evidence: List[Evidence]) -> List[Evidence]:
        self.calls += 1
        if self.fail:
            raise RuntimeError("reranker unavailable")
        for index, item in enumerate(evidence):
            item.rerank_score = float(index + 1)
        evidence.reverse()
        return evidence


def _pipeline(*, count: int = 2, evidence_limit: int = 1):
    repository = InMemoryRAGRepository()
    items = [_evidence(index) for index in range(count)]
    for item in items:
        repository.insert_document(item.document)
        repository.insert_chunks([item.parent_chunk, item.chunk])
    lexical = _FixedRetriever("bm25", items)
    dense = _FixedRetriever("dense", items)
    reranker = _ReverseReranker()
    pipeline = RAGPipeline(
        repository, lexical, dense, reranker=reranker,
        config=RAGConfig(evidence_limit=evidence_limit),
    )
    return pipeline, lexical, dense, reranker


def test_trace_keeps_fusion_and_final_order_without_extra_calls():
    pipeline, lexical, dense, reranker = _pipeline()
    traces: List[Dict[str, Any]] = []
    with capture_retrieval_trace(traces.append):
        result = pipeline.retrieve("用户问题")
    assert len(traces) == 1
    trace = traces[0]
    assert [row["chunk_id"] for row in trace["candidates"]] == ["chunk-0", "chunk-1"]
    assert [row["chunk_id"] for row in trace["evidence"]] == ["chunk-1"]
    assert trace["candidates"][0]["rerank_score"] == 1.0
    assert trace["candidate_count"] == 2 and trace["evidence_count"] == 1
    assert [item.chunk.id for item in result.candidates] == ["chunk-0", "chunk-1"]
    assert (lexical.calls, dense.calls, reranker.calls) == (1, 1, 1)
    assert not trace["payload_truncated"]


def test_initial_and_tool_origins_restore_after_each_call():
    pipeline, *_ = _pipeline()
    traces: List[Dict[str, Any]] = []
    with capture_retrieval_trace(traces.append, agent_name="researcher"):
        RAGContextProvider(pipeline).prepare("首次问题")
        create_rag_search_tool(pipeline).run(query="补查问题")
        pipeline.retrieve("直接问题")
    assert [trace["origin"] for trace in traces] == ["initial", "tool", "unknown"]
    assert [trace["query"] for trace in traces] == ["首次问题", "补查问题", "直接问题"]
    assert {trace["agent_name"] for trace in traces} == {"researcher"}
    assert len({trace["retrieval_id"] for trace in traces}) == 3


def test_trace_uses_real_document_id_and_original_child_body():
    item = _evidence(1, "第一段\n第二段\n| 表头 |\n| 内容 |")
    item.citation.document_id = "not-the-parent-document"
    traces: List[Dict[str, Any]] = []
    with capture_retrieval_trace(traces.append):
        emit_retrieval_trace(_bundle([item]))
    row = traces[0]["evidence"][0]
    assert row["document_id"] == "document-1"
    assert row["parent_chunk_id"] == "parent-1"
    assert row["chunk_id"] == "chunk-1"
    assert row["text"] == item.chunk.text
    assert row["section_path"] == ["章节", "子节"]
    assert row["source_url"] == "https://example.org/1"
    assert "citation" not in row


def test_parsed_trace_exposes_bounded_source_summary_not_raw_regions():
    item = _evidence(1)
    item.chunk.page_start, item.chunk.page_end = 2, 4
    item.chunk.metadata["parsing"] = {
        "asset_id": "source-asset",
        "extraction_methods": ["native_text", "image_model_description"],
        "source_regions": [{"page": 2, "bbox": [1, 2, 3, 4], "secret": "not-for-trace"}],
        "raw_json": "not-for-trace",
    }
    traces = []
    with capture_retrieval_trace(traces.append):
        emit_retrieval_trace(_bundle([item]))
    for row in traces[0]["evidence"] + traces[0]["candidates"]:
        assert row["asset_id"] == "source-asset"
        assert (row["page_start"], row["page_end"]) == (2, 4)
        assert row["extraction_methods"] == ["native_text", "image_model_description"]
        assert "source_regions" not in row and "parsing" not in row
    assert "not-for-trace" not in json.dumps(traces)


def test_parsed_trace_limits_metadata_and_rejects_noninteger_page_numbers():
    item = _evidence(1)
    item.chunk.metadata["parsing"] = {
        "asset_id": "a" * 1000,
        "extraction_methods": ["b" * 500] * 100,
    }
    item.chunk.page_start, item.chunk.page_end = True, 10 ** 20
    traces = []
    with capture_retrieval_trace(traces.append):
        emit_retrieval_trace(_bundle([item]))
    row = traces[0]["evidence"][0]
    assert len(row["asset_id"]) == 128
    assert len(row["extraction_methods"]) == 16
    assert all(len(method) == 128 for method in row["extraction_methods"])
    assert row["page_start"] is None and row["page_end"] is None
    assert row["metadata_truncated"] and traces[0]["payload_truncated"]


@pytest.mark.parametrize("method", ["image_model_description", "model_generated", "visual_description"])
def test_generated_source_is_never_presented_as_direct_original_text(method):
    item = _evidence(1)
    item.chunk.page_start, item.chunk.page_end = 1, 3
    item.chunk.metadata["parsing"] = {"asset_id": "source", "extraction_methods": [method]}
    context = format_evidence_context(_bundle([item]))
    assert f"Extraction methods: {method}" in context
    assert "Original pages: 1-3" in context
    assert "not direct source text" in context
    assert context.index("not direct source text") < context.index(item.chunk.text)


def test_native_extraction_has_source_label_without_generated_warning():
    item = _evidence(1)
    item.chunk.page_start, item.chunk.page_end = 2, 2
    item.chunk.metadata["parsing"] = {"asset_id": "source", "extraction_methods": ["native_text"]}
    context = format_evidence_context(_bundle([item]))
    assert "Extraction methods: native_text" in context
    assert "Original pages: 2" in context
    assert "not direct source text" not in context


def test_legacy_text_evidence_context_does_not_gain_parsing_labels():
    context = format_evidence_context(_bundle([_evidence(1)]))
    assert "Extraction methods:" not in context
    assert "Original pages:" not in context
    assert "not direct source text" not in context


def test_observer_is_not_called_outside_scope_and_does_not_serialize(monkeypatch):
    import agent.rag.trace as trace_module

    def forbidden(*args):
        pytest.fail("Diagnostics must not be serialized without an observer")

    monkeypatch.setattr(trace_module, "_build_payload", forbidden)
    pipeline, *_ = _pipeline()
    assert pipeline.retrieve("无观察者").sufficient


def test_observer_failure_cannot_break_retrieval():
    pipeline, *_ = _pipeline()

    def broken(payload):
        raise RuntimeError("display disconnected")

    with capture_retrieval_trace(broken):
        assert pipeline.retrieve("仍然回答").sufficient


def test_observer_cannot_mutate_evidence_or_inject_trace_into_prompt():
    item = _evidence(1)
    bundle = _bundle([item])
    bundle.candidates.append(_evidence(2, "未选中的候选不应进入模型上下文"))
    before = format_evidence_context(bundle)

    def mutate(payload):
        payload["evidence"][0]["text"] = "改变正文"
        payload["evidence"][0]["section_path"].append("注入")

    with capture_retrieval_trace(mutate):
        emit_retrieval_trace(bundle)
    assert format_evidence_context(bundle) == before
    assert "未选中的候选" not in before
    assert item.chunk.section_path == ["章节", "子节"]


@pytest.mark.parametrize("failure", ["none", "dense", "all", "reranker"])
def test_empty_failed_and_degraded_retrieval_emit_honest_status(failure):
    pipeline, lexical, dense, reranker = _pipeline(count=0 if failure == "none" else 2)
    lexical.fail = failure == "all"
    dense.fail = failure in {"dense", "all"}
    reranker.fail = failure == "reranker"
    traces: List[Dict[str, Any]] = []
    with capture_retrieval_trace(traces.append):
        result = pipeline.retrieve("检索状态")
    assert len(traces) == 1
    trace = traces[0]
    assert trace["status"] == result.status.value
    assert trace["degraded_components"] == result.degraded_components
    assert trace["missing_information"] == result.missing_information
    assert trace["evidence_count"] == len(result.evidence)
    assert trace["candidate_count"] == len(result.candidates)
    if failure == "all":
        assert trace["status"] == "retrieval_failed"
        assert trace["evidence_count"] == trace["candidate_count"] == 0
    elif failure == "none":
        assert trace["status"] == "insufficient"


def test_parallel_retrieval_emits_only_merged_deduplicated_bundle():
    pipeline, lexical, dense, reranker = _pipeline()

    class Decomposer:
        calls = 0

        def decompose(self, text):
            self.calls += 1
            return QueryDecomposition(mode="parallel", subquestions=["子问题一", "子问题二"])

    pipeline.decomposer = Decomposer()
    traces: List[Dict[str, Any]] = []
    with capture_retrieval_trace(traces.append):
        result = pipeline.retrieve("复合原始问题")
    assert len(traces) == 1
    assert result.query.mode == "parallel"
    assert traces[0]["query"] == "复合原始问题"
    assert traces[0]["candidate_count"] == 2
    assert traces[0]["evidence_count"] == 1
    assert [row["chunk_id"] for row in traces[0]["candidates"]] == ["chunk-0", "chunk-1"]
    assert (lexical.calls, dense.calls, reranker.calls, pipeline.decomposer.calls) == (2, 2, 2, 1)


def test_nested_scopes_restore_observer_and_origin_after_exception():
    bundle = _bundle([_evidence(1)])
    outer: List[Dict[str, Any]] = []
    inner: List[Dict[str, Any]] = []
    with capture_retrieval_trace(outer.append, agent_name="outer"), retrieval_origin("initial"):
        with pytest.raises(RuntimeError):
            with capture_retrieval_trace(inner.append, agent_name="inner"), retrieval_origin("tool"):
                emit_retrieval_trace(bundle)
                raise RuntimeError("scope exits")
        emit_retrieval_trace(bundle)
    emit_retrieval_trace(bundle)
    assert [(row["agent_name"], row["origin"]) for row in outer] == [("outer", "initial")]
    assert [(row["agent_name"], row["origin"]) for row in inner] == [("inner", "tool")]


def test_concurrent_async_requests_and_thread_offload_are_isolated():
    pipeline, *_ = _pipeline()

    async def run_one(name):
        traces = []
        with capture_retrieval_trace(traces.append, agent_name=name), retrieval_origin("tool"):
            await asyncio.sleep(0)
            await asyncio.to_thread(pipeline.retrieve, name)
        return traces

    async def run_both():
        return await asyncio.gather(run_one("first"), run_one("second"))

    results = asyncio.run(run_both())
    for name, traces in zip(["first", "second"], results):
        assert len(traces) == 1
        assert traces[0]["agent_name"] == traces[0]["query"] == name
        assert traces[0]["origin"] == "tool"


def test_concurrent_thread_scopes_do_not_share_observers():
    barrier = threading.Barrier(2)

    def run_one(name):
        traces = []
        with capture_retrieval_trace(traces.append, agent_name=name):
            barrier.wait(timeout=5)
            emit_retrieval_trace(_bundle([_evidence(1)]))
        return traces

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(run_one, ["first", "second"]))
    assert [[row["agent_name"] for row in rows] for rows in results] == [["first"], ["second"]]


@pytest.mark.parametrize("length", [7999, 8000, 8001])
def test_text_limit_is_explicit_without_altering_original_chunks(length):
    item = _evidence(1, "x" * length)
    traces = []
    with capture_retrieval_trace(traces.append):
        emit_retrieval_trace(_bundle([item]))
    row = traces[0]["evidence"][0]
    assert row["text"] == "x" * min(length, 8000)
    assert row["text_truncated"] is (length > 8000)
    assert traces[0]["payload_truncated"] is (length > 8000)
    assert len(item.chunk.text) == length


def test_row_limits_keep_actual_counts_and_truncation_flags():
    bundle = _bundle([_evidence(index, "short") for index in range(75)])
    traces = []
    with capture_retrieval_trace(traces.append):
        emit_retrieval_trace(bundle)
    trace = traces[0]
    assert trace["candidate_count"] == trace["evidence_count"] == 75
    assert len(trace["candidates"]) == 60
    assert len(trace["evidence"]) == 16
    assert trace["candidates_truncated"] and trace["evidence_truncated"]
    assert trace["payload_truncated"]


def test_payload_budget_prioritizes_final_evidence_and_counts_unicode_bytes():
    bundle = _bundle([_evidence(index, "😀" * 9000) for index in range(70)])
    traces = []
    with capture_retrieval_trace(traces.append):
        emit_retrieval_trace(bundle)
    trace = traces[0]
    assert len(json.dumps(trace, ensure_ascii=True, allow_nan=False).encode("ascii")) <= 256 * 1024
    assert len(json.dumps(trace, ensure_ascii=False, allow_nan=False).encode("utf-8")) <= 256 * 1024
    assert trace["candidates"] == []
    assert len(trace["evidence"]) == 16
    assert trace["evidence_count"] == trace["candidate_count"] == 70
    assert trace["payload_truncated"] and trace["candidates_truncated"]
    assert all(row["text_truncated"] for row in trace["evidence"])


def test_metadata_is_bounded_and_never_breaks_json_budget():
    items = [_evidence(index, "x") for index in range(20)]
    for item in items:
        item.document.title = item.document.publisher = item.document.id = "😀" * 9000
        item.chunk.id = item.chunk.parent_chunk_id = "😀" * 9000
        item.chunk.section_path = ["😀" * 9000] * 40
        item.document.source_url = "https://example.org/" + "x" * 3000
    bundle = _bundle(items)
    bundle.query.original = "😀" * 9000
    bundle.degraded_components = ["😀" * 9000] * 30
    bundle.missing_information = ["😀" * 9000] * 30
    traces = []
    with capture_retrieval_trace(traces.append, agent_name="😀" * 9000):
        emit_retrieval_trace(bundle)
    trace = traces[0]
    assert len(json.dumps(trace, ensure_ascii=True, allow_nan=False).encode("ascii")) <= 256 * 1024
    assert trace["payload_truncated"]
    assert trace["candidate_count"] == trace["evidence_count"] == 20
    assert len(trace["query"]) == 4000
    assert len(trace["degraded_components"]) == len(trace["missing_information"]) == 16
    for row in trace["evidence"]:
        assert len(row["title"]) <= 512 and len(row["document_id"]) <= 256
        assert len(row["section_path"]) <= 16
        assert all(len(value) <= 128 for value in row["section_path"])
        assert row["source_url"] == ""
        assert row["metadata_truncated"]


@pytest.mark.parametrize("url", ["javascript:alert(1)", "data:text/html,<script>", "file:///private", "https://[broken"])
def test_invalid_source_urls_and_nonfinite_scores_are_json_safe(url):
    item = _evidence(1, '<img onerror="alert(1)">\n\u0000\\')
    item.document.source_url = url
    item.bm25_score = float("nan")
    item.dense_score = float("inf")
    item.rrf_score = float("-inf")
    item.rerank_score = None
    traces = []
    with capture_retrieval_trace(traces.append):
        emit_retrieval_trace(_bundle([item]))
    row = traces[0]["evidence"][0]
    assert row["source_url"] == ""
    assert [row[key] for key in ["bm25_score", "dense_score", "rrf_score", "rerank_score"]] == [None] * 4
    assert json.loads(json.dumps(traces[0], allow_nan=False))["evidence"][0]["text"] == item.chunk.text
