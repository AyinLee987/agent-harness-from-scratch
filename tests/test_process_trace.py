"""Keep process diagnostics consistent with the actual offline request path."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import pytest

from agent import InMemorySessionStore, LLMResponse, MockLLM, ToolCall, ToolRegistry, Usage
from agent.rag import InMemoryRAGRepository, MedicalParentChildChunker, RAGConfig, RAGIngestionService, RAGPipeline
from agent.rag.models import Evidence, MedicalQuery, RetrievalHit
from app import server
from app.config import AgentConfig, RouterConfig


class _Classifier(MockLLM):
    def __init__(self) -> None:
        super().__init__()
        self.route = "retrieval"
        self.broken = False

    def chat(self, messages, tools=None) -> LLMResponse:
        if self.broken:
            raise RuntimeError("Offline classifier failure")
        original = next(item["content"] for item in reversed(messages) if item["role"] == "user")
        return LLMResponse(content=json.dumps({
            "route": self.route, "normalized": "normalized::" + original,
            "reasoning": "Offline classifier explanation", "skill_names": [],
        }), usage=Usage(1, 1))


class _AnswerModel(MockLLM):
    def __init__(self, runtime: SimpleNamespace) -> None:
        super().__init__()
        self.runtime = runtime
        self.calls = 0

    def chat(self, messages, tools=None) -> LLMResponse:
        self.calls += 1
        self.runtime.messages.append([dict(item) for item in messages])
        if self.runtime.escalate and not tools:
            return LLMResponse(content="NEEDS_TOOLS", usage=Usage(1, 1))
        if self.runtime.tool_query and self.calls == 1:
            return LLMResponse(tool_calls=[ToolCall(
                "offline-search", "medical_evidence_search", {"query": self.runtime.tool_query},
            )], usage=Usage(1, 1))
        return LLMResponse(content="Offline trace test answer.", usage=Usage(1, 1))


class _OrderedRetriever:
    name = "bm25"

    def __init__(self, chunk_ids: List[str]) -> None:
        self.chunk_ids = chunk_ids
        self.queries: List[str] = []
        self.broken = False
        self.empty = False

    def search(self, query: MedicalQuery, limit: int = 20) -> List[RetrievalHit]:
        self.queries.append(query.original)
        if self.broken:
            raise RuntimeError("Offline retriever failure")
        return [] if self.empty else [
            RetrievalHit(chunk_id, 10.0 - index, index + 1, self.name)
            for index, chunk_id in enumerate(self.chunk_ids[:limit])
        ]


class _ReverseReranker:
    def rerank(self, query: MedicalQuery, evidence: List[Evidence]) -> List[Evidence]:
        return [replace(item, rerank_score=10.0 - index) for index, item in enumerate(reversed(evidence))]


@pytest.fixture
def trace_server(monkeypatch):
    repository = InMemoryRAGRepository()
    ingestion = RAGIngestionService(repository, MedicalParentChildChunker(), [])
    documents = [ingestion.ingest_text(
        logical_id="offline/" + str(index), title="Offline source " + str(index),
        content="# Offline fixture\nSynthetic passage marker " + str(index) + ". Not medical advice.",
        publisher="Offline test fixture", source_url="https://example.test/source/" + str(index),
    ).document for index in range(3)]
    retriever = _OrderedRetriever([item.id for item in repository.active_chunks() if item.chunk_type == "child"])
    pipeline = RAGPipeline(repository, retriever, None, reranker=_ReverseReranker(), config=RAGConfig(evidence_limit=2))
    runtime = SimpleNamespace(
        router=_Classifier(), pipeline=pipeline, retriever=retriever, repository=repository,
        documents=documents, messages=[], escalate=False, tool_query=None,
    )
    monkeypatch.setattr(server, "CONFIG", replace(AgentConfig(), router=RouterConfig(enabled=True, use_rewrite=True)))
    monkeypatch.setattr(server, "REGISTRY", ToolRegistry([server.calculator, server.datetime_now]))
    monkeypatch.setattr(server, "RAG_PIPELINE", pipeline)
    for name in ("SKILL_REPOSITORY", "MEMORY_MANAGER", "JOB_RUNNER", "GATEWAY"):
        monkeypatch.setattr(server, name, None)
    monkeypatch.setattr(server, "SESSION_STORE", InMemorySessionStore())
    monkeypatch.setattr(server, "_build_fast_llm", lambda: runtime.router)
    monkeypatch.setattr(server, "_build_llm", lambda: _AnswerModel(runtime))
    monkeypatch.setattr(server, "_build_worker_llm", MockLLM)
    return runtime


async def _stream(task: str, conversation_id: Optional[str] = None) -> List[Tuple[str, Dict[str, Any]]]:
    response = await server.stream(task, conversation_id=conversation_id)
    rendered = "".join([chunk async for chunk in response.body_iterator])
    return [(frame.splitlines()[0][7:], json.loads(frame.split("data: ", 1)[1]))
            for frame in rendered.split("\n\n") if frame.startswith("event: ")]


def _events(events: List[Tuple[str, Dict[str, Any]]], name: str) -> List[Dict[str, Any]]:
    return [data for event, data in events if event == name]


@pytest.mark.parametrize("route", ["direct", "retrieval", "react"])
def test_stream_reports_actual_route_before_start(trace_server, route):
    trace_server.router.route = route
    events = asyncio.run(_stream("original question"))
    routing = _events(events, "routing")
    assert len(routing) == 1
    assert events.index(("routing", routing[0])) < next(i for i, item in enumerate(events) if item[0] == "start")
    assert routing[0]["route"] == route
    assert routing[0]["original_task"] == "original question"
    assert routing[0]["normalized_task"] == "normalized::original question"
    assert routing[0]["rewritten"] is True
    assert routing[0]["needs_retrieval"] is (route == "retrieval")
    assert routing[0]["phase"] == "planned"
    assert routing[0]["reasoning"] == "Offline classifier explanation"
    assert routing[0]["router_enabled"] is True
    assert _events(events, "done")[0]["success"] is True
    assert bool(_events(events, "rag_result")) is (route == "retrieval")


@pytest.mark.parametrize("streaming", [False, True])
def test_normalized_question_is_used_by_both_model_and_initial_retrieval(trace_server, streaming):
    if streaming:
        events = asyncio.run(_stream("original question"))
        traces = _events(events, "rag_result")
    else:
        result = asyncio.run(server.run(server.RunRequest(task="original question")))
        assert result.success
        assert result.routing["normalized_task"] == "normalized::original question"
        traces = result.rag_results
    assert trace_server.retriever.queries == ["normalized::original question"]
    assert traces[0]["query"] == "normalized::original question"
    current_user = [item for item in trace_server.messages[0] if item["role"] == "user"][-1]
    assert current_user["content"] == "normalized::original question"


def test_initial_trace_distinguishes_candidates_from_final_evidence_and_document_ids(trace_server):
    events = asyncio.run(_stream("original question"))
    trace = _events(events, "rag_result")[0]
    assert trace["origin"] == "initial"
    assert trace["candidate_count"] == 3
    assert trace["evidence_count"] == 2
    assert [row["chunk_id"] for row in trace["candidates"]] == trace_server.retriever.chunk_ids
    assert [row["chunk_id"] for row in trace["evidence"]] == list(reversed(trace_server.retriever.chunk_ids))[:2]
    for row in trace["evidence"] + trace["candidates"]:
        child = trace_server.repository.get_chunk(row["chunk_id"])
        assert row["document_id"] == child.document_id
        assert row["parent_chunk_id"] == child.parent_chunk_id
        assert row["parent_chunk_id"] != row["document_id"]
        assert row["text"] == child.text
        assert row["source_url"].startswith("https://example.test/")
    names = [name for name, _ in events]
    assert names.index("start") < names.index("rag_result") < names.index("think_start")
    prompt = json.dumps(trace_server.messages[0])
    assert trace["retrieval_id"] not in prompt
    candidate_only = trace["candidates"][0]["text"]
    assert candidate_only not in prompt


def test_react_tool_search_emits_only_its_own_trace(trace_server):
    trace_server.router.route = "react"
    trace_server.tool_query = "specific follow-up query"
    events = asyncio.run(_stream("use a tool"))
    traces = _events(events, "rag_result")
    assert len(traces) == 1
    assert traces[0]["origin"] == "tool"
    assert traces[0]["query"] == "specific follow-up query"
    names = [name for name, _ in events]
    assert names.index("tool_call") < names.index("rag_result") < names.index("answer")


@pytest.mark.parametrize("streaming", [False, True])
def test_direct_escalation_is_visible_without_publishing_the_sentinel(trace_server, streaming):
    trace_server.router.route = "direct"
    trace_server.escalate = True
    if streaming:
        events = asyncio.run(_stream("needs tools"))
        routing = _events(events, "routing")
        assert [item["phase"] for item in routing] == ["planned", "escalated"]
        assert routing[-1]["execution_route"] == "react"
        assert routing[-1]["classified_route"] == "direct"
        assert "NEEDS_TOOLS" not in json.dumps(_events(events, "answer"))
    else:
        result = asyncio.run(server.run(server.RunRequest(task="needs tools")))
        assert result.routing["phase"] == "escalated"
        assert result.routing["execution_route"] == "react"
        assert result.answer == "Offline trace test answer."


@pytest.mark.parametrize("enabled", [False, True])
def test_disabled_or_failed_router_reports_fallback_and_matches_retrieval_behavior(monkeypatch, trace_server, enabled):
    trace_server.router.broken = True
    monkeypatch.setattr(server, "CONFIG", replace(server.CONFIG, router=RouterConfig(enabled=enabled)))
    events = asyncio.run(_stream("unchanged question"))
    routing = _events(events, "routing")[0]
    assert routing["route"] == "react"
    assert routing["router_enabled"] is enabled
    assert routing["rewritten"] is False
    assert routing["normalized_task"] == "unchanged question"
    assert routing["needs_retrieval"] is (not enabled)
    assert bool(_events(events, "rag_result")) is (not enabled)


@pytest.mark.parametrize("broken", [False, True])
def test_empty_and_failed_retrieval_remain_visible_without_claiming_evidence(trace_server, broken):
    trace_server.retriever.broken = broken
    trace_server.retriever.empty = not broken
    events = asyncio.run(_stream("unknown question"))
    trace = _events(events, "rag_result")[0]
    assert trace["status"] == ("retrieval_failed" if broken else "insufficient")
    assert trace["evidence_count"] == trace["candidate_count"] == 0
    assert trace["evidence"] == trace["candidates"] == []
    assert trace["missing_information"]
    assert trace["degraded_components"] == (["bm25"] if broken else [])


def test_concurrent_streams_keep_retrieval_diagnostics_request_scoped(trace_server):
    async def collect():
        return await asyncio.gather(_stream("question alpha", "alpha"), _stream("question beta", "beta"))

    first, second = asyncio.run(collect())
    first_trace, second_trace = _events(first, "rag_result"), _events(second, "rag_result")
    assert len(first_trace) == len(second_trace) == 1
    assert first_trace[0]["query"] == "normalized::question alpha"
    assert second_trace[0]["query"] == "normalized::question beta"
    assert first_trace[0]["retrieval_id"] != second_trace[0]["retrieval_id"]


def test_post_response_adds_diagnostics_without_changing_existing_answer_fields(trace_server):
    result = asyncio.run(server.run(server.RunRequest(task="question")))
    assert result.success
    assert result.answer == "Offline trace test answer."
    assert result.steps >= 1
    assert result.tokens > 0
    assert result.subagents == []
    assert result.routing["route"] == "retrieval"
    assert len(result.rag_results) == 1
    assert result.rag_trace_truncated is False


def test_disabled_direct_fast_path_reports_classification_separately_from_execution(monkeypatch, trace_server):
    trace_server.router.route = "direct"
    monkeypatch.setattr(server, "CONFIG", replace(server.CONFIG, router=RouterConfig(enabled=True, act_on_direct=False)))
    events = asyncio.run(_stream("question"))
    routing = _events(events, "routing")[0]
    assert routing["classified_route"] == "direct"
    assert routing["route"] == "direct"
    assert routing["execution_route"] == "react"
    assert routing["phase"] == "planned"
    assert _events(events, "start")[0]["tools"]
    assert _events(events, "rag_result") == []


@pytest.mark.parametrize("streaming", [False, True])
def test_disabled_rewrite_preserves_the_actual_question_in_diagnostics(monkeypatch, trace_server, streaming):
    monkeypatch.setattr(server, "CONFIG", replace(server.CONFIG, router=RouterConfig(enabled=True, use_rewrite=False)))
    if streaming:
        routing = _events(asyncio.run(_stream("original question")), "routing")[0]
    else:
        routing = asyncio.run(server.run(server.RunRequest(task="original question"))).routing
    assert routing["normalized_task"] == "original question"
    assert routing["rewritten"] is False
    assert trace_server.retriever.queries == ["original question"]


@pytest.mark.parametrize("streaming", [False, True])
def test_worker_diagnostics_are_in_final_ui_snapshot_but_not_leader_tool_observations(monkeypatch, trace_server, streaming):
    trace_server.router.route = "react"
    leader_messages = []

    class _DelegatingModel(MockLLM):
        def chat(self, messages, tools=None) -> LLMResponse:
            leader_messages.append([dict(item) for item in messages])
            observations = [item for item in messages if item["role"] == "tool"]
            if not observations:
                return LLMResponse(tool_calls=[ToolCall("spawn", "spawn_subagent", {
                    "role": "researcher", "task": "Inspect the offline corpus.",
                })], usage=Usage(1, 1))
            if not any(item.get("name") == "wait_subagents" for item in observations):
                dispatched = next(json.loads(item["content"]) for item in observations if item.get("name") == "spawn_subagent")
                return LLMResponse(tool_calls=[ToolCall("wait", "wait_subagents", {
                    "task_ids": [dispatched["task_id"]], "timeout_seconds": 2.0,
                })], usage=Usage(1, 1))
            return LLMResponse(content="Offline delegated answer.", usage=Usage(1, 1))

    worker_runtime = SimpleNamespace(messages=[], escalate=False, tool_query="worker-only query")
    monkeypatch.setattr(server, "_build_llm", _DelegatingModel)
    monkeypatch.setattr(server, "_build_worker_llm", lambda: _AnswerModel(worker_runtime))
    if streaming:
        events = asyncio.run(_stream("delegate the lookup"))
        assert _events(events, "rag_result") == [], "worker traces must not leak into the Leader's event stream"
        worker = _events(events, "done")[0]["subagents"][0]
    else:
        result = asyncio.run(server.run(server.RunRequest(task="delegate the lookup")))
        assert result.rag_results == []
        worker = result.subagents[0]
    assert worker["success"] is True
    assert len(worker["rag_results"]) == 1
    assert worker["rag_results"][0]["query"] == "worker-only query"
    assert worker["rag_results"][0]["agent_name"] == "researcher"
    assert worker["rag_results"][0]["origin"] == "tool"
    assert worker["rag_trace_truncated"] is False
    for messages in leader_messages:
        for item in messages:
            if item["role"] == "tool":
                assert '"rag_results"' not in item["content"]
                assert '"rag_trace_truncated"' not in item["content"]


def test_checkpoint_resume_preserves_trace_snapshot_without_retrieving_or_emitting_it_again(trace_server):
    from agent import ReActAgent
    from agent.rag import RAGContextProvider
    from agent.trigger.events import RAG_COMPLETED, RUN_COMPLETED
    from agent.trigger.retrieval_trace import drain_retrieval_events

    agent = ReActAgent(
        llm=_AnswerModel(trace_server), tools=ToolRegistry(),
        context_providers=[RAGContextProvider(trace_server.pipeline)],
    )
    context = agent._loop._prepare_context("checkpoint question", None)
    emitted = list(drain_retrieval_events(context))
    assert len(emitted) == 1

    async def resume():
        return [event async for event in agent.aiter_run("checkpoint question", resume_from=context.checkpoint())]

    events = asyncio.run(resume())
    assert not any(event.kind == RAG_COMPLETED for event in events)
    result = next(event.data["result"] for event in events if event.kind == RUN_COMPLETED)
    assert len(result.rag_results) == 1
    assert result.rag_results[0]["retrieval_id"] == emitted[0].data["retrieval_id"]
    assert trace_server.retriever.queries == ["checkpoint question"]


def test_partial_retriever_failure_preserves_real_evidence_and_marks_degradation(trace_server):
    dense = _OrderedRetriever([])
    dense.name = "dense"
    dense.broken = True
    trace_server.pipeline.dense = dense
    trace = _events(asyncio.run(_stream("question")), "rag_result")[0]
    assert trace["status"] == "sufficient"
    assert trace["degraded_components"] == ["dense"]
    assert trace["candidate_count"] == 3
    assert trace["evidence_count"] == 2
    assert len(trace["evidence"]) == 2


def test_skill_forced_react_keeps_the_original_classification_visible(monkeypatch, trace_server):
    from agent.skills import InMemorySkillRepository, Skill

    trace_server.router.route = "direct"
    monkeypatch.setattr(server, "SKILL_REPOSITORY", InMemorySkillRepository([
        Skill("trace-guide", "Offline trace workflow", "Use the offline test workflow.", "v1"),
    ]))
    events = asyncio.run(_stream("Use $trace-guide to answer."))
    routing = _events(events, "routing")[0]
    assert routing["classified_route"] == "direct"
    assert routing["route"] == routing["execution_route"] == "react"
    assert routing["skill_names"] == ["trace-guide"]
    assert routing["needs_retrieval"] is False
