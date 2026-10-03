"""Answer sources survive transport, restart and resume without becoming model context."""

from __future__ import annotations

import asyncio
import copy
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from agent import (
    InMemoryCheckpointStore, LLMResponse, MockLLM, SessionContextProvider,
    SQLiteSessionStore, ToolCall, ToolRegistry, Usage, tool,
)
from agent.jobs.models import SuspendRun
from agent.rag import (
    BM25Retriever, InMemoryRAGRepository, MedicalParentChildChunker,
    RAGIngestionService, RAGPipeline,
)
from app import server


QUESTION = "Which protocol does instrument Atlas use?"
ANSWER = "Atlas uses the named protocol [E1]. The lookup confirms it [E2]."


class _CitingLLM(MockLLM):
    def __init__(self):
        self.calls = []

    def chat(self, messages, tools=None):
        self.calls.append(copy.deepcopy(messages))
        observations = [row for row in messages if row.get("role") == "tool"]
        if not observations:
            return LLMResponse(tool_calls=[ToolCall(
                "lookup", "medical_evidence_search", {"query": QUESTION},
            )], usage=Usage(10, 5))
        names = {row["function"]["name"] for row in tools or []}
        if "wait_for_review" in names and not any(row.get("name") == "wait_for_review" for row in observations):
            return LLMResponse(tool_calls=[ToolCall("pause", "wait_for_review", {})], usage=Usage(10, 5))
        return LLMResponse(content=ANSWER, usage=Usage(10, 5))


@pytest.fixture
def citation_server(monkeypatch, tmp_path):
    repository = InMemoryRAGRepository()
    ingestion = RAGIngestionService(repository, MedicalParentChildChunker())
    ingestion.ingest_text(
        logical_id="atlas", title="Atlas operating instructions",
        content="# Atlas\n\nInstrument Atlas uses the named protocol. Keep its purple marker attached.",
        source_url="https://example.org/atlas", publisher="Fixture publisher", version="v1",
    )
    lexical = BM25Retriever(repository)
    lexical.rebuild()
    pipeline = RAGPipeline(repository, lexical, None)
    llm = _CitingLLM()
    path = str(tmp_path / "sessions.sqlite")
    stores = [SQLiteSessionStore(path)]
    monkeypatch.setattr(server, "SESSION_STORE", stores[-1])
    monkeypatch.setattr(server, "CHECKPOINT_STORE", InMemoryCheckpointStore())
    monkeypatch.setattr(server, "RAG_PIPELINE", pipeline)
    monkeypatch.setattr(server, "REGISTRY", ToolRegistry())
    monkeypatch.setattr(server, "GATEWAY", None)
    for name in ("JOB_RUNNER", "MEMORY_MANAGER", "SKILL_REPOSITORY", "SANDBOX_MANAGER", "EXPERIENCE_SERVICE"):
        monkeypatch.setattr(server, name, None)
    monkeypatch.setattr(server, "CONFIG", replace(
        server.CONFIG, router=replace(server.CONFIG.router, enabled=False),
    ))
    monkeypatch.setattr(server, "_build_llm", lambda: llm)
    monkeypatch.setattr(server, "_build_fast_llm", MockLLM)

    def reopen():
        stores[-1].close()
        stores.append(SQLiteSessionStore(path))
        monkeypatch.setattr(server, "SESSION_STORE", stores[-1])

    try:
        yield SimpleNamespace(llm=llm, ingestion=ingestion, reopen=reopen)
    finally:
        stores[-1].close()


def _events(body):
    return [(frame.splitlines()[0][7:], json.loads(frame.split("data: ", 1)[1]))
            for frame in body.split("\n\n") if frame.startswith("event: ")]


@pytest.mark.parametrize("transport", ["json", "sse"])
def test_answer_citations_survive_restart_and_corpus_updates(citation_server, transport):
    async def execute():
        if transport == "json":
            return (await server.run(server.RunRequest(task=QUESTION, conversation_id="atlas"))).model_dump()
        response = await server.stream(QUESTION, conversation_id="atlas")
        body = "".join([part async for part in response.body_iterator])
        events = _events(body)
        assert len([row for kind, row in events if kind == "rag_result"]) == 2
        return next(row for kind, row in events if kind == "done")

    result = asyncio.run(execute())
    assert result["success"]
    sources = result["citations"]["sources"]
    assert [row["citation_index"] for row in sources] == [1, 2]
    assert all(row["version"] == "v1" and "purple marker" in row["text"] for row in sources)
    assert sources[0]["retrieval_id"] != sources[1]["retrieval_id"]
    assert result["citations"]["ambiguous_indices"] == []
    citation_server.ingestion.ingest_text(
        logical_id="atlas", title="Updated Atlas instructions", version="v2",
        content="# Atlas\n\nInstrument Atlas now uses an orange marker.",
    )
    citation_server.reopen()
    history = asyncio.run(server.conversation_messages("atlas"))
    answer = history["messages"][-1]
    assert answer["content"] == ANSWER
    assert answer["id"] == result["assistant_message_id"]
    assert answer["citations"] == result["citations"]
    assert "orange marker" not in json.dumps(answer["citations"])
    provider = SessionContextProvider(server.SESSION_STORE, "atlas")
    prepared = provider.prepare("A later turn")
    provider.validate_prepared("A later turn", prepared)
    assert all("citations" not in row for row in prepared)
    assert asyncio.run(server.conversation_messages("unrelated"))["messages"] == []


def test_resumed_answer_retains_evidence_collected_before_suspension(citation_server, monkeypatch):
    ready = False

    @tool
    def wait_for_review() -> str:
        """Wait for this fixture's review without contacting a service."""
        if not ready:
            raise SuspendRun(["review-job"])
        return "Review complete."

    monkeypatch.setattr(server, "REGISTRY", ToolRegistry([wait_for_review]))
    first = asyncio.run(server.run(server.RunRequest(task=QUESTION, conversation_id="resumed")))
    assert first.stop_reason == server.SUSPENDED_STOP_REASON
    assert [row["citation_index"] for row in first.citations["sources"]] == [1, 2]
    citation_server.reopen()
    ready = True
    resumed = asyncio.run(server.resume_run(first.run_id))
    assert resumed.success
    assert resumed.citations == first.citations
    history = asyncio.run(server.conversation_messages("resumed"))["messages"]
    assert history[-1]["citations"] == resumed.citations
    assert len([row for row in history if row["role"] == "assistant"]) == 1


def test_worker_sources_cannot_resolve_the_leaders_bare_citations():
    result = SimpleNamespace(
        rag_results=[], rag_trace_truncated=False,
        subagents=[SimpleNamespace(rag_results=[{"delivery": {"source_windows": [{"citation_index": 1}]}}])],
    )
    assert server._result_citations(result) == {
        "version": 1, "sources": [], "truncated": False, "ambiguous_indices": [],
    }


def test_saved_citation_snapshot_is_independent_of_its_callers_copy(citation_server):
    provider = SessionContextProvider(server.SESSION_STORE, "copy")
    snapshot = {"version": 1, "sources": [{"citation_index": 1, "text": "Original snapshot"}],
                "truncated": False, "ambiguous_indices": []}
    provider.record_turn("question", "answer [E1]", citations=snapshot)
    snapshot["sources"][0]["text"] = "Changed after saving"
    assert server.SESSION_STORE.load_messages("copy")[-1]["citations"]["sources"][0]["text"] == "Original snapshot"
