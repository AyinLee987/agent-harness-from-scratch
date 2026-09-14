"""Server-level checks for the ENABLE_LONG_TERM_MEMORY wiring.

Fully offline (MockLLM for chat, MockLLM's deterministic hash embedding for
the vector index) -- no API keys needed, matching the rest of the RAG/
memory-manager test suite's philosophy. ``_start_memory()`` itself (env
vars -> a real OpenAICompatibleEmbeddingProvider) is exercised manually
against a live provider; here MEMORY_MANAGER is installed directly so the
wiring around it -- tool registration, memory_manager/namespace/subject_id
threading into ReActAgent, and end-to-end persistence through /api/run --
is what's under test.
"""

from __future__ import annotations

import asyncio
import json
from datetime import timedelta

from app import server
from agent import (
    DefaultMemoryPolicy,
    ExplicitRequestMemoryExtractor,
    LLMResponse,
    MemoryManager,
    MemoryStatus,
    MockLLM,
    Usage,
)
from agent.memory import LLMEmbeddingProvider
from agent.memory.dictionary import SemanticDictionary
from agent.memory.models import MemoryCandidate, MemoryKind, utc_now


def _install_memory_manager() -> MemoryManager:
    """Install the legacy extractor without automatic consolidation."""
    manager = MemoryManager(
        LLMEmbeddingProvider(MockLLM(), model_id="test:hash"),
        extractor=ExplicitRequestMemoryExtractor(),
        policy=DefaultMemoryPolicy(),
    )
    server.MEMORY_MANAGER = manager
    return manager


def test_memory_search_tool_is_absent_when_memory_is_disabled():
    assert server.MEMORY_MANAGER is None  # nothing in this test enabled it
    orchestrator, leader = server._build_leader_runtime()
    try:
        assert "memory_search" not in leader.tools.names()
        assert "memory_dictionary_search" not in leader.tools.names()
        assert leader.memory_manager is None
    finally:
        orchestrator.close()


def test_memory_search_tool_and_hook_are_wired_when_manager_is_set():
    _install_memory_manager()
    try:
        orchestrator, leader = server._build_leader_runtime()
        try:
            assert "memory_search" in leader.tools.names()
            assert "memory_details" in leader.tools.names()
            assert "memory_dictionary_search" not in leader.tools.names()
            assert leader.memory_manager is server.MEMORY_MANAGER
            assert leader.memory_namespace == server.MEMORY_NAMESPACE
            assert leader.memory_subject_id == server.MEMORY_SUBJECT_ID
        finally:
            orchestrator.close()
    finally:
        server.MEMORY_MANAGER = None


def test_dictionary_tool_is_scoped_and_available_to_leader_and_generalist(monkeypatch):
    embeddings = LLMEmbeddingProvider(MockLLM(), model_id="test:hash")
    dictionary = SemanticDictionary(embeddings)
    description = "The user's current city of residence."
    for namespace, subject_id, fact_key in (
        (server.MEMORY_NAMESPACE, "account-a", "home.city"),
        (server.MEMORY_NAMESPACE, "account-b", "private.city"),
        ("other-namespace", "account-a", "other.city"),
    ):
        dictionary.register(
            fact_key=fact_key, description=description, namespace=namespace,
            subject_id=subject_id, kind=MemoryKind.USER_FACT,
        )
    manager = MemoryManager(embeddings, semantic_dictionary=dictionary)
    monkeypatch.setattr(server, "MEMORY_MANAGER", manager)
    monkeypatch.setattr(server, "memory_subject", lambda _: "account-a")
    monkeypatch.setattr(server, "JOB_RUNNER", None)
    runtime, leader = server._build_leader_runtime(attach_rag=False)
    try:
        # The Worker factory must retain the account that created this runtime.
        monkeypatch.setattr(server, "memory_subject", lambda _: "account-b")
        worker = runtime.registry.create("generalist")
        spec = runtime.registry.get("generalist")
        assert "memory_dictionary_search" in spec.tool_names
        assert "memory_dictionary_search" in spec.capability_tools["memory_recall"]
        control_tools = {item.name for item in runtime.leader_tools()}
        assert set(worker.tools.names()) == set(leader.tools.names()) - control_tools
        worker.tool_execution.validate_registry(worker.tools)
        for agent in (leader, worker):
            result = json.loads(agent.tools.get("memory_dictionary_search").run(query=description))
            assert [entry["fact_key"] for entry in result["entries"]] == ["home.city"]
    finally:
        runtime.close()
        dictionary.close()


def test_legacy_explicit_requests_persist_and_conflicting_facts_coexist(monkeypatch):
    """Two separate /api/run calls (two 'conversations', no conversation_id
    shared between them) -- 'remember I like coffee' then 'remember I don't
    like coffee'. Both must land as separate ACTIVE records: there is no
    automatic conflict resolution in legacy mode (agent/memory/policy.py never
    supersedes on a plain 'remember ...' -- only MemoryManager.supersede()
    does, and nothing calls it here), so a contradiction is stored, not
    silently merged or overwritten.
    """
    manager = _install_memory_manager()
    try:
        class NotingLLM(MockLLM):
            def chat(self, messages, tools=None):
                return LLMResponse(content="Noted.", usage=Usage(1, 1))

        monkeypatch.setattr(server, "_build_llm", NotingLLM)

        asyncio.run(server.run(server.RunRequest(task="请记住我喜欢咖啡")))
        asyncio.run(server.run(server.RunRequest(task="请记住我不喜欢咖啡")))

        records = manager.repository.list_records(
            namespace=server.MEMORY_NAMESPACE,
            subject_id=server.MEMORY_SUBJECT_ID,
            status=MemoryStatus.ACTIVE,
        )
        assert {r.content for r in records} == {"我喜欢咖啡", "我不喜欢咖啡"}
        assert len(records) == 2  # not deduplicated, not superseded
    finally:
        server.MEMORY_MANAGER = None


def test_ordinary_conversation_does_not_write_memory(monkeypatch):
    """The extractor only fires on an explicit '记住/remember' message --
    an ordinary statement of preference must not silently get persisted."""
    manager = _install_memory_manager()
    try:
        class ChattyLLM(MockLLM):
            def chat(self, messages, tools=None):
                return LLMResponse(content="Got it.", usage=Usage(1, 1))

        monkeypatch.setattr(server, "_build_llm", ChattyLLM)
        asyncio.run(server.run(server.RunRequest(task="我喜欢咖啡")))

        records = manager.repository.list_records(
            namespace=server.MEMORY_NAMESPACE, subject_id=server.MEMORY_SUBJECT_ID,
        )
        assert records == []
    finally:
        server.MEMORY_MANAGER = None


def test_api_memory_endpoint_404s_when_disabled():
    import pytest
    from fastapi import HTTPException

    assert server.MEMORY_MANAGER is None
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(server.list_memory())
    assert exc_info.value.status_code == 404


def test_api_memory_endpoint_lists_active_records(monkeypatch):
    manager = _install_memory_manager()
    try:
        class NotingLLM(MockLLM):
            def chat(self, messages, tools=None):
                return LLMResponse(content="Noted.", usage=Usage(1, 1))

        monkeypatch.setattr(server, "_build_llm", NotingLLM)
        asyncio.run(server.run(server.RunRequest(task="请记住我喜欢咖啡")))

        body = asyncio.run(server.list_memory())
        assert body["namespace"] == server.MEMORY_NAMESPACE
        assert body["subject_id"] == server.MEMORY_SUBJECT_ID
        assert [r["content"] for r in body["records"]] == ["我喜欢咖啡"]
    finally:
        server.MEMORY_MANAGER = None


def test_api_memory_does_not_label_expired_rows_as_current():
    manager = _install_memory_manager()
    try:
        manager.store_candidate(MemoryCandidate(
            content="Temporary preference", kind=MemoryKind.USER_FACT,
            namespace=server.MEMORY_NAMESPACE, subject_id=server.MEMORY_SUBJECT_ID,
            source_type="user_message", explicit_user_request=True,
            expires_at=utc_now() - timedelta(days=1),
        ))
        assert asyncio.run(server.list_memory())["records"] == []
    finally:
        server.MEMORY_MANAGER = None
