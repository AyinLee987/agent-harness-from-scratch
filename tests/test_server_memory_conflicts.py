"""Offline API checks for scoped memory review and startup selection."""

from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest
from fastapi import HTTPException

from agent import ExplicitRequestMemoryExtractor, LLMResponse, MemoryManager, MockLLM, Usage
from agent.memory import LLMEmbeddingProvider
from agent.memory.dictionary import SQLiteSemanticDictionaryStore
from agent.memory.models import (
    MemoryAction, MemoryCandidate, MemoryKind, MemoryProposal,
    MemoryProposalStatus, MemoryStatus, Sensitivity,
)
from agent.memory.repository import SQLiteMemoryRepository
from app import server
from app import storage


def candidate(content: str, **kwargs) -> MemoryCandidate:
    values = {
        "content": content, "kind": MemoryKind.USER_FACT,
        "namespace": server.MEMORY_NAMESPACE, "subject_id": server.MEMORY_SUBJECT_ID,
        "source_type": "user_message", "source_ref": "user:current-turn",
        "explicit_user_request": True,
    }
    values.update(kwargs)
    return MemoryCandidate(**values)


@pytest.fixture
def manager(monkeypatch) -> MemoryManager:
    memory = MemoryManager(LLMEmbeddingProvider(MockLLM(), model_id="test:hash"))
    monkeypatch.setattr(server, "MEMORY_MANAGER", memory)
    return memory


def proposal_for(manager: MemoryManager, *, subject_id=None):
    old = manager.store_candidate(candidate("I prefer coffee", fact_key="preference.drink", fact_value="coffee"))
    proposed = candidate("I prefer tea", fact_key="preference.drink", fact_value="tea", **({"subject_id": subject_id} if subject_id else {}))
    proposal = MemoryProposal(
        id="proposal0001", candidate=proposed, action=MemoryAction.CONFLICT,
        reason="The same preference has incompatible values.",
        related_record_ids=[old.id], expected_versions={old.id: old.version},
    )
    manager.repository.save_proposal(proposal)
    return old, proposal


def test_memory_lists_scoped_records_summary_and_conflict_evidence(manager):
    old, proposal = proposal_for(manager)
    manager.store_candidate(candidate("Other user's fact", subject_id="other-user"))
    saved = asyncio.run(server.list_memory())
    assert [record["id"] for record in saved["records"]] == [old.id]
    assert "coffee" in saved["summary"]
    assert "Other user's fact" not in saved["summary"]
    body = asyncio.run(server.list_memory_conflicts())
    conflict = body["conflicts"][0]
    assert conflict["id"] == proposal.id
    assert conflict["candidate"]["content"] == "I prefer tea"
    assert conflict["existing_records"][0]["content"] == "I prefer coffee"
    assert conflict["expected_versions"] == {old.id: old.version}
    assert conflict["candidate"]["source_ref"] == "user:current-turn"


def test_conflict_resolution_replaces_reviewed_memory_and_rejects_replay(manager):
    old, proposal = proposal_for(manager)
    req = server.MemoryConflictRequest(resolution="use_candidate")
    result = asyncio.run(server.resolve_memory_conflict(proposal.id, req))
    assert result["record"]["content"] == "I prefer tea"
    assert manager.repository.get(old.id).status == MemoryStatus.SUPERSEDED
    assert asyncio.run(server.list_memory_conflicts())["conflicts"] == []
    with pytest.raises(HTTPException) as exc:
        asyncio.run(server.resolve_memory_conflict(proposal.id, req))
    assert exc.value.status_code == 409


@pytest.mark.parametrize("selected", [None, [], ["chosenrecord"]])
def test_conflict_api_only_forwards_explicit_replacement_targets(manager, monkeypatch, selected):
    _, proposal = proposal_for(manager)
    calls = []

    def resolve(proposal_id, **kwargs):
        calls.append((proposal_id, kwargs))
        return None

    monkeypatch.setattr(manager, "resolve_conflict", resolve)
    req = server.MemoryConflictRequest(resolution="use_candidate", replace_record_ids=selected)
    asyncio.run(server.resolve_memory_conflict(proposal.id, req))
    expected = {"resolution": "use_candidate"}
    if selected is not None:
        expected["replace_record_ids"] = selected
    assert calls == [(proposal.id, expected)]


def test_keep_existing_rejects_proposal_without_replacing_memory(manager):
    old, proposal = proposal_for(manager)
    result = asyncio.run(server.resolve_memory_conflict(
        proposal.id, server.MemoryConflictRequest(resolution="keep_existing"),
    ))
    assert result["record"] is None
    assert manager.repository.get(old.id).status == MemoryStatus.ACTIVE
    assert manager.repository.get_proposal(proposal.id).status == MemoryProposalStatus.REJECTED


def test_stale_conflict_is_a_409_and_preserves_current_memory(manager):
    old, proposal = proposal_for(manager)
    old.version += 1
    old.content = "A newer preference"
    manager.repository.update(old)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(server.resolve_memory_conflict(
            proposal.id, server.MemoryConflictRequest(resolution="use_candidate"),
        ))
    assert exc.value.status_code == 409
    assert manager.repository.get(old.id).content == "A newer preference"
    assert manager.repository.get(old.id).status == MemoryStatus.ACTIVE


def test_missing_and_other_user_conflicts_are_404_and_not_listed(manager):
    old, proposal = proposal_for(manager, subject_id="other-user")
    assert asyncio.run(server.list_memory_conflicts())["conflicts"] == []
    for proposal_id in ("missing", proposal.id):
        with pytest.raises(HTTPException) as exc:
            asyncio.run(server.resolve_memory_conflict(
                proposal_id, server.MemoryConflictRequest(resolution="use_candidate"),
            ))
        assert exc.value.status_code == 404
    assert manager.repository.get(old.id).status == MemoryStatus.ACTIVE


def test_permission_requests_are_scoped_process_local_and_can_be_decided(manager):
    allowed = candidate("Health detail to save", sensitivity=Sensitivity.HEALTH)
    rejected = candidate("Health detail to reject", sensitivity=Sensitivity.HEALTH)
    foreign = candidate("Other user's health detail", sensitivity=Sensitivity.HEALTH, subject_id="other-user")
    for item in (allowed, rejected, foreign):
        assert manager.store_candidate(item) is None
    pending = asyncio.run(server.list_pending_memory())
    assert pending["durable"] is False
    assert {item["id"] for item in pending["candidates"]} == {allowed.id, rejected.id}
    assert asyncio.run(server.confirm_pending_memory(allowed.id))["record"]["content"] == allowed.content
    assert asyncio.run(server.reject_pending_memory(rejected.id))["confirmed"] is False
    with pytest.raises(HTTPException) as exc:
        asyncio.run(server.confirm_pending_memory(foreign.id))
    assert exc.value.status_code == 404
    assert [item.id for item in manager.pending_candidates()] == [foreign.id]


def test_conflict_review_survives_sqlite_reopen(tmp_path, monkeypatch):
    db = tmp_path / "memory.sqlite"
    embeddings = LLMEmbeddingProvider(MockLLM(), model_id="test:hash")
    repository = SQLiteMemoryRepository(str(db))
    first = MemoryManager(embeddings, repository=repository)
    old, proposal = proposal_for(first)
    repository.close()
    reopened = SQLiteMemoryRepository(str(db))
    try:
        memory = MemoryManager(embeddings, repository=reopened)
        memory.rebuild_index()
        monkeypatch.setattr(server, "MEMORY_MANAGER", memory)
        body = asyncio.run(server.list_memory_conflicts())
        assert body["conflicts"][0]["id"] == proposal.id
        result = asyncio.run(server.resolve_memory_conflict(
            proposal.id, server.MemoryConflictRequest(resolution="use_candidate"),
        ))
        assert result["record"]["content"] == "I prefer tea"
        assert reopened.get(old.id).status == MemoryStatus.SUPERSEDED
    finally:
        reopened.close()


@pytest.mark.parametrize("mode,implicit", [(None, "0"), ("consolidated", "0"), ("consolidated", "1"), ("legacy", "0")])
def test_start_memory_selects_pipeline_without_network(monkeypatch, tmp_path, mode, implicit):
    from agent.memory.extraction import LLMMemoryExtractor
    from agent.memory.consolidation import ConservativeMemoryConsolidator, LLMMemoryConsolidator

    monkeypatch.setenv("ENABLE_LONG_TERM_MEMORY", "1")
    if mode is None:
        monkeypatch.delenv("MEMORY_PIPELINE", raising=False)
    else:
        monkeypatch.setenv("MEMORY_PIPELINE", mode)
    monkeypatch.setenv("MEMORY_EXTRACT_IMPLICIT", implicit)
    monkeypatch.setenv("MEMORY_EMBEDDING_MODEL", "test:hash")
    monkeypatch.setenv("MEMORY_DB_PATH", str(tmp_path / "memory.sqlite"))
    monkeypatch.setenv("MEMORY_DICTIONARY_DB_PATH", str(tmp_path / "dictionary.sqlite"))
    monkeypatch.setattr(server, "OpenAICompatibleEmbeddingProvider", lambda **kwargs: LLMEmbeddingProvider(MockLLM(), model_id="test:hash"))
    monkeypatch.setattr(server, "_build_fast_llm", MockLLM)
    monkeypatch.setattr(server, "MEMORY_MANAGER", None)
    interrupted = candidate("An approved fact awaiting consolidation")
    repository = SQLiteMemoryRepository(str(tmp_path / "memory.sqlite"))
    repository.save_proposal(MemoryProposal(
        id=interrupted.id, candidate=interrupted, action=MemoryAction.ADD,
        reason="Interrupted after extraction.", status=MemoryProposalStatus.EXTRACTED,
    ))
    repository.close()
    server._start_memory()
    try:
        memory = server.MEMORY_MANAGER
        if mode == "legacy":
            assert isinstance(memory.extractor, ExplicitRequestMemoryExtractor)
            assert isinstance(memory.consolidator, ConservativeMemoryConsolidator)
            assert memory.semantic_dictionary is None
            assert not (tmp_path / "dictionary.sqlite").exists()
        else:
            assert isinstance(memory.extractor, LLMMemoryExtractor)
            assert memory.extractor.explicit_only is (implicit == "0")
            assert isinstance(memory.consolidator, LLMMemoryConsolidator)
            assert isinstance(memory.semantic_dictionary.store, SQLiteSemanticDictionaryStore)
            assert memory.extractor.semantic_dictionary is memory.semantic_dictionary
            assert memory.semantic_dictionary.embedding_provider is memory.embedding_provider
            assert memory.semantic_dictionary.definition_store is memory.repository
            assert memory.semantic_dictionary.include_common_definitions
            birth = memory.semantic_dictionary.get(
                namespace=server.MEMORY_NAMESPACE, subject_id=server.MEMORY_SUBJECT_ID,
                kind=MemoryKind.USER_FACT, fact_key="location.birth_city",
            )
            assert birth is not None
            assert (tmp_path / "dictionary.sqlite").exists()
        assert memory.repository.get_proposal(interrupted.id).status == MemoryProposalStatus.APPLIED
        assert [r.content for r in memory.repository.list_records(status=MemoryStatus.ACTIVE)] == [interrupted.content]
    finally:
        if server.MEMORY_MANAGER.semantic_dictionary is not None:
            server.MEMORY_MANAGER.semantic_dictionary.close()
        server.MEMORY_MANAGER.repository.close()


def _configure_dictionary_startup(monkeypatch, tmp_path):
    monkeypatch.setenv("ENABLE_LONG_TERM_MEMORY", "1")
    monkeypatch.setenv("MEMORY_PIPELINE", "consolidated")
    monkeypatch.setenv("MEMORY_EXTRACT_IMPLICIT", "0")
    monkeypatch.setenv("MEMORY_EMBEDDING_MODEL", "test:hash")
    monkeypatch.setenv("MEMORY_DB_PATH", str(tmp_path / "memory.sqlite"))
    monkeypatch.setenv("MEMORY_DICTIONARY_DB_PATH", str(tmp_path / "dictionary.sqlite"))
    monkeypatch.setattr(server, "OpenAICompatibleEmbeddingProvider", lambda **kwargs: LLMEmbeddingProvider(MockLLM(), model_id="test:hash"))
    monkeypatch.setattr(server, "_build_fast_llm", MockLLM)
    monkeypatch.setattr(server, "MEMORY_MANAGER", None)


def test_start_memory_reopens_the_configured_dictionary(monkeypatch, tmp_path):
    _configure_dictionary_startup(monkeypatch, tmp_path)
    server._start_memory()
    first = server.MEMORY_MANAGER
    try:
        first.semantic_dictionary.register(
            fact_key="home.city", description="The user's current city of residence.",
            namespace=server.MEMORY_NAMESPACE, subject_id=server.MEMORY_SUBJECT_ID,
            kind=MemoryKind.USER_FACT,
        )
    finally:
        first.semantic_dictionary.close()
        first.repository.close()
    server.MEMORY_MANAGER = None
    server._start_memory()
    reopened = server.MEMORY_MANAGER
    try:
        assert reopened.semantic_dictionary is not first.semantic_dictionary
        entry = reopened.semantic_dictionary.get(
            fact_key="home.city", namespace=server.MEMORY_NAMESPACE,
            subject_id=server.MEMORY_SUBJECT_ID, kind=MemoryKind.USER_FACT,
        )
        assert entry.description == "The user's current city of residence."
    finally:
        reopened.semantic_dictionary.close()
        reopened.repository.close()


def test_failed_memory_startup_closes_both_durable_stores(monkeypatch, tmp_path):
    _configure_dictionary_startup(monkeypatch, tmp_path)
    closed = []

    class TrackingMemoryRepository(SQLiteMemoryRepository):
        def close(self):
            closed.append("memory")
            super().close()

    class TrackingDictionaryStore(SQLiteSemanticDictionaryStore):
        def close(self):
            closed.append("dictionary")
            super().close()

    def unavailable_model():
        raise RuntimeError("Fast model is unavailable.")

    monkeypatch.setattr(storage, "SQLiteMemoryRepository", TrackingMemoryRepository)
    monkeypatch.setattr(storage, "SQLiteSemanticDictionaryStore", TrackingDictionaryStore)
    monkeypatch.setattr(server, "_build_fast_llm", unavailable_model)
    with pytest.raises(RuntimeError, match="Fast model is unavailable"):
        server._start_memory()
    assert closed == ["dictionary", "memory"]
    assert server.MEMORY_MANAGER is None


@pytest.mark.parametrize("mode,implicit", [("typo", "0"), ("consolidated", "true"), ("legacy", "1")])
def test_invalid_memory_pipeline_fails_before_opening_resources(monkeypatch, mode, implicit):
    monkeypatch.setenv("ENABLE_LONG_TERM_MEMORY", "1")
    monkeypatch.setenv("MEMORY_PIPELINE", mode)
    monkeypatch.setenv("MEMORY_EXTRACT_IMPLICIT", implicit)
    monkeypatch.setattr(server, "MEMORY_MANAGER", None)
    with pytest.raises(RuntimeError, match="MEMORY_"):
        server._start_memory()
    assert server.MEMORY_MANAGER is None


def test_disabled_memory_review_routes_return_404(monkeypatch):
    monkeypatch.setattr(server, "MEMORY_MANAGER", None)
    for route in (server.list_memory_conflicts, server.list_pending_memory):
        with pytest.raises(HTTPException) as exc:
            asyncio.run(route())
        assert exc.value.status_code == 404


@pytest.mark.parametrize("streaming", [False, True])
def test_explicit_memory_request_cannot_bypass_memory_via_direct_route(manager, monkeypatch, streaming):
    manager.extractor = ExplicitRequestMemoryExtractor()
    events = []
    original_hook = manager.on_run_completed

    def record_once(event):
        events.append(event)
        return original_hook(event)

    class DirectRouter:
        def route(self, task):
            return server.RunPlan(
                route=server.Route.DIRECT, task="A rewritten statement without the save request",
                original_task=task, needs_retrieval=False, classified_route=server.Route.DIRECT,
            )

    class NotingLLM(MockLLM):
        def chat(self, messages, tools=None):
            return LLMResponse(content="Noted.", usage=Usage(1, 1))

    monkeypatch.setattr(manager, "on_run_completed", record_once)
    monkeypatch.setattr(server, "LLMQueryRouter", lambda *args, **kwargs: DirectRouter())
    monkeypatch.setattr(server, "_build_llm", NotingLLM)
    monkeypatch.setattr(server, "_build_fast_llm", NotingLLM)
    monkeypatch.setattr(server, "CONFIG", replace(
        server.CONFIG, router=replace(server.CONFIG.router, enabled=True, act_on_direct=True, use_rewrite=True),
    ))
    task = "Please remember that I prefer tea"
    plan = server._plan_run(task)
    assert plan.route == server.Route.REACT
    assert plan.classified_route == server.Route.DIRECT
    assert plan.task == task
    if streaming:
        async def consume():
            response = await server.stream(task)
            return "".join([chunk async for chunk in response.body_iterator])

        assert "event: done" in asyncio.run(consume())
    else:
        assert asyncio.run(server.run(server.RunRequest(task=task))).success
    assert len(events) == 1
    assert events[0].task == task
    assert [record["content"] for record in asyncio.run(server.list_memory())["records"]] == ["I prefer tea"]


def test_implicit_extraction_routes_ordinary_turns_through_memory_hook(manager, monkeypatch):
    from agent.memory.extraction import LLMMemoryExtractor

    manager.extractor = LLMMemoryExtractor(MockLLM(), explicit_only=False)
    class DirectRouter:
        def route(self, task):
            return server.RunPlan(server.Route.DIRECT, "rewritten", task, False)

    monkeypatch.setattr(server, "LLMQueryRouter", lambda *args, **kwargs: DirectRouter())
    monkeypatch.setattr(server, "_build_fast_llm", MockLLM)
    monkeypatch.setattr(server, "CONFIG", replace(server.CONFIG, router=replace(server.CONFIG.router, enabled=True)))
    plan = server._plan_run("I prefer tea")
    assert plan.route == server.Route.REACT
    assert plan.task == "I prefer tea"
