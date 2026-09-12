"""Memory decisions must preserve evidence and remain correct across restarts and races."""

from __future__ import annotations

from datetime import timedelta

import pytest

from agent.memory import (
    ConsolidationDecision,
    InMemoryMemoryRepository,
    InMemoryVectorIndex,
    MemoryAction,
    MemoryCandidate,
    MemoryEvidenceKind,
    MemoryKind,
    MemoryManager,
    MemoryProtectedError,
    MemoryProposalStatus,
    MemoryStatus,
    RunCompletedEvent,
    SQLiteMemoryRepository,
    Sensitivity,
)
from agent.memory.models import utc_now


class Embeddings:
    model_id = "test:pipeline"
    dimension = 2

    def embed_query(self, text):
        return [1.0, 1.0]

    def embed_documents(self, texts):
        return [[1.0, 1.0] for _ in texts]


def fact(value, *, days=0, key="home.city", **kwargs):
    return MemoryCandidate(
        content=f"I live in {value}.", kind=MemoryKind.USER_FACT,
        source_type="user_message", explicit_user_request=True,
        source_ref=f"user:{value}:{days}",
        fact_key=key, fact_value=value,
        evidence_kind=kwargs.pop("evidence_kind", MemoryEvidenceKind.USER_STATED),
        observed_at=utc_now() + timedelta(days=days), **kwargs,
    )


@pytest.fixture(params=["memory", "sqlite"])
def repository(request, tmp_path):
    repo = InMemoryMemoryRepository() if request.param == "memory" else SQLiteMemoryRepository(str(tmp_path / "memory.sqlite"))
    yield repo
    if request.param == "sqlite":
        repo.close()


def test_newer_user_fact_replaces_only_its_slot_and_keeps_evidence(repository):
    manager = MemoryManager(Embeddings(), repository=repository)
    old = manager.store_candidate(fact("London", days=-2))
    pet = manager.store_candidate(fact("a cat", key="pet.species"))
    new = manager.store_candidate(fact("Paris"))
    assert repository.get(old.id).status == MemoryStatus.SUPERSEDED
    assert repository.get(pet.id).status == MemoryStatus.ACTIVE
    assert new.supersedes_id == old.id
    assert new.version == old.version + 1
    assert repository.get_proposal(old.evidence_ids[0]).candidate.content == "I live in London."
    assert repository.get_proposal(new.evidence_ids[0]).candidate.content == "I live in Paris."
    assert old.id not in [hit.record.id for hit in manager.recall("home city")]


def test_duplicate_adds_sources_without_creating_another_current_fact(repository):
    manager = MemoryManager(Embeddings(), repository=repository)
    first = fact("Paris", days=-1)
    second = fact("Paris")
    old = manager.store_candidate(first)
    current = manager.store_candidate(second)
    assert current.id == old.id
    assert set(current.evidence_ids) == {first.id, second.id}
    assert current.version == old.version + 1
    assert len(repository.list_records(status=MemoryStatus.ACTIVE)) == 1
    assert manager.store_candidate(second).version == current.version


def test_weaker_evidence_stays_pending_and_read_tools_explain_the_conflict(repository):
    manager = MemoryManager(Embeddings(), repository=repository)
    old = manager.store_candidate(fact("London", days=-1))
    proposed = fact("Paris", evidence_kind=MemoryEvidenceKind.INFERRED)
    assert manager.store_candidate(proposed) is None
    assert repository.get(old.id).status == MemoryStatus.ACTIVE
    pending = manager.conflicts()
    assert [item.id for item in pending] == [proposed.id]
    assert "unresolved conflict" in manager.memory_summary()
    tool = manager.as_search_tool(namespace="default", subject_id="anonymous")
    assert "UNRESOLVED CONFLICT" in tool.run(query="city")
    details = manager.as_details_tool(namespace="default", subject_id="anonymous")
    text = details.run(record_id=old.id)
    assert "I live in Paris." in text and "source_ref" in text
    replaced = manager.resolve_conflict(proposed.id, "use_candidate")
    assert replaced.content == proposed.content
    assert manager.conflicts() == []
    with pytest.raises(MemoryProtectedError):
        manager.resolve_conflict(proposed.id, "use_candidate")


def test_conflict_and_its_evidence_survive_database_reopen(tmp_path):
    path = str(tmp_path / "durable.sqlite")
    repository = SQLiteMemoryRepository(path)
    manager = MemoryManager(Embeddings(), repository=repository)
    old = manager.store_candidate(fact("London"))
    proposed = fact("Paris", days=-1)
    assert manager.store_candidate(proposed) is None
    repository.close()
    reopened = SQLiteMemoryRepository(path)
    try:
        restarted = MemoryManager(Embeddings(), repository=reopened)
        restarted.rebuild_index()
        assert restarted.conflicts()[0].candidate.content == proposed.content
        restarted.resolve_conflict(proposed.id, "keep_existing")
        assert reopened.get(old.id).status == MemoryStatus.ACTIVE
        assert reopened.get_proposal(proposed.id).status == MemoryProposalStatus.REJECTED
    finally:
        reopened.close()


def test_stale_confirmation_does_not_replace_newer_current_memory(repository):
    manager = MemoryManager(Embeddings(), repository=repository)
    manager.store_candidate(fact("London", days=-1))
    stale = fact("Paris", days=-2)
    assert manager.store_candidate(stale) is None
    latest = manager.store_candidate(fact("Tokyo"))
    with pytest.raises(MemoryProtectedError, match="changed"):
        manager.resolve_conflict(stale.id)
    assert repository.get(latest.id).status == MemoryStatus.ACTIVE
    assert not any(record.content == stale.content for record in repository.list_records())
    manager.resolve_conflict(stale.id, "keep_existing")


def test_storage_consent_does_not_implicitly_approve_conflict_replacement(repository):
    manager = MemoryManager(Embeddings(), repository=repository)
    old = manager.store_candidate(fact("London"))
    sensitive = fact("Paris", days=-1, sensitivity=Sensitivity.HEALTH)
    assert manager.store_candidate(sensitive) is None
    assert repository.get_proposal(sensitive.id) is None
    assert manager.confirm(sensitive.id) is None
    assert manager.pending_candidates() == []
    assert manager.conflicts()[0].id == sensitive.id
    assert repository.get(old.id).status == MemoryStatus.ACTIVE


def test_confirmed_flag_cannot_bypass_policy_skip(repository):
    manager = MemoryManager(Embeddings(), repository=repository)
    candidate = fact("Paris")
    candidate.source_type = "model_output"
    assert manager.store_candidate(candidate, confirmed=True) is None
    assert repository.list_proposals() == []
    assert repository.list_records() == []


def test_compound_legacy_record_never_gets_automatically_replaced(repository):
    class OverconfidentConsolidator:
        def decide(self, candidate, existing):
            if not existing:
                return ConsolidationDecision(MemoryAction.ADD)
            return ConsolidationDecision(MemoryAction.UPDATE, [existing[0].id], "New city.")

    manager = MemoryManager(Embeddings(), repository=repository, consolidator=OverconfidentConsolidator())
    compound = MemoryCandidate(
        "I live in London and own a cat.", MemoryKind.USER_FACT,
        source_type="user_message", explicit_user_request=True,
    )
    old = manager.store_candidate(compound)
    assert manager.store_candidate(fact("Paris")) is None
    assert repository.get(old.id).content.endswith("own a cat.")
    assert repository.get(old.id).status == MemoryStatus.ACTIVE
    assert manager.conflicts()


def test_identical_content_in_different_project_scopes_is_not_deduplicated(repository):
    manager = MemoryManager(Embeddings(), repository=repository)
    first = manager.store_candidate(fact("Paris", scope="project-a"))
    second = manager.store_candidate(fact("Paris", scope="project-b"))
    assert first.id != second.id
    assert manager.conflicts() == []


def test_index_failure_does_not_undo_committed_current_fact(repository):
    class OnceBrokenIndex(InMemoryVectorIndex):
        broken = False

        def upsert(self, *args, **kwargs):
            if self.broken:
                self.broken = False
                raise RuntimeError("Index temporarily unavailable.")
            return super().upsert(*args, **kwargs)

    index = OnceBrokenIndex()
    manager = MemoryManager(Embeddings(), repository=repository, vector_index=index)
    old = manager.store_candidate(fact("London", days=-1))
    index.broken = True
    current = manager.store_candidate(fact("Paris"))
    assert repository.get(old.id).status == MemoryStatus.SUPERSEDED
    assert repository.get(current.id).status == MemoryStatus.ACTIVE
    assert [item.record.id for item in manager.recall("city")] == [current.id]


def test_approved_evidence_is_saved_before_a_failed_retrieval_and_can_resume(repository):
    manager = MemoryManager(Embeddings(), repository=repository)
    manager.store_candidate(fact("London", days=-2))

    class BrokenQuery(Embeddings):
        def embed_query(self, text):
            raise RuntimeError("Temporary embedding failure.")

    manager.embedding_provider = BrokenQuery()
    pending = fact("Paris")
    with pytest.raises(RuntimeError):
        manager.store_candidate(pending)
    assert repository.get_proposal(pending.id).status == MemoryProposalStatus.EXTRACTED
    manager.embedding_provider = Embeddings()
    resumed = manager.resume_consolidation()
    assert [item.content for item in resumed] == [pending.content]
    assert repository.get_proposal(pending.id).status == MemoryProposalStatus.APPLIED


def test_details_never_exposes_another_users_source(repository):
    manager = MemoryManager(Embeddings(), repository=repository)
    private = manager.store_candidate(fact("Paris", subject_id="other"))
    tool = manager.as_details_tool(namespace="default", subject_id="anonymous")
    assert "Paris" not in tool.run(record_id=private.id)


def test_an_embedding_failure_cannot_drop_the_rest_of_an_extracted_batch(repository):
    first, second = fact("London"), fact("tea", key="drink.preference")

    class Extractor:
        def extract(self, event):
            return [first, second]

    class BrokenDocuments(Embeddings):
        def embed_documents(self, texts):
            assert repository.get_proposal(first.id) is not None
            assert repository.get_proposal(second.id) is not None
            raise RuntimeError("Embedding is offline.")

    manager = MemoryManager(Embeddings(), repository=repository, extractor=Extractor())
    manager.embedding_provider = BrokenDocuments()
    assert manager.on_run_completed(RunCompletedEvent("run", "Remember both facts", "OK", True, "finished")) == []
    assert {item.id for item in repository.list_proposals()} == {first.id, second.id}
    assert all(item.status == MemoryProposalStatus.PENDING for item in manager.conflicts())


def test_unrelated_nearby_facts_require_explicit_whole_record_targets(repository):
    class UncertainConsolidator:
        def decide(self, candidate, existing):
            return ConsolidationDecision(MemoryAction.CONFLICT, [item.id for item in existing], "Cannot determine relation.")

    manager = MemoryManager(Embeddings(), repository=repository)
    home = manager.store_candidate(fact("London"))
    drink = manager.store_candidate(fact("tea", key="drink.preference"))
    candidate = MemoryCandidate("I now live in Paris.", MemoryKind.USER_FACT,
                                source_type="user_message", explicit_user_request=True)
    manager.consolidator = UncertainConsolidator()
    assert manager.store_candidate(candidate) is None
    with pytest.raises(MemoryProtectedError, match="Select"):
        manager.resolve_conflict(candidate.id)
    new = manager.resolve_conflict(candidate.id, replace_record_ids=[home.id])
    assert repository.get(home.id).status == MemoryStatus.SUPERSEDED
    assert repository.get(drink.id).status == MemoryStatus.ACTIVE
    assert new.supersedes_id == home.id


def test_historical_repetition_does_not_refresh_current_observation(repository):
    manager = MemoryManager(Embeddings(), repository=repository)
    old = manager.store_candidate(fact("Paris", days=-3))
    historical = fact("Paris", metadata={"temporal_scope": "historical"})
    manager.store_candidate(historical)
    assert repository.get(old.id).observed_at == old.observed_at


def test_expired_current_slot_does_not_block_a_new_fact(repository):
    manager = MemoryManager(Embeddings(), repository=repository)
    expired = fact("London", expires_at=utc_now() - timedelta(days=1))
    old = manager.store_candidate(expired)
    new = manager.store_candidate(fact("Paris"))
    assert new is not None
    assert old.id not in [item.record.id for item in manager.recall("city")]
