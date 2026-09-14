"""A semantic key must acquire one meaning in the same transaction as its facts."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from typing import Any, List, Optional

import pytest

from agent.memory.dictionary import SemanticDictionary
from agent.memory.errors import MemoryProtectedError
from agent.memory.manager import MemoryManager
from agent.memory.models import (
    MemoryAction, MemoryCandidate, MemoryEvidenceKind, MemoryKind,
    MemoryProposalStatus, MemoryRecord, MemoryStatus, utc_now,
)
from agent.memory.repository import InMemoryMemoryRepository, SQLiteMemoryRepository


class CoordinatedEmbeddings:
    model_id = "test:atomic-dictionary"
    dimension = 3

    def __init__(self) -> None:
        self.barrier: Optional[threading.Barrier] = None

    def embed_query(self, text: str) -> List[float]:
        return [1.0, 0.0, 0.0]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if self.barrier is not None and any(text.startswith("Now ") for text in texts):
            self.barrier.wait(timeout=5)
        return [[1.0, 0.0, 0.0] for _ in texts]


def candidate(scope: str, description: str) -> MemoryCandidate:
    return MemoryCandidate(
        content=f"Now {scope} is London", kind=MemoryKind.USER_FACT,
        namespace="test", subject_id="alice", source_type="user_message",
        explicit_user_request=True, evidence_kind=MemoryEvidenceKind.USER_STATED,
        fact_key="location.city", fact_value="London", scope=scope,
        metadata={"fact_description": description},
    )


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_two_managers_cannot_commit_different_meanings_for_one_cross_project_key(backend, tmp_path):
    first = (InMemoryMemoryRepository() if backend == "memory" else
             SQLiteMemoryRepository(str(tmp_path / "memory.sqlite")))
    second = first if backend == "memory" else SQLiteMemoryRepository(first.db_path)
    embeddings = CoordinatedEmbeddings()
    definitions = ["The user's current home city.", "The user's city of birth."]
    proposals = [candidate("Project Alpha", definitions[0]), candidate("Project Beta", definitions[1])]
    managers = [MemoryManager(embeddings, repository=repository,
                              semantic_dictionary=SemanticDictionary(embeddings))
                for repository in (first, second)]
    embeddings.barrier = threading.Barrier(2)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(manager.store_candidate, item)
                       for manager, item in zip(managers, proposals)]
            results = [future.result(timeout=10) for future in futures]
        active = first.list_records(status=MemoryStatus.ACTIVE)
        assert len(active) == 1
        assert sum(record is not None for record in results) == 1
        definition = first.get_fact_definition(
            namespace="test", subject_id="alice", kind=MemoryKind.USER_FACT,
            fact_key="location.city",
        )
        assert definition.description == active[0].metadata["fact_description"]
        for manager in managers:
            assert manager.semantic_dictionary.get(
                namespace="test", subject_id="alice", kind=MemoryKind.USER_FACT,
                fact_key="location.city",
            ) == definition
        pending = first.list_proposals(status=MemoryProposalStatus.PENDING)
        assert len(pending) == 1
        assert pending[0].action == MemoryAction.CONFLICT
        assert pending[0].candidate.metadata["fact_description"] != definition.description
    finally:
        if backend == "sqlite":
            second.close()
            first.close()


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_concurrent_reviews_cannot_bypass_atomic_dictionary_identity(backend, tmp_path):
    repository = (InMemoryMemoryRepository() if backend == "memory" else
                  SQLiteMemoryRepository(str(tmp_path / "memory.sqlite")))
    embeddings = CoordinatedEmbeddings()
    manager = MemoryManager(embeddings, repository=repository,
                            semantic_dictionary=SemanticDictionary(embeddings))
    proposals = [candidate("Project Alpha", "The user's current home city."),
                 candidate("Project Beta", "The user's city of birth.")]
    try:
        for item in proposals:
            old = MemoryCandidate(
                content=f"Old city for {item.scope}", kind=item.kind,
                namespace=item.namespace, subject_id=item.subject_id,
                fact_key=item.fact_key, fact_value="Paris", scope=item.scope,
                observed_at=utc_now() - timedelta(days=1),
                evidence_kind=MemoryEvidenceKind.USER_STATED, pinned=True,
            )
            repository.insert(MemoryRecord.from_candidate(old))
            assert manager.store_candidate(item) is None
            assert repository.get_proposal(item.id).action == MemoryAction.CONFLICT
        embeddings.barrier = threading.Barrier(2)

        def resolve(item: MemoryCandidate) -> Any:
            try:
                return manager.resolve_conflict(item.id)
            except MemoryProtectedError as exc:
                return exc

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(resolve, proposals, timeout=10))
        assert sum(isinstance(result, MemoryRecord) for result in results) == 1
        assert sum(isinstance(result, MemoryProtectedError) for result in results) == 1
        active = repository.list_records(status=MemoryStatus.ACTIVE)
        current = [record for record in active if record.metadata.get("fact_description")]
        assert len(current) == 1
        assert len(active) == 2  # The losing review never replaces its old fact.
        definition = repository.get_fact_definition(
            namespace="test", subject_id="alice", kind=MemoryKind.USER_FACT,
            fact_key="location.city",
        )
        assert definition.description == current[0].metadata["fact_description"]
        assert len(repository.list_proposals(status=MemoryProposalStatus.PENDING)) == 1
    finally:
        if backend == "sqlite":
            repository.close()


def test_cache_publication_failure_does_not_hide_a_committed_key_meaning():
    class UnavailableCacheDictionary(SemanticDictionary):
        def register(self, **kwargs: Any) -> Any:
            raise RuntimeError("The derived cache is temporarily unavailable.")

    repository = InMemoryMemoryRepository()
    embeddings = CoordinatedEmbeddings()
    dictionary = UnavailableCacheDictionary(embeddings)
    manager = MemoryManager(embeddings, repository=repository, semantic_dictionary=dictionary)
    item = candidate("Project Alpha", "The user's current home city.")

    record = manager.store_candidate(item)

    assert record is not None
    assert dictionary.store.list_entries(namespace="test", subject_id="alice") == []
    definition = dictionary.get(
        namespace="test", subject_id="alice", kind=MemoryKind.USER_FACT,
        fact_key="location.city",
    )
    assert definition.description == item.metadata["fact_description"]
    assert repository.get_proposal(item.id).status == MemoryProposalStatus.APPLIED

    fresh = SemanticDictionary(embeddings)
    other = MemoryManager(embeddings, repository=repository, semantic_dictionary=fresh)
    assert other.store_candidate(candidate("Project Beta", "The user's city of birth.")) is None
    hits = fresh.search("current home city", namespace="test", subject_id="alice")
    assert len(hits) == 1
    assert hits[0].entry.description == definition.description
    assert len(repository.list_records(status=MemoryStatus.ACTIVE)) == 1


@pytest.mark.parametrize("key", ["city", "location..city", "location.current.city"])
def test_direct_manager_writes_cannot_register_new_noncanonical_keys(key):
    repository = InMemoryMemoryRepository()
    embeddings = CoordinatedEmbeddings()
    dictionary = SemanticDictionary(embeddings)
    manager = MemoryManager(embeddings, repository=repository, semantic_dictionary=dictionary)
    item = candidate("Project Alpha", "The user's current home city.")
    item.fact_key = key

    with pytest.raises(ValueError, match="domain.attribute"):
        manager.store_candidate(item)

    assert repository.list_records() == []
    assert repository.list_fact_definitions(namespace="test", subject_id="alice") == []
    assert repository.get_proposal(item.id).status == MemoryProposalStatus.EXTRACTED
