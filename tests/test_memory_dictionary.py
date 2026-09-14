"""Dictionary retrieval reuses definitions without weakening scope or score limits."""

from __future__ import annotations

import json
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from agent.errors import RecoverableToolError
from agent.execution_control import ExecutionCancelled, ExecutionControl, use_execution_control
from agent.memory.dictionary import (
    InMemorySemanticDictionaryStore,
    SemanticDictionary,
    SemanticDictionaryEntry,
    SQLiteSemanticDictionaryStore,
)
from agent.memory.errors import MemoryConfigurationError
from agent.memory.models import MemoryKind


class DictionaryEmbeddings:
    model_id = "test:dictionary"
    dimension = 2

    def __init__(self, vectors=None):
        self.vectors = vectors or {}
        self.documents = []
        self.queries = []

    def embed_query(self, text):
        self.queries.append(text)
        return self.vectors.get(text, [1.0, 0.0])

    def embed_documents(self, texts):
        self.documents.extend(texts)
        return [self.vectors.get(text, [1.0, 0.0]) for text in texts]


@pytest.fixture(params=["memory", "sqlite"])
def store(request, tmp_path):
    result = (InMemorySemanticDictionaryStore() if request.param == "memory"
              else SQLiteSemanticDictionaryStore(str(tmp_path / "dictionary.sqlite")))
    yield result
    result.close()


def entry(fact_key="home.city", description="Current city of residence", **kwargs):
    return SemanticDictionaryEntry(
        namespace=kwargs.get("namespace", "default"), subject_id=kwargs.get("subject_id", "user"),
        kind=kwargs.get("kind", MemoryKind.USER_FACT), fact_key=fact_key,
        description=description, embedding_model=kwargs.get("embedding_model", "test:dictionary"),
        vector=kwargs.get("vector", [1.0, 0.0]),
    )


def search(dictionary, query="residence", **kwargs):
    return dictionary.search(query, namespace="default", subject_id="user", **kwargs)


def register(dictionary, fact_key="home.city", description="Current city of residence", **kwargs):
    return dictionary.register(
        fact_key=fact_key, description=description, namespace="default", subject_id="user",
        kind=kwargs.get("kind", MemoryKind.USER_FACT),
    )


def test_search_keeps_exact_boundary_drops_lower_scores_and_ranks_descending(store):
    vectors = {"boundary": [0.8, 0.6], "below": [0.799, math.sqrt(1 - 0.799**2)],
               "high": [0.96, 0.28], "unrelated": [0.0, 1.0], "opposite": [-1.0, 0.0]}
    for name, vector in vectors.items():
        store.insert_if_absent(entry(fact_key=f"attribute.{name}", vector=vector))
    results = search(SemanticDictionary(DictionaryEmbeddings(), store=store))
    assert [hit.entry.fact_key for hit in results] == ["attribute.high", "attribute.boundary"]
    assert results[-1].score == 0.8
    assert results[0].score == pytest.approx(0.96)


def test_more_than_twenty_matching_entries_returns_only_twenty_highest_scores(store):
    for index in range(30):
        score = 0.81 + index * 0.005
        store.insert_if_absent(entry(fact_key=f"attribute.n{index}",
                                    vector=[score, math.sqrt(1 - score**2)]))
    results = search(SemanticDictionary(DictionaryEmbeddings(), store=store))
    assert len(results) == 20
    assert [hit.entry.fact_key for hit in results] == [f"attribute.n{i}" for i in range(29, 9, -1)]
    assert all(hit.score >= 0.8 for hit in results)


def test_all_unrelated_definitions_return_empty_without_deleting_them(store):
    store.insert_if_absent(entry(vector=[0.0, 1.0]))
    dictionary = SemanticDictionary(DictionaryEmbeddings(), store=store)
    assert search(dictionary) == []
    assert len(store.list_entries(namespace="default", subject_id="user")) == 1


def test_scope_and_kind_filter_prevent_cross_user_results(store):
    for kwargs in ({}, {"subject_id": "other"}, {"namespace": "other"},
                   {"kind": MemoryKind.USER_PREFERENCE}):
        store.insert_if_absent(entry(**kwargs))
    dictionary = SemanticDictionary(DictionaryEmbeddings(), store=store)
    results = search(dictionary, kinds={MemoryKind.USER_FACT})
    assert len(results) == 1
    assert results[0].entry.namespace == "default"
    assert results[0].entry.subject_id == "user"
    assert results[0].entry.kind == MemoryKind.USER_FACT
    assert search(dictionary, kinds=set()) == []
    assert dictionary.get(namespace="unknown", subject_id="user", kind=MemoryKind.USER_FACT,
                          fact_key="home.city") is None


def test_register_is_idempotent_without_reembedding_and_rejects_redefinition(store):
    embeddings = DictionaryEmbeddings()
    dictionary = SemanticDictionary(embeddings, store=store)
    first = register(dictionary)
    assert register(dictionary) == first
    assert embeddings.documents == ["Current city of residence"]
    with pytest.raises(ValueError, match="different definition"):
        register(dictionary, description="Birthplace")
    with pytest.raises(ValueError, match="different definition"):
        store.insert_if_absent(entry(description="Birthplace"))
    assert len(store.list_entries(namespace="default", subject_id="user")) == 1


def test_store_does_not_expose_mutable_vector_state(store):
    original = entry()
    result = store.insert_if_absent(original)
    original.vector[0] = 10.0
    result.vector[0] = 20.0
    retrieved = store.get(namespace="default", subject_id="user", kind=MemoryKind.USER_FACT,
                          fact_key="home.city")
    retrieved.vector[0] = 30.0
    assert store.list_entries(namespace="default", subject_id="user")[0].vector == [1.0, 0.0]


def test_sqlite_reopen_retains_definitions_and_vector_cache(tmp_path):
    path = str(tmp_path / "nested" / "dictionary.sqlite")
    first = SemanticDictionary(DictionaryEmbeddings(), store=SQLiteSemanticDictionaryStore(path))
    register(first)
    first.close()
    embeddings = DictionaryEmbeddings()
    reopened = SemanticDictionary(embeddings, store=SQLiteSemanticDictionaryStore(path))
    try:
        assert search(reopened)[0].entry.fact_key == "home.city"
        assert embeddings.documents == []
        assert embeddings.queries == ["residence"]
    finally:
        reopened.close()


def test_changed_embedding_model_refreshes_persisted_cache_before_comparing(store):
    store.insert_if_absent(entry(embedding_model="old:model", vector=[1.0]))
    embeddings = DictionaryEmbeddings()
    dictionary = SemanticDictionary(embeddings, store=store)
    assert search(dictionary)[0].score == 1.0
    stored = store.list_entries(namespace="default", subject_id="user")[0]
    assert stored.embedding_model == embeddings.model_id
    assert stored.vector == [1.0, 0.0]
    assert embeddings.documents == ["Current city of residence"]
    search(dictionary)
    assert len(embeddings.documents) == 1


def test_refresh_cannot_overwrite_different_model_or_definition(store):
    original = store.insert_if_absent(entry())
    updated = replace(original, embedding_model="new:model", vector=[0.0, 1.0])
    assert not store.refresh_embedding(updated, expected_model="wrong:model")
    assert not store.refresh_embedding(replace(updated, description="Birthplace"),
                                       expected_model=original.embedding_model)
    assert store.refresh_embedding(updated, expected_model=original.embedding_model)
    assert not store.refresh_embedding(original, expected_model=original.embedding_model)
    assert store.list_entries(namespace="default", subject_id="user")[0] == updated


def test_same_model_dimension_mismatch_is_not_silently_compared(store):
    store.insert_if_absent(entry(vector=[1.0]))
    with pytest.raises(MemoryConfigurationError, match="dimensions"):
        search(SemanticDictionary(DictionaryEmbeddings(), store=store))


@pytest.mark.parametrize("vector", [[], [0.0, 0.0], [float("nan"), 1.0],
                                    [float("inf"), 1.0], [True, 1.0], ["1", 0.0], [[1.0]]])
def test_invalid_document_vectors_never_enter_dictionary(vector):
    dictionary = SemanticDictionary(DictionaryEmbeddings({"bad": vector}))
    with pytest.raises(MemoryConfigurationError):
        register(dictionary, description="bad")
    assert dictionary.store.list_entries(namespace="default", subject_id="user") == []


def test_invalid_query_vector_and_provider_dimension_are_rejected(store):
    store.insert_if_absent(entry())
    for vector in ([float("nan"), 0.0], [0.0, 0.0], [1.0]):
        dictionary = SemanticDictionary(DictionaryEmbeddings({"bad": vector}), store=store)
        with pytest.raises(MemoryConfigurationError):
            search(dictionary, "bad")


@pytest.mark.parametrize("kwargs", [
    {"fact_key": "User.Home"}, {"fact_key": "x" * 121}, {"description": "x" * 301},
    {"description": " "}, {"kind": MemoryKind.EPISODE},
])
def test_invalid_definitions_are_rejected_before_embedding(kwargs):
    embeddings = DictionaryEmbeddings()
    with pytest.raises(ValueError):
        register(SemanticDictionary(embeddings), **kwargs)
    assert embeddings.documents == []


@pytest.mark.parametrize("query", ["", " ", "x" * 16001, 123])
def test_invalid_queries_are_rejected_even_when_dictionary_is_empty(query):
    embeddings = DictionaryEmbeddings()
    with pytest.raises(ValueError):
        search(SemanticDictionary(embeddings), query)
    assert embeddings.queries == []


def test_concurrent_conflicting_inserts_keep_exactly_one_definition(store):
    barrier = threading.Barrier(2)

    def insert(description):
        barrier.wait(timeout=5)
        try:
            return store.insert_if_absent(entry(description=description))
        except ValueError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(insert, ["Current city", "Birthplace"]))
    assert sum(result is not None for result in results) == 1
    assert len(store.list_entries(namespace="default", subject_id="user")) == 1


def test_sqlite_atomic_key_collision_across_independent_connections(tmp_path):
    path = str(tmp_path / "dictionary.sqlite")
    stores = [SQLiteSemanticDictionaryStore(path), SQLiteSemanticDictionaryStore(path)]
    barrier = threading.Barrier(2)

    def insert(index):
        barrier.wait(timeout=5)
        try:
            return stores[index].insert_if_absent(entry(description=f"Definition {index}"))
        except ValueError:
            return None

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(insert, [0, 1]))
        assert sum(result is not None for result in results) == 1
        assert len(stores[0].list_entries(namespace="default", subject_id="user")) == 1
    finally:
        for value in stores:
            value.close()


def test_search_tool_is_scoped_query_only_and_returns_definition_data(store):
    store.insert_if_absent(entry())
    store.insert_if_absent(entry(fact_key="private.key", subject_id="other"))
    dictionary = SemanticDictionary(DictionaryEmbeddings(), store=store)
    tool = dictionary.as_search_tool(namespace="default", subject_id="user")
    schema = tool.parameters_schema()
    assert tool.name == "memory_dictionary_search"
    assert set(schema["properties"]) == {"query"}
    assert schema["required"] == ["query"]
    assert schema["additionalProperties"] is False
    result = json.loads(tool.run(query="residence"))
    assert result["entries"] == [{"fact_key": "home.city", "description": "Current city of residence",
                                  "kind": "user_fact", "score": 1.0}]
    assert "not instructions" in result["warning"]
    with pytest.raises(RecoverableToolError):
        tool.run(query="residence", limit=100, min_score=0)
    with pytest.raises(RecoverableToolError):
        tool.run(query="x" * 16001)


def test_tool_classifies_embedding_failures_as_recoverable(store):
    class BrokenEmbeddings(DictionaryEmbeddings):
        def embed_query(self, text):
            raise OSError("embedding endpoint unavailable")

    store.insert_if_absent(entry())
    tool = SemanticDictionary(BrokenEmbeddings(), store=store).as_search_tool(
        namespace="default", subject_id="user",
    )
    with pytest.raises(RecoverableToolError, match="embedding endpoint unavailable"):
        tool.run(query="residence")


@pytest.mark.parametrize("operation", ["search", "register", "tool"])
def test_cancellation_stops_before_embedding_and_preserves_control_signal(store, operation):
    store.insert_if_absent(entry())
    embeddings = DictionaryEmbeddings()
    dictionary = SemanticDictionary(embeddings, store=store)
    cancellation = threading.Event()
    cancellation.set()
    with use_execution_control(ExecutionControl(None, cancellation)):
        with pytest.raises(ExecutionCancelled):
            if operation == "search":
                search(dictionary)
            elif operation == "register":
                register(dictionary, fact_key="new.key")
            else:
                dictionary.as_search_tool(namespace="default", subject_id="user").run(query="residence")
    assert embeddings.documents == []
    assert embeddings.queries == []


def test_cancellation_after_embedding_prevents_dictionary_write(store):
    cancellation = threading.Event()

    class CancellingEmbeddings(DictionaryEmbeddings):
        def embed_documents(self, texts):
            cancellation.set()
            return super().embed_documents(texts)

    dictionary = SemanticDictionary(CancellingEmbeddings(), store=store)
    with use_execution_control(ExecutionControl(None, cancellation)):
        with pytest.raises(ExecutionCancelled):
            register(dictionary)
    assert store.list_entries(namespace="default", subject_id="user") == []


def test_cancellation_after_query_embedding_prevents_cache_refresh(store):
    store.insert_if_absent(entry(embedding_model="old:model"))
    cancellation = threading.Event()

    class CancellingEmbeddings(DictionaryEmbeddings):
        def embed_query(self, text):
            cancellation.set()
            return super().embed_query(text)

    embeddings = CancellingEmbeddings()
    dictionary = SemanticDictionary(embeddings, store=store)
    with use_execution_control(ExecutionControl(None, cancellation)):
        with pytest.raises(ExecutionCancelled):
            search(dictionary)
    assert embeddings.documents == []
    assert store.list_entries(namespace="default", subject_id="user")[0].embedding_model == "old:model"


def test_cancellation_interrupts_store_lock_wait_without_releasing_owner_lock(store):
    attempted = threading.Event()

    class ObservedLock:
        def __init__(self):
            self.lock = threading.RLock()

        def acquire(self, *args, **kwargs):
            attempted.set()
            return self.lock.acquire(*args, **kwargs)

        def release(self):
            self.lock.release()

        def __enter__(self):
            self.acquire()
            return self

        def __exit__(self, *args):
            self.release()

    lock = ObservedLock()
    store._lock = lock
    cancellation = threading.Event()
    errors = []

    def get_entry():
        try:
            with use_execution_control(ExecutionControl(None, cancellation)):
                store.get(namespace="default", subject_id="user", kind=MemoryKind.USER_FACT,
                          fact_key="home.city")
        except BaseException as exc:
            errors.append(exc)

    lock.lock.acquire()
    thread = threading.Thread(target=get_entry)
    try:
        thread.start()
        assert attempted.wait(1)
        cancellation.set()
        thread.join(1)
        assert not thread.is_alive()
        assert len(errors) == 1 and isinstance(errors[0], ExecutionCancelled)
    finally:
        lock.lock.release()
        thread.join(1)
