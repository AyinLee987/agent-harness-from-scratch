"""A stale or unavailable vector cache cannot choose the meaning of a fact key."""

from __future__ import annotations

from dataclasses import replace

import pytest

from agent.execution_control import ExecutionCancelled
from agent.memory.definitions import MemoryFactDefinition
from agent.memory.dictionary import (
    InMemorySemanticDictionaryStore,
    SemanticDictionary,
    SemanticDictionaryEntry,
    SQLiteSemanticDictionaryStore,
)
from agent.memory.fact_keys import COMMON_FACT_DEFINITIONS
from agent.memory.models import MemoryKind
from agent.memory.repository import InMemoryMemoryRepository, SQLiteMemoryRepository


class DictionaryEmbeddings:
    model_id = "test:dictionary-authority"
    dimension = 2

    def __init__(self):
        self.documents = []
        self.queries = []

    def embed_query(self, text):
        self.queries.append(text)
        return [1.0, 0.0]

    def embed_documents(self, texts):
        self.documents.extend(texts)
        return [[1.0, 0.0] for _ in texts]


@pytest.fixture(params=["memory", "sqlite"])
def authority(request, tmp_path):
    result = (InMemoryMemoryRepository() if request.param == "memory"
              else SQLiteMemoryRepository(str(tmp_path / "memory.sqlite")))
    yield result
    if request.param == "sqlite":
        result.close()


def definition(fact_key="location.current_city", description="Current city of residence", **kwargs):
    return MemoryFactDefinition(
        kwargs.get("namespace", "default"), kwargs.get("subject_id", "user"),
        kwargs.get("kind", MemoryKind.USER_FACT), fact_key, description,
    )


def cached_entry(value):
    return SemanticDictionaryEntry(
        value.namespace, value.subject_id, value.kind, value.fact_key, value.description,
        DictionaryEmbeddings.model_id, [1.0, 0.0],
    )


def get(dictionary, fact_key="location.current_city", **kwargs):
    return dictionary.get(namespace="default", subject_id="user", kind=MemoryKind.USER_FACT,
                          fact_key=fact_key, **kwargs)


def search(dictionary):
    return dictionary.search("current city", namespace="default", subject_id="user")


def test_get_reads_authority_without_embeddings_or_requiring_a_vector_cache(authority):
    expected = authority.ensure_fact_definition(definition())
    embeddings = DictionaryEmbeddings()
    dictionary = SemanticDictionary(embeddings, definition_store=authority)
    assert get(dictionary) == expected
    assert isinstance(get(dictionary), MemoryFactDefinition)
    assert dictionary.store.list_entries(namespace="default", subject_id="user") == []
    assert embeddings.documents == embeddings.queries == []
    assert search(dictionary)[0].entry.description == expected.description
    assert embeddings.documents == [expected.description]


def test_binding_is_lazy_idempotent_and_rejects_a_different_authority(authority):
    class TrackingStore(InMemorySemanticDictionaryStore):
        calls = 0

        def list_entries(self, **kwargs):
            self.calls += 1
            return super().list_entries(**kwargs)

    cache = TrackingStore()
    dictionary = SemanticDictionary(DictionaryEmbeddings(), store=cache)
    dictionary.bind_definitions(authority)
    dictionary.bind_definitions(authority)
    assert cache.calls == 0
    with pytest.raises(ValueError, match="different definition stores"):
        dictionary.bind_definitions(InMemoryMemoryRepository())
    assert get(dictionary) is None
    assert get(dictionary) is None
    assert cache.calls == 1


@pytest.mark.parametrize("missing", ["get_fact_definition", "list_fact_definitions", "ensure_fact_definition"])
def test_binding_rejects_incomplete_definition_stores_before_first_use(missing):
    class IncompleteStore:
        def get_fact_definition(self, **kwargs):
            return None

        def list_fact_definitions(self, **kwargs):
            return []

        def ensure_fact_definition(self, definition):
            return definition

    incomplete = IncompleteStore()
    setattr(incomplete, missing, None)
    dictionary = SemanticDictionary(DictionaryEmbeddings())
    with pytest.raises(ValueError, match="Definition stores must implement"):
        dictionary.bind_definitions(incomplete)
    assert dictionary.definition_store is None
    with pytest.raises(ValueError, match="Definition stores must implement"):
        SemanticDictionary(DictionaryEmbeddings(), definition_store=incomplete)


@pytest.mark.parametrize("legacy_key", ["home_city", "profile.home.city", "home-city"])
def test_legacy_cache_migrates_lazily_and_keeps_its_key_spelling(authority, legacy_key):
    cache = InMemorySemanticDictionaryStore()
    legacy = definition(fact_key=legacy_key)
    cache.insert_if_absent(cached_entry(legacy))
    foreign = definition(fact_key="other_key", subject_id="other")
    cache.insert_if_absent(cached_entry(foreign))
    dictionary = SemanticDictionary(DictionaryEmbeddings(), store=cache, definition_store=authority)
    assert authority.list_fact_definitions(namespace="default", subject_id="user") == []
    assert get(dictionary, legacy_key) == legacy
    assert authority.list_fact_definitions(namespace="default", subject_id="user") == [legacy]
    assert authority.list_fact_definitions(namespace="default", subject_id="other") == []
    reused = dictionary.register(namespace="default", subject_id="user", kind=legacy.kind,
                                 fact_key=legacy_key, description=legacy.description)
    assert reused.fact_key == legacy_key


@pytest.mark.parametrize("cache_backend", ["memory", "sqlite"])
def test_conflicting_cache_cannot_replace_authority_and_is_repaired(authority, cache_backend, tmp_path):
    cache = (InMemorySemanticDictionaryStore() if cache_backend == "memory"
             else SQLiteSemanticDictionaryStore(str(tmp_path / "dictionary.sqlite")))
    expected = authority.ensure_fact_definition(definition())
    cache.insert_if_absent(cached_entry(replace(expected, description="City where the user was born")))
    dictionary = SemanticDictionary(DictionaryEmbeddings(), store=cache, definition_store=authority)
    try:
        assert get(dictionary) == expected
        result = search(dictionary)
        assert len(result) == 1
        assert result[0].entry.description == expected.description
        assert cache.list_entries(namespace="default", subject_id="user")[0].description == expected.description
        assert authority.list_fact_definitions(namespace="default", subject_id="user") == [expected]
    finally:
        dictionary.close()


def test_cache_only_insertions_after_scope_migration_are_not_authoritative(authority):
    cache = InMemorySemanticDictionaryStore()
    dictionary = SemanticDictionary(DictionaryEmbeddings(), store=cache, definition_store=authority)
    assert get(dictionary) is None
    cache.insert_if_absent(cached_entry(definition()))
    assert get(dictionary) is None
    assert search(dictionary) == []
    assert authority.list_fact_definitions(namespace="default", subject_id="user") == []


def test_unavailable_cache_does_not_hide_authoritative_definitions_or_search_results(authority):
    class OfflineCache(InMemorySemanticDictionaryStore):
        def get(self, **kwargs):
            raise OSError("Cache reads unavailable")

        def list_entries(self, **kwargs):
            raise OSError("Cache reads unavailable")

        def insert_if_absent(self, entry):
            raise OSError("Cache writes unavailable")

    expected = authority.ensure_fact_definition(definition())
    dictionary = SemanticDictionary(DictionaryEmbeddings(), store=OfflineCache(), definition_store=authority)
    assert get(dictionary) == expected
    assert search(dictionary)[0].entry.description == expected.description
    assert dictionary.register(namespace="default", subject_id="user", kind=expected.kind,
                               fact_key=expected.fact_key, description=expected.description).description == expected.description


def test_failed_conflicting_cache_replacement_keeps_authoritative_search_usable(authority):
    class ReadOnlyCache(InMemorySemanticDictionaryStore):
        def replace_cached_entry(self, entry, **kwargs):
            raise OSError("Cache replacement unavailable")

    expected = authority.ensure_fact_definition(definition())
    cache = ReadOnlyCache()
    cache.insert_if_absent(cached_entry(replace(expected, description="Unrelated obsolete definition")))
    dictionary = SemanticDictionary(DictionaryEmbeddings(), store=cache, definition_store=authority)
    assert search(dictionary)[0].entry.description == expected.description
    assert cache.list_entries(namespace="default", subject_id="user")[0].description != expected.description
    assert get(dictionary) == expected


def test_cache_migration_failure_retries_without_blocking_authority(authority):
    class RecoveringCache(InMemorySemanticDictionaryStore):
        offline = True

        def list_entries(self, **kwargs):
            if self.offline:
                raise OSError("Temporarily offline")
            return super().list_entries(**kwargs)

    cache = RecoveringCache()
    cache.insert_if_absent(cached_entry(definition(fact_key="legacy_key")))
    dictionary = SemanticDictionary(DictionaryEmbeddings(), store=cache, definition_store=authority)
    assert get(dictionary, "legacy_key") is None
    cache.offline = False
    assert get(dictionary, "legacy_key").description == "Current city of residence"


@pytest.mark.parametrize("stage", ["list", "write"])
def test_cache_control_signals_are_never_swallowed(authority, stage):
    class CancellingCache(InMemorySemanticDictionaryStore):
        def list_entries(self, **kwargs):
            if stage == "list":
                raise ExecutionCancelled("Cancelled during cache read")
            return super().list_entries(**kwargs)

        def insert_if_absent(self, entry):
            raise ExecutionCancelled("Cancelled during cache write")

    authority.ensure_fact_definition(definition())
    dictionary = SemanticDictionary(DictionaryEmbeddings(), store=CancellingCache(), definition_store=authority)
    with pytest.raises(ExecutionCancelled):
        search(dictionary)


@pytest.mark.parametrize("bound", [False, True])
def test_common_definitions_are_optional_and_need_no_embeddings_for_get(authority, bound):
    embeddings = DictionaryEmbeddings()
    disabled = SemanticDictionary(embeddings, definition_store=authority if bound else None)
    assert get(disabled) is None
    dictionary = SemanticDictionary(embeddings, definition_store=authority if bound else None,
                                    include_common_definitions=True)
    result = get(dictionary)
    assert result.fact_key == "location.current_city"
    assert embeddings.documents == embeddings.queries == []
    assert len(search(dictionary)) == len(COMMON_FACT_DEFINITIONS)
    assert authority.list_records() == []


def test_common_definitions_preserve_an_existing_equivalent_legacy_key(authority):
    kind, canonical_key, description = COMMON_FACT_DEFINITIONS[0]
    legacy = definition(fact_key="birth_city", description=description, kind=kind)
    cache = InMemorySemanticDictionaryStore()
    cache.insert_if_absent(cached_entry(legacy))
    dictionary = SemanticDictionary(DictionaryEmbeddings(), store=cache, definition_store=authority,
                                    include_common_definitions=True)
    assert get(dictionary, "birth_city") == legacy
    assert get(dictionary, canonical_key) is None
    definitions = authority.list_fact_definitions(namespace="default", subject_id="user")
    assert len(definitions) == len(COMMON_FACT_DEFINITIONS)


def test_common_definition_cannot_overwrite_existing_key_meaning(authority):
    expected = authority.ensure_fact_definition(definition(description="An existing custom meaning"))
    dictionary = SemanticDictionary(DictionaryEmbeddings(), definition_store=authority,
                                    include_common_definitions=True)
    assert get(dictionary) == expected
    assert len(authority.list_fact_definitions(namespace="default", subject_id="user")) == len(COMMON_FACT_DEFINITIONS)


@pytest.mark.parametrize("key", ["home_city", "user.home.city", "home.current-city", "home.2city", "home..city"])
@pytest.mark.parametrize("bound", [False, True])
def test_new_registration_requires_exactly_two_canonical_segments(authority, key, bound):
    embeddings = DictionaryEmbeddings()
    dictionary = SemanticDictionary(embeddings, definition_store=authority if bound else None)
    with pytest.raises(ValueError, match="domain.attribute"):
        dictionary.register(namespace="default", subject_id="user", kind=MemoryKind.USER_FACT,
                            fact_key=key, description="A new attribute")
    assert embeddings.documents == []
    assert authority.list_fact_definitions(namespace="default", subject_id="user") == []


def test_closing_dictionary_does_not_close_the_shared_authority(authority):
    expected = authority.ensure_fact_definition(definition())
    dictionary = SemanticDictionary(DictionaryEmbeddings(), definition_store=authority)
    dictionary.close()
    assert authority.get_fact_definition(namespace="default", subject_id="user", kind=expected.kind,
                                         fact_key=expected.fact_key) == expected
