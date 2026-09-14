"""New slot names follow one convention while existing dictionary names remain usable."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import pytest

from agent.llm import LLMResponse, Usage
from agent.memory.dictionary import SemanticDictionary, SemanticDictionaryEntry
from agent.memory.extraction import LLMMemoryExtractor
from agent.memory.fact_keys import COMMON_FACT_DEFINITIONS, is_canonical_fact_key, validate_fact_key
from agent.memory.models import MemoryKind, RunCompletedEvent


DESCRIPTION = "The user's current primary city of residence."


class Embeddings:
    model_id = "test:fact-keys"
    dimension = 2

    def embed_query(self, text: str) -> List[float]:
        return [1.0, 0.0]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [[1.0, 0.0] for _ in texts]


class ExtractionLLM:
    def __init__(self, key: str, *, with_dictionary: bool) -> None:
        self.calls: List[Dict[str, Any]] = []
        self.candidate = {
            "content": "I live in Paris", "kind": "user_fact", "fact_key": key,
            "fact_value": "Paris" if key else "", "scope": "global",
            "source_quote": "I live in Paris", "evidence_kind": "user_stated",
            "temporal_scope": "current",
        }
        if with_dictionary:
            self.candidate["fact_description"] = DESCRIPTION if key else ""

    def chat(self, messages: List[Dict[str, Any]], tools: Any = None) -> LLMResponse:
        assert tools == []
        data = json.loads(messages[-1]["content"])
        assert "task" in data, "Naming checks must not add another model call."
        self.calls.append(data)
        return LLMResponse(content=json.dumps({"candidates": [self.candidate]}), usage=Usage(20, 10))

    def chat_with_budget(
        self, messages: List[Dict[str, Any]], tools: Any = None, *, max_output_tokens: int,
    ) -> LLMResponse:
        return self.chat(messages, tools)


def event() -> RunCompletedEvent:
    return RunCompletedEvent(
        run_id="keys-test", task="Remember I live in Paris", answer="OK", success=True,
        stop_reason="answered", namespace="project", subject_id="alice",
    )


def legacy_entry(key: str, **changes: Any) -> SemanticDictionaryEntry:
    values = {
        "namespace": "project", "subject_id": "alice", "kind": MemoryKind.USER_FACT,
        "fact_key": key, "description": DESCRIPTION, "embedding_model": Embeddings.model_id,
        "vector": [1.0, 0.0],
    }
    values.update(changes)
    return SemanticDictionaryEntry(**values)


@pytest.mark.parametrize("key", [
    "location.birth_city", "location.current_city", "work.office_city",
    "preference.response_language", "custom_domain.attribute2",
    "a" * 59 + "." + "b" * 60,
])
def test_two_level_names_accept_custom_domains_and_the_length_boundary(key):
    assert is_canonical_fact_key(key)
    assert validate_fact_key(key) is None


@pytest.mark.parametrize("key", [
    "", "city", "a..b", "a.b.c", ".city", "location.", "1location.city",
    "location.1city", "location.current-city", "home-city.value", "Location.city",
    "location.City", "_location.city", "location._city", "location.city ",
    "location.city\n", "location.城市", "a" * 60 + "." + "b" * 60,
    None, 1, True,
])
def test_noncanonical_names_are_rejected_without_coercing_or_trimming(key):
    assert not is_canonical_fact_key(key)
    with pytest.raises(ValueError, match="domain.attribute"):
        validate_fact_key(key)


@pytest.mark.parametrize("with_dictionary", [False, True])
@pytest.mark.parametrize("key", [
    "city", "a..b", "a.b.c", "location.1city", "location.current-city", "home_city",
])
def test_new_noncanonical_extraction_keeps_only_the_original_unstructured_fallback(key, with_dictionary):
    dictionary = SemanticDictionary(Embeddings()) if with_dictionary else None
    llm = ExtractionLLM(key, with_dictionary=with_dictionary)

    candidate = LLMMemoryExtractor(llm, semantic_dictionary=dictionary).extract(event())[0]

    assert candidate.content == "I live in Paris"
    assert candidate.fact_key == candidate.fact_value == ""
    assert candidate.metadata["extraction_fallback"]
    assert len(llm.calls) == 1
    if dictionary is not None:
        assert dictionary.store.list_entries(namespace="project", subject_id="alice") == []


@pytest.mark.parametrize("with_dictionary", [False, True])
@pytest.mark.parametrize("key", ["location.current_city", "custom_domain.attribute2", ""])
def test_canonical_and_empty_extraction_do_not_add_a_model_round_trip(key, with_dictionary):
    dictionary = SemanticDictionary(Embeddings()) if with_dictionary else None
    llm = ExtractionLLM(key, with_dictionary=with_dictionary)

    candidate = LLMMemoryExtractor(llm, semantic_dictionary=dictionary).extract(event())[0]

    assert candidate.fact_key == key
    assert candidate.fact_value == ("Paris" if key else "")
    assert not candidate.metadata.get("extraction_fallback")
    assert len(llm.calls) == 1


@pytest.mark.parametrize("key", ["home_city", "profile.home.city", "home-city"])
def test_a_scoped_existing_legacy_name_can_be_reused_without_renaming_it(key):
    dictionary = SemanticDictionary(Embeddings())
    dictionary.store.insert_if_absent(legacy_entry(key))
    llm = ExtractionLLM(key, with_dictionary=True)

    candidate = LLMMemoryExtractor(llm, semantic_dictionary=dictionary).extract(event())[0]

    assert candidate.fact_key == key
    assert candidate.fact_value == "Paris"
    assert candidate.metadata["fact_description"] == DESCRIPTION
    assert not candidate.metadata.get("extraction_fallback")
    assert len(llm.calls) == 1
    assert [entry.fact_key for entry in dictionary.store.list_entries(
        namespace="project", subject_id="alice",
    )] == [key]


@pytest.mark.parametrize("changes", [
    {"subject_id": "bob"}, {"namespace": "other"}, {"kind": MemoryKind.USER_PREFERENCE},
])
def test_another_owner_or_kind_cannot_authorize_a_new_legacy_shaped_name(changes):
    dictionary = SemanticDictionary(Embeddings())
    dictionary.store.insert_if_absent(legacy_entry("home_city", **changes))
    llm = ExtractionLLM("home_city", with_dictionary=True)

    candidate = LLMMemoryExtractor(llm, semantic_dictionary=dictionary).extract(event())[0]

    assert candidate.fact_key == ""
    assert candidate.metadata["extraction_fallback"]
    assert len(llm.calls) == 1


def test_common_definitions_distinguish_city_attributes_and_do_not_close_the_domain_list():
    definitions = {(kind, key): description for kind, key, description in COMMON_FACT_DEFINITIONS}
    assert len(definitions) == len(COMMON_FACT_DEFINITIONS)
    for kind, key, description in COMMON_FACT_DEFINITIONS:
        assert kind in {MemoryKind.USER_FACT, MemoryKind.USER_PREFERENCE}
        assert is_canonical_fact_key(key)
        assert 0 < len(description) <= 300
        assert "Paris" not in description
    birth = definitions[(MemoryKind.USER_FACT, "location.birth_city")]
    current = definitions[(MemoryKind.USER_FACT, "location.current_city")]
    office = definitions[(MemoryKind.USER_FACT, "work.office_city")]
    assert len({birth, current, office}) == 3
    assert (MemoryKind.USER_PREFERENCE, "preference.response_language") in definitions
    assert is_canonical_fact_key("new_domain.specific_attribute")
