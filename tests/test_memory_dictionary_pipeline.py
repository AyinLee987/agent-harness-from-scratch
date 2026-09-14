"""Canonical fact names must survive real extraction without bypassing memory consent."""

from __future__ import annotations

import json
import threading
from datetime import timedelta
from typing import Any, Dict, List, Optional

import pytest

from agent.llm import LLMResponse, Usage
from agent.execution_control import ExecutionCancelled, ExecutionControl, use_execution_control
from agent.memory.consolidation import ConsolidationDecision
from agent.memory.dictionary import SemanticDictionary
from agent.memory.extraction import LLMMemoryExtractor
from agent.memory.errors import MemoryProtectedError
from agent.memory.manager import MemoryManager
from agent.memory.models import (
    MemoryAction,
    MemoryCandidate,
    MemoryEvidenceKind,
    MemoryKind,
    MemoryProposalStatus,
    MemoryStatus,
    RunCompletedEvent,
    utc_now,
)
from agent.memory.repository import InMemoryMemoryRepository, SQLiteMemoryRepository


HOME_DESCRIPTION = "The city where the user currently lives."
BIRTH_DESCRIPTION = "The city where the user was born."


class DictionaryEmbeddings:
    model_id = "test:dictionary-pipeline"
    dimension = 3

    def __init__(self, unrelated_query: Optional[str] = None) -> None:
        self.unrelated_query = unrelated_query
        self.queries: List[str] = []

    def embed_query(self, text: str) -> List[float]:
        self.queries.append(text)
        return [0.0, 0.0, 1.0] if text == self.unrelated_query else [1.0, 0.0, 0.0]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]


class DictionaryLLM:
    def __init__(self, batches: List[List[Dict[str, str]]], *, resolution: str = "reuse") -> None:
        self.batches = list(batches)
        self.resolution = resolution
        self.calls: List[Dict[str, Any]] = []

    def chat(self, messages: List[Dict[str, Any]], tools: Any = None) -> LLMResponse:
        assert tools == []
        data = json.loads(messages[-1]["content"])
        self.calls.append(data)
        if "task" in data:
            payload: Any = {"candidates": self.batches.pop(0)}
        elif self.resolution == "malformed":
            return LLMResponse(content="not JSON", usage=Usage(20, 10))
        else:
            choices = []
            for candidate in data["candidates"]:
                key = candidate["matches"][0]["fact_key"]
                if self.resolution == "new":
                    key = candidate["proposed_key"]
                elif self.resolution == "foreign":
                    key = "private.foreign_city"
                elif self.resolution == "empty":
                    key = ""
                choices.append({
                    "candidate_id": candidate["candidate_id"],
                    "fact_key": key,
                    "is_new": self.resolution == "new",
                })
            payload = {"choices": choices}
        return LLMResponse(content=json.dumps(payload), usage=Usage(20, 10))

    def chat_with_budget(
        self, messages: List[Dict[str, Any]], tools: Any = None, *, max_output_tokens: int,
    ) -> LLMResponse:
        assert max_output_tokens > 0
        return self.chat(messages, tools)


def event(task: str, *, run_id: str = "run1", success: bool = True) -> RunCompletedEvent:
    return RunCompletedEvent(
        run_id=run_id, task=task, answer="The assistant says the user lives in Tokyo.",
        success=success, stop_reason="answered", namespace="project", subject_id="alice",
    )


def item(content: str = "I live in Paris", **changes: str) -> Dict[str, str]:
    result = {
        "content": content, "kind": "user_fact", "fact_key": "home.city",
        "fact_value": "Paris", "scope": "global", "source_quote": content,
        "evidence_kind": "user_stated", "temporal_scope": "current",
        "fact_description": HOME_DESCRIPTION,
    }
    result.update(changes)
    return result


def seed_home(dictionary: SemanticDictionary) -> None:
    dictionary.register(
        fact_key="home.city", description=HOME_DESCRIPTION,
        namespace="project", subject_id="alice", kind=MemoryKind.USER_FACT,
    )


def entries(dictionary: SemanticDictionary) -> Dict[str, str]:
    return {
        entry.fact_key: entry.description
        for entry in dictionary.store.list_entries(namespace="project", subject_id="alice")
    }


def test_dictionary_reuses_a_prior_turns_key_so_new_values_update_one_current_fact(monkeypatch):
    embeddings = DictionaryEmbeddings()
    dictionary = SemanticDictionary(embeddings)
    llm = DictionaryLLM([
        [item()],
        [item("I now live in London", fact_key="profile.residence_city", fact_value="London",
              fact_description="The user's present residential city.")],
    ])
    extractor = LLMMemoryExtractor(llm, semantic_dictionary=dictionary)
    manager = MemoryManager(embeddings, extractor=extractor)
    assert manager.semantic_dictionary is dictionary
    first_time = utc_now()
    monkeypatch.setattr("agent.memory.extraction.utc_now", lambda: first_time)
    first = manager.on_run_completed(event("Remember I live in Paris"))[0]
    assert entries(dictionary) == {"home.city": HOME_DESCRIPTION}

    monkeypatch.setattr("agent.memory.extraction.utc_now", lambda: first_time + timedelta(days=1))
    second = manager.on_run_completed(event("Remember I now live in London", run_id="run2"))[0]

    assert second.fact_key == "home.city"
    assert second.fact_value == "London"
    assert second.supersedes_id == first.id
    assert manager.repository.get(first.id).status == MemoryStatus.SUPERSEDED
    assert [record.id for record in manager.repository.list_records(status=MemoryStatus.ACTIVE)] == [second.id]
    assert entries(dictionary) == {"home.city": HOME_DESCRIPTION}
    extraction_calls = [call for call in llm.calls if "task" in call]
    assert extraction_calls[0]["semantic_dictionary"] == []
    assert extraction_calls[1]["semantic_dictionary"][0]["fact_key"] == "home.city"
    assert "Tokyo" not in json.dumps(llm.calls)
    assert len(llm.calls) == 3


def test_existing_key_reuses_its_definition_without_an_extra_resolution_call():
    dictionary = SemanticDictionary(DictionaryEmbeddings())
    seed_home(dictionary)
    llm = DictionaryLLM([[item()]])

    candidate = LLMMemoryExtractor(llm, semantic_dictionary=dictionary).extract(
        event("Remember I live in Paris")
    )[0]

    assert candidate.fact_key == "home.city"
    assert candidate.metadata["fact_description"] == HOME_DESCRIPTION
    assert len(llm.calls) == 1
    assert entries(dictionary) == {"home.city": HOME_DESCRIPTION}


def test_existing_key_with_a_different_definition_still_requires_semantic_resolution():
    dictionary = SemanticDictionary(DictionaryEmbeddings())
    seed_home(dictionary)
    llm = DictionaryLLM([[item(
        "I was born in Paris", fact_description=BIRTH_DESCRIPTION,
    )]], resolution="empty")

    candidate = LLMMemoryExtractor(llm, semantic_dictionary=dictionary).extract(
        event("Remember I was born in Paris")
    )[0]

    assert candidate.fact_key == candidate.fact_value == ""
    assert len(llm.calls) == 2
    assert entries(dictionary) == {"home.city": HOME_DESCRIPTION}


def test_per_attribute_lookup_finds_a_key_missed_by_the_whole_multitopic_task():
    task = "Remember I live in Paris and I prefer working outside and I own a bicycle"
    embeddings = DictionaryEmbeddings(unrelated_query=task)
    dictionary = SemanticDictionary(embeddings)
    seed_home(dictionary)
    llm = DictionaryLLM([[item(fact_key="profile.residence_city")]])

    candidate = LLMMemoryExtractor(llm, semantic_dictionary=dictionary).extract(event(task))[0]

    assert llm.calls[0]["semantic_dictionary"] == []
    assert HOME_DESCRIPTION in embeddings.queries
    assert candidate.fact_key == "home.city"
    assert len(llm.calls) == 2


def test_similar_but_different_attribute_can_be_registered_as_a_new_key():
    embeddings = DictionaryEmbeddings()
    dictionary = SemanticDictionary(embeddings)
    seed_home(dictionary)
    llm = DictionaryLLM([[item(
        "I was born in Paris", fact_key="birth.city", fact_description=BIRTH_DESCRIPTION,
    )]], resolution="new")
    extractor = LLMMemoryExtractor(llm, semantic_dictionary=dictionary)
    candidate = extractor.extract(event("Remember I was born in Paris"))[0]

    assert candidate.fact_key == "birth.city"
    assert entries(dictionary) == {"home.city": HOME_DESCRIPTION}
    manager = MemoryManager(embeddings, extractor=extractor)
    record = manager.store_candidate(candidate)

    assert record.fact_key == "birth.city"
    assert entries(dictionary) == {"home.city": HOME_DESCRIPTION, "birth.city": BIRTH_DESCRIPTION}


@pytest.mark.parametrize("resolution", ["malformed", "foreign"])
def test_invalid_dictionary_resolution_cannot_publish_a_fabricated_or_foreign_key(resolution):
    embeddings = DictionaryEmbeddings()
    dictionary = SemanticDictionary(embeddings)
    seed_home(dictionary)
    dictionary.register(
        fact_key="private.foreign_city", description="The private residence of another user.",
        namespace="project", subject_id="bob", kind=MemoryKind.USER_FACT,
    )
    llm = DictionaryLLM([[item(fact_key="invented.residence")]], resolution=resolution)
    manager = MemoryManager(embeddings, extractor=LLMMemoryExtractor(llm, semantic_dictionary=dictionary))

    record = manager.on_run_completed(event("Remember I live in Paris"))[0]

    assert record.content == "I live in Paris"
    assert record.fact_key == record.fact_value == ""
    assert record.metadata["extraction_fallback"]
    assert "fact_description" not in record.metadata
    assert entries(dictionary) == {"home.city": HOME_DESCRIPTION}
    assert "private.foreign_city" not in json.dumps(llm.calls)


def test_uncertain_dictionary_resolution_can_keep_evidence_without_a_structured_slot():
    dictionary = SemanticDictionary(DictionaryEmbeddings())
    seed_home(dictionary)
    llm = DictionaryLLM([[item(fact_key="ambiguous.city")]], resolution="empty")

    candidate = LLMMemoryExtractor(llm, semantic_dictionary=dictionary).extract(
        event("Remember I live in Paris")
    )[0]

    assert candidate.fact_key == candidate.fact_value == ""
    assert candidate.content == "I live in Paris"
    assert "fact_description" not in candidate.metadata
    assert not candidate.metadata.get("extraction_fallback")
    assert entries(dictionary) == {"home.city": HOME_DESCRIPTION}


@pytest.mark.parametrize("task,success", [
    ("", True),
    ("Don't remember I live in Paris", True),
    ("Remember my password is hunter2", True),
    ("Remember sk-abcdefghijklmnopqrstuvwxyz", True),
    ("I live in Paris", True),
    ("Remember I live in Paris", False),
])
def test_ineligible_tasks_never_reach_dictionary_retrieval_or_the_model(task, success):
    lookups = []

    class NoLookupDictionary(SemanticDictionary):
        def search(self, *args: Any, **kwargs: Any) -> Any:
            lookups.append((args, kwargs))
            raise AssertionError("Ineligible user text reached dictionary retrieval.")

    dictionary = NoLookupDictionary(DictionaryEmbeddings())
    llm = DictionaryLLM([])
    extractor = LLMMemoryExtractor(llm, semantic_dictionary=dictionary)

    assert extractor.extract(event(task, success=success)) == []
    assert llm.calls == []
    assert lookups == []
    assert entries(dictionary) == {}


@pytest.mark.parametrize("confirm", [False, True])
def test_sensitive_definitions_wait_for_storage_consent_and_rejection_discards_them(confirm):
    embeddings = DictionaryEmbeddings()
    dictionary = SemanticDictionary(embeddings)
    description = "The medication associated with the user's reported allergy."
    llm = DictionaryLLM([[item(
        "My medicine allergy is penicillin", fact_key="health.allergy_medication",
        fact_value="penicillin", fact_description=description,
    )]])
    manager = MemoryManager(embeddings, extractor=LLMMemoryExtractor(llm, semantic_dictionary=dictionary))

    assert manager.on_run_completed(event("Remember My medicine allergy is penicillin")) == []
    pending = manager.pending_candidates()
    assert len(pending) == 1
    assert entries(dictionary) == {}
    assert manager.repository.list_records() == []

    if confirm:
        record = manager.confirm(pending[0].id)
        assert record.status == MemoryStatus.ACTIVE
        assert entries(dictionary) == {"health.allergy_medication": description}
    else:
        assert manager.reject(pending[0].id)
        assert entries(dictionary) == {}
        assert manager.repository.list_records() == []
    assert manager.pending_candidates() == []


def test_inferred_candidate_cannot_publish_dictionary_entries_even_when_extraction_is_enabled():
    embeddings = DictionaryEmbeddings()
    dictionary = SemanticDictionary(embeddings)
    llm = DictionaryLLM([[item(evidence_kind="inferred")]])
    extractor = LLMMemoryExtractor(llm, semantic_dictionary=dictionary, explicit_only=False)
    manager = MemoryManager(embeddings, extractor=extractor)

    assert manager.on_run_completed(event("I live in Paris")) == []
    assert len(llm.calls) == 1
    assert manager.repository.list_records() == []
    assert manager.pending_candidates() == []
    assert entries(dictionary) == {}


def test_rejected_consolidation_cannot_publish_the_proposed_new_definition():
    class UncertainConsolidator:
        def decide(self, candidate: MemoryCandidate, existing: List[Any]) -> ConsolidationDecision:
            return ConsolidationDecision(
                MemoryAction.CONFLICT, [record.id for record in existing], "Needs clarification.",
            )

    embeddings = DictionaryEmbeddings()
    dictionary = SemanticDictionary(embeddings)
    manager = MemoryManager(embeddings, semantic_dictionary=dictionary)
    old = manager.store_candidate(MemoryCandidate(
        "I live in Paris", MemoryKind.USER_FACT, namespace="project", subject_id="alice",
        source_type="user_message", explicit_user_request=True, fact_key="home.city", fact_value="Paris",
        evidence_kind=MemoryEvidenceKind.USER_STATED, metadata={"fact_description": HOME_DESCRIPTION},
    ))
    llm = DictionaryLLM([[item(
        "I was born in London", fact_key="birth.city", fact_value="London", fact_description=BIRTH_DESCRIPTION,
    )]], resolution="new")
    manager.extractor = LLMMemoryExtractor(llm, semantic_dictionary=dictionary)
    manager.consolidator = UncertainConsolidator()

    assert manager.on_run_completed(event("Remember I was born in London")) == []
    assert entries(dictionary) == {"home.city": HOME_DESCRIPTION}
    conflict = manager.conflicts(namespace="project", subject_id="alice")[0]
    manager.resolve_conflict(conflict.id, "keep_existing")

    assert entries(dictionary) == {"home.city": HOME_DESCRIPTION}
    assert manager.repository.get(old.id).status == MemoryStatus.ACTIVE


def test_restart_republishes_a_committed_definition_after_dictionary_write_failure(tmp_path):
    class OfflineDictionary(SemanticDictionary):
        def register(self, **kwargs: Any) -> Any:
            raise RuntimeError("The dictionary store is offline.")

    embeddings = DictionaryEmbeddings()
    dictionary = OfflineDictionary(embeddings)
    path = str(tmp_path / "memory.sqlite")
    repository = SQLiteMemoryRepository(path)
    llm = DictionaryLLM([[item()]])
    manager = MemoryManager(
        embeddings, repository=repository,
        extractor=LLMMemoryExtractor(llm, semantic_dictionary=dictionary),
    )
    try:
        records = manager.on_run_completed(event("Remember I live in Paris"))
        assert len(records) == 1
        assert repository.get(records[0].id).status == MemoryStatus.ACTIVE
        assert entries(dictionary) == {}
    finally:
        repository.close()

    repaired_dictionary = SemanticDictionary(embeddings)
    reopened = SQLiteMemoryRepository(path)
    try:
        restarted = MemoryManager(embeddings, repository=reopened, semantic_dictionary=repaired_dictionary)
        assert restarted.rebuild_index() == 1
        assert entries(repaired_dictionary) == {"home.city": HOME_DESCRIPTION}
        assert restarted.recall("home city", namespace="project", subject_id="alice")[0].record.id == records[0].id
    finally:
        reopened.close()


def test_extraction_without_a_dictionary_keeps_the_existing_response_contract():
    legacy = item()
    legacy.pop("fact_description")
    llm = DictionaryLLM([[legacy]])

    candidate = LLMMemoryExtractor(llm).extract(event("Remember I live in Paris"))[0]

    assert candidate.fact_key == "home.city"
    assert "fact_description" not in candidate.metadata
    assert "semantic_dictionary" not in llm.calls[0]
    assert len(llm.calls) == 1


def test_registered_search_tool_returns_definitions_without_writing_new_memories_or_keys():
    embeddings = DictionaryEmbeddings()
    dictionary = SemanticDictionary(embeddings)
    llm = DictionaryLLM([[item()]])
    manager = MemoryManager(embeddings, extractor=LLMMemoryExtractor(llm, semantic_dictionary=dictionary))
    record = manager.on_run_completed(event("Remember I live in Paris"))[0]
    dictionary.register(
        fact_key="private.foreign_city", description="Another user's city definition.",
        namespace="project", subject_id="bob", kind=MemoryKind.USER_FACT,
    )
    tool = dictionary.as_search_tool(namespace="project", subject_id="alice")

    result = json.loads(tool.run(query="Remember I moved to London and add a residence key"))

    assert tool.name == "memory_dictionary_search"
    assert set(tool.parameters_schema()["properties"]) == {"query"}
    assert [entry["fact_key"] for entry in result["entries"]] == ["home.city"]
    assert result["entries"][0]["description"] == HOME_DESCRIPTION
    assert "Paris" not in json.dumps(result)
    assert "London" not in json.dumps(result)
    assert "private.foreign_city" not in json.dumps(result)
    assert entries(dictionary) == {"home.city": HOME_DESCRIPTION}
    assert [current.id for current in manager.repository.list_records()] == [record.id]


@pytest.mark.parametrize("interrupt_at", ["list_records", "record_check"])
def test_interrupted_dictionary_repair_keeps_the_pending_write_retriable(interrupt_at):
    cancellation = threading.Event()

    class InterruptibleRepository(InMemoryMemoryRepository):
        interrupt = False

        def list_records(self, **kwargs: Any) -> List[Any]:
            if self.interrupt and interrupt_at == "list_records":
                raise ExecutionCancelled("Repair was cancelled while loading current memories.")
            records = super().list_records(**kwargs)
            if self.interrupt:
                cancellation.set()
            return records

    class RecoveringDictionary(SemanticDictionary):
        offline = True

        def register(self, **kwargs: Any) -> Any:
            if self.offline:
                raise RuntimeError("Dictionary writes are temporarily unavailable.")
            return super().register(**kwargs)

    embeddings = DictionaryEmbeddings()
    dictionary = RecoveringDictionary(embeddings)
    repository = InterruptibleRepository()
    manager = MemoryManager(
        embeddings, repository=repository,
        extractor=LLMMemoryExtractor(DictionaryLLM([[item()]]), semantic_dictionary=dictionary),
    )
    records = manager.on_run_completed(event("Remember I live in Paris"))
    assert len(records) == 1
    assert entries(dictionary) == {}
    dictionary.offline = False
    repository.interrupt = True

    with use_execution_control(ExecutionControl(None, cancellation)):
        with pytest.raises(ExecutionCancelled):
            manager.on_run_completed(event("Continue our conversation"))
    assert entries(dictionary) == {}

    repository.interrupt = False
    cancellation.clear()
    assert manager.on_run_completed(event("Continue our conversation")) == []
    assert entries(dictionary) == {"home.city": HOME_DESCRIPTION}
    assert repository.get(records[0].id).status == MemoryStatus.ACTIVE


def test_consent_cannot_force_a_pending_fact_into_a_key_whose_definition_changed():
    embeddings = DictionaryEmbeddings()
    dictionary = SemanticDictionary(embeddings)
    original_description = "The medication associated with the user's reported allergy."
    changed_description = "The medication the user prefers for treatment."
    llm = DictionaryLLM([[item(
        "My medicine allergy is penicillin", fact_key="health.medication",
        fact_value="penicillin", fact_description=original_description,
    )]])
    manager = MemoryManager(embeddings, extractor=LLMMemoryExtractor(llm, semantic_dictionary=dictionary))
    assert manager.on_run_completed(event("Remember My medicine allergy is penicillin")) == []
    candidate = manager.pending_candidates()[0]
    dictionary.register(
        fact_key="health.medication", description=changed_description,
        namespace="project", subject_id="alice", kind=MemoryKind.USER_FACT,
    )

    assert manager.confirm(candidate.id) is None
    proposal = manager.repository.get_proposal(candidate.id)
    assert proposal.action == MemoryAction.CONFLICT
    assert proposal.status == MemoryProposalStatus.PENDING
    with pytest.raises(MemoryProtectedError):
        manager.resolve_conflict(candidate.id, "use_candidate")

    assert manager.repository.list_records() == []
    assert manager.repository.get_proposal(candidate.id).status == MemoryProposalStatus.PENDING
    assert entries(dictionary) == {"health.medication": changed_description}


def test_dictionary_lookup_failure_leaves_approved_evidence_for_retry_instead_of_adding_it():
    class RecoveringDictionary(SemanticDictionary):
        offline = True

        def get(self, **kwargs: Any) -> Any:
            if self.offline:
                raise RuntimeError("Dictionary reads are temporarily unavailable.")
            return super().get(**kwargs)

    embeddings = DictionaryEmbeddings()
    dictionary = RecoveringDictionary(embeddings)
    manager = MemoryManager(embeddings, semantic_dictionary=dictionary)
    candidate = MemoryCandidate(
        "I live in Paris", MemoryKind.USER_FACT, namespace="project", subject_id="alice",
        source_type="user_message", explicit_user_request=True, fact_key="home.city", fact_value="Paris",
        evidence_kind=MemoryEvidenceKind.USER_STATED, metadata={"fact_description": HOME_DESCRIPTION},
    )

    with pytest.raises(RuntimeError, match="Dictionary reads"):
        manager.store_candidate(candidate)

    assert manager.repository.list_records() == []
    assert manager.repository.get_proposal(candidate.id).status == MemoryProposalStatus.EXTRACTED
    assert entries(dictionary) == {}
    dictionary.offline = False
    records = manager.resume_consolidation(namespace="project", subject_id="alice")

    assert len(records) == 1
    assert records[0].fact_key == "home.city"
    assert manager.repository.get_proposal(candidate.id).status == MemoryProposalStatus.APPLIED
    assert entries(dictionary) == {"home.city": HOME_DESCRIPTION}
