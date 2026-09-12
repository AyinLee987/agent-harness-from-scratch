"""Consolidation proposals must preserve scope, evidence strength, and uncertainty."""

import json
from datetime import datetime, timedelta, timezone

import pytest

from agent.errors import ControlSignal
from agent.llm import LLMResponse
from agent.memory.consolidation import ConservativeMemoryConsolidator, LLMMemoryConsolidator
from agent.memory.models import (
    MemoryAction, MemoryCandidate, MemoryEvidenceKind, MemoryKind, MemoryRecord, MemoryStatus,
)


NOW = datetime(2026, 9, 11, tzinfo=timezone.utc)


class FakeLLM:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def chat(self, messages, tools=None):
        self.calls.append((messages, tools))
        if isinstance(self.result, Exception):
            raise self.result
        raw = self.result if isinstance(self.result, str) else json.dumps(self.result)
        return LLMResponse(content=raw)


def candidate(value="Paris", **changes):
    data = dict(
        content=f"I live in {value}", kind=MemoryKind.USER_FACT,
        namespace="profile", subject_id="alice", source_type="user_message",
        fact_key="current.city", fact_value=value, observed_at=NOW,
        evidence_kind=MemoryEvidenceKind.USER_STATED,
    )
    data.update(changes)
    return MemoryCandidate(**data)


def record(value="London", **changes):
    data = dict(observed_at=NOW - timedelta(days=1))
    data.update(changes)
    return MemoryRecord.from_candidate(candidate(value, **data))


def response(action, records=(), reason="Evidence supports this relation."):
    return {"action": action, "related_record_ids": [value.id for value in records], "reason": reason}


def test_newer_explicit_same_slot_can_propose_update_without_mutating_old_fact():
    old = record()
    result = ConservativeMemoryConsolidator().decide(candidate(), [old])
    assert result.action == MemoryAction.UPDATE
    assert result.related_record_ids == [old.id]
    assert old.status == MemoryStatus.ACTIVE and old.fact_value == "London"


@pytest.mark.parametrize("changes", [
    {"observed_at": NOW - timedelta(days=1)},
    {"observed_at": NOW - timedelta(days=2)},
    {"observed_at": NOW.replace(tzinfo=None)},
    {"evidence_kind": MemoryEvidenceKind.INFERRED},
    {"evidence_kind": MemoryEvidenceKind.UNVERIFIED},
    {"metadata": {"temporal_scope": "historical"}},
    {"metadata": {"temporal_scope": "uncertain"}},
    {"metadata": {"fact_cardinality": "multi"}},
])
def test_uncertain_order_or_weaker_evidence_preserves_a_conflict(changes):
    result = ConservativeMemoryConsolidator().decide(candidate(**changes), [record()])
    assert result.action == MemoryAction.CONFLICT
    assert result.reason


def test_new_user_claim_does_not_override_verified_old_evidence():
    old = record(evidence_kind=MemoryEvidenceKind.VERIFIED)
    assert ConservativeMemoryConsolidator().decide(candidate(), [old]).action == MemoryAction.CONFLICT


def test_new_verified_evidence_can_propose_replacing_a_user_claim():
    new = candidate(evidence_kind=MemoryEvidenceKind.VERIFIED)
    assert ConservativeMemoryConsolidator().decide(new, [record()]).action == MemoryAction.UPDATE


@pytest.mark.parametrize("changes", [{"scope": "Project B"}, {"namespace": "other"}, {"subject_id": "bob"}])
def test_other_projects_and_users_never_become_conflicts(changes):
    llm = FakeLLM("must not be called")
    result = LLMMemoryConsolidator(llm).decide(candidate(), [record(**changes)])
    assert result.action == MemoryAction.ADD and result.related_record_ids == []
    assert llm.calls == []


def test_exact_and_structured_duplicates_keep_existing_evidence():
    old = record("Paris")
    assert ConservativeMemoryConsolidator().decide(candidate(), [old]).action == MemoryAction.DUPLICATE
    new = candidate(content="My current city is Paris")
    assert ConservativeMemoryConsolidator().decide(new, [old]).action == MemoryAction.DUPLICATE


@pytest.mark.parametrize("changes", [
    {"fact_key": "birth.city"},
    {"fact_value": "London"},
])
def test_identical_content_does_not_hide_incompatible_structured_interpretations(changes):
    old = record("Paris")
    new = candidate(**changes)
    assert new.content_hash() == old.content_hash
    for consolidator in (ConservativeMemoryConsolidator(), LLMMemoryConsolidator(FakeLLM("unused"))):
        result = consolidator.decide(new, [old])
        assert result.action == MemoryAction.CONFLICT
        assert result.related_record_ids == [old.id]
    assert old.fact_key == "current.city" and old.fact_value == "Paris"


def test_complete_legacy_content_still_deduplicates_without_inventing_a_fact_slot():
    old = record("Paris", fact_key="", fact_value="")
    result = ConservativeMemoryConsolidator().decide(candidate(), [old])
    assert result.action == MemoryAction.DUPLICATE
    assert old.fact_key == old.fact_value == ""


@pytest.mark.parametrize("temporal_scope", ["historical", "uncertain", "temporary", None])
def test_identical_past_or_uncertain_text_does_not_reaffirm_a_current_fact(temporal_scope):
    old = record("Paris")
    new = candidate(metadata={"temporal_scope": temporal_scope, "source_quote": "In 2020 I live in Paris"})
    result = ConservativeMemoryConsolidator().decide(new, [old])
    assert result.action == MemoryAction.CONFLICT
    assert result.related_record_ids == [old.id]
    assert old.observed_at < new.observed_at


def test_current_repetition_does_not_silently_promote_an_identical_historical_record():
    old = record("Paris", metadata={"temporal_scope": "historical", "source_quote": "In 2020 I live in Paris"})
    assert ConservativeMemoryConsolidator().decide(candidate(), [old]).action == MemoryAction.CONFLICT


def test_equal_structured_values_still_need_compatible_temporal_context():
    old = record("Paris")
    new = candidate(content="My city was Paris", metadata={"temporal_scope": "historical"})
    assert ConservativeMemoryConsolidator().decide(new, [old]).action == MemoryAction.CONFLICT


def test_same_historical_source_context_can_be_deduplicated_without_rewriting_it():
    metadata = {"temporal_scope": "historical", "source_quote": "In 2020 I lived in Paris"}
    old = record("Paris", metadata=metadata)
    new = candidate(metadata=metadata)
    result = ConservativeMemoryConsolidator().decide(new, [old])
    assert result.action == MemoryAction.DUPLICATE
    assert old.observed_at == NOW - timedelta(days=1)
    assert old.metadata["temporal_scope"] == "historical"


@pytest.mark.parametrize("quote", ["In 2021 I lived in Paris", ""])
def test_different_or_missing_historical_context_is_not_a_duplicate(quote):
    old = record("Paris", metadata={"temporal_scope": "historical", "source_quote": "In 2020 I lived in Paris"})
    new = candidate(metadata={"temporal_scope": "historical", "source_quote": quote})
    assert ConservativeMemoryConsolidator().decide(new, [old]).action == MemoryAction.CONFLICT


def test_model_duplicate_suggestion_cannot_reconcile_incompatible_temporal_context():
    old = record("Paris", fact_key="", fact_value="")
    new = candidate(content="My previous city was Paris", fact_key="", fact_value="", metadata={"temporal_scope": "historical"})
    result = LLMMemoryConsolidator(FakeLLM(response("duplicate", [old]))).decide(new, [old])
    assert result.action == MemoryAction.CONFLICT


def test_multiple_active_slot_values_are_not_silently_collapsed():
    old = [record(), record("Berlin")]
    result = ConservativeMemoryConsolidator().decide(candidate(), old)
    assert result.action == MemoryAction.CONFLICT
    assert set(result.related_record_ids) == {value.id for value in old}


def test_legacy_nearby_text_is_not_a_deterministic_conflict():
    old = record(content="I live in London and prefer tea", fact_key="", fact_value="")
    result = ConservativeMemoryConsolidator().decide(candidate(), [old])
    assert result.action == MemoryAction.ADD


@pytest.mark.parametrize("action", ["update", "duplicate"])
def test_model_cannot_replace_or_discard_one_part_of_an_unknown_old_compound(action):
    old = record(content="I live in London and prefer tea", fact_key="", fact_value="")
    llm = FakeLLM(response(action, [old]))
    result = LLMMemoryConsolidator(llm).decide(candidate(), [old])
    assert result.action == MemoryAction.CONFLICT
    assert result.related_record_ids == [old.id]
    assert old.content.endswith("prefer tea") and old.status == MemoryStatus.ACTIVE


@pytest.mark.parametrize("payload", [
    "not JSON", "[]", {"action": "update", "related_record_ids": ["foreign"], "reason": "replace it"},
    {"action": "add", "related_record_ids": [], "reason": "ok", "new_value": "invented"},
    {"action": "update", "related_record_ids": [], "reason": "missing target"},
    {"action": "conflict", "related_record_ids": [123], "reason": "bad ID"},
    {"action": "add", "related_record_ids": [], "reason": ""},
    RuntimeError("Provider failed"),
])
def test_malformed_and_foreign_model_references_remain_unresolved(payload):
    old = record(fact_key="", fact_value="")
    result = LLMMemoryConsolidator(FakeLLM(payload)).decide(candidate(), [old])
    assert result.action == MemoryAction.CONFLICT
    assert result.related_record_ids == [old.id]


def test_semantically_independent_legacy_memories_can_coexist():
    old = record(content="I prefer tea", fact_key="", fact_value="")
    llm = FakeLLM(response("add"))
    result = LLMMemoryConsolidator(llm).decide(candidate(), [old])
    assert result.action == MemoryAction.ADD
    assert llm.calls[0][1] == []


def test_inactive_records_are_not_presented_as_current_conflicts():
    old = record()
    old.status = MemoryStatus.SUPERSEDED
    llm = FakeLLM("unused")
    assert LLMMemoryConsolidator(llm).decide(candidate(), [old]).action == MemoryAction.ADD
    assert llm.calls == []


def test_candidate_set_is_bounded_and_reference_count_does_not_claim_independence():
    records = [record(str(index), fact_key="", fact_value="") for index in range(8)]
    records[0].evidence_ids = ["same", "same", "other"]
    llm = FakeLLM(response("add"))
    result = LLMMemoryConsolidator(llm, max_existing=2).decide(candidate(), records)
    assert result.action == MemoryAction.ADD
    data = json.loads(llm.calls[0][0][1]["content"])
    assert len(data["existing"]) == 2
    assert data["existing"][0]["evidence_reference_count_upper_bound"] == 2


def test_oversized_semantic_input_is_not_truncated_into_a_different_fact():
    llm = FakeLLM(response("add"))
    result = LLMMemoryConsolidator(llm, max_input_chars=20).decide(candidate(), [record(fact_key="", fact_value="")])
    assert result.action == MemoryAction.CONFLICT
    assert llm.calls == []


def test_cancellation_propagates_without_changing_the_memory_decision():
    old = record(fact_key="", fact_value="")
    with pytest.raises(ControlSignal):
        LLMMemoryConsolidator(FakeLLM(ControlSignal())).decide(candidate(), [old])
