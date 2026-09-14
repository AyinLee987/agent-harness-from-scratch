"""Atomic extraction must retain user provenance across model failure modes."""

import json

import pytest

from agent.errors import ControlSignal
from agent.llm import LLMResponse, Usage
from agent.memory.extraction import LLMMemoryExtractor
from agent.memory.models import MemoryDecision, MemoryEvidenceKind, RunCompletedEvent
from agent.memory.policy import DefaultMemoryPolicy
from agent.token_budget import TokenBudget, budget_scope


class FakeLLM:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []
        self.output_limits = []

    def chat(self, messages, tools=None):
        self.calls.append((messages, tools))
        if isinstance(self.payload, Exception):
            raise self.payload
        text = self.payload if isinstance(self.payload, str) else json.dumps(self.payload)
        return LLMResponse(content=text, usage=Usage(20, 10))

    def chat_with_budget(self, messages, tools=None, *, max_output_tokens):
        self.output_limits.append(max_output_tokens)
        return self.chat(messages, tools=tools)


def event(task="Remember I prefer Python and I live in Paris."):
    return RunCompletedEvent(
        run_id="run1", task=task, answer="Assistant claims the user lives in Tokyo.",
        success=True, stop_reason="answered", namespace="project", subject_id="alice",
        messages=[{"role": "assistant", "content": "I live in Tokyo."}],
    )


def item(content="I prefer Python", **changes):
    value = {
        "content": content, "kind": "user_preference", "fact_key": "preferred.language",
        "fact_value": "Python", "scope": "global", "source_quote": content,
        "evidence_kind": "user_stated", "temporal_scope": "current",
    }
    value.update(changes)
    return value


def test_atomic_facts_keep_quotes_ownership_and_one_budgeted_call():
    llm = FakeLLM({"candidates": [item(), item(
        "I live in Paris", kind="user_fact", fact_key="current.city", fact_value="Paris",
    )]})
    budget = TokenBudget(12000)
    with budget_scope(budget):
        result = LLMMemoryExtractor(llm).extract(event())
    assert len(result) == 2
    assert [value.fact_key for value in result] == ["preferred.language", "current.city"]
    assert all(value.namespace == "project" and value.subject_id == "alice" for value in result)
    assert all(value.evidence_kind == MemoryEvidenceKind.USER_STATED for value in result)
    assert all(value.observed_at.tzinfo is not None for value in result)
    assert result[0].metadata["source_quote"] == "I prefer Python"
    assert result[0].source_ref == "run:run1:task"
    assert len(llm.calls) == len(llm.output_limits) == 1
    assert llm.calls[0][1] == []
    assert "Tokyo" not in json.dumps(llm.calls)
    assert budget.total_tokens == 30


@pytest.mark.parametrize("payload", [
    "not JSON", "[]", '{"candidates":[],"candidates":[]}',
    {"candidates": [item(namespace="foreign")]},
    {"candidates": [item(source_quote="I live in Tokyo")]},
    {"candidates": [item(content="I prefer Ruby", source_quote="I prefer Python")]},
    {"candidates": [item(fact_value="Ruby")]},
    {"candidates": [item(evidence_kind="verified")]},
    {"candidates": [item(scope="unknown-project")]},
    {"candidates": [item(temporal_scope="forever")]},
    {"candidates": [item(content=123)]},
    RuntimeError("Provider failure"),
])
def test_invalid_or_fabricated_extraction_falls_back_to_original_explicit_request(payload):
    result = LLMMemoryExtractor(FakeLLM(payload)).extract(event())
    assert len(result) == 1
    assert result[0].content == "I prefer Python and I live in Paris."
    assert result[0].fact_key == result[0].fact_value == ""
    assert result[0].metadata["extraction_fallback"] is True
    assert result[0].evidence_kind == MemoryEvidenceKind.USER_STATED


def test_optional_inference_is_labeled_and_never_takes_assistant_verification():
    llm = FakeLLM({"candidates": [item(evidence_kind="inferred")]})
    assert LLMMemoryExtractor(llm).extract(event("I prefer Python")) == []
    assert llm.calls == []
    result = LLMMemoryExtractor(llm, explicit_only=False).extract(event("I prefer Python"))
    assert result[0].evidence_kind == MemoryEvidenceKind.INFERRED
    assert result[0].source_type == "model_inference"
    assert not result[0].explicit_user_request
    assert result[0].verification_status == MemoryEvidenceKind.INFERRED.value
    assert DefaultMemoryPolicy().decide(result[0]) == MemoryDecision.SKIP


def test_explicit_only_does_not_expand_the_user_requested_evidence_span():
    task = "I prefer Python. Remember I live in Paris."
    result = LLMMemoryExtractor(FakeLLM({"candidates": [item()]})).extract(event(task))
    assert len(result) == 1
    assert result[0].content == "I live in Paris."
    assert result[0].metadata["extraction_fallback"]


def test_optional_extraction_does_not_borrow_permission_from_another_fact():
    task = "I prefer Python. Remember I live in Paris."
    payload = {"candidates": [item(), item(
        "I live in Paris", kind="user_fact", fact_key="current.city", fact_value="Paris",
    )]}
    result = LLMMemoryExtractor(FakeLLM(payload), explicit_only=False).extract(event(task))
    assert len(result) == 2
    assert not result[0].explicit_user_request
    assert result[1].explicit_user_request
    policy = DefaultMemoryPolicy()
    assert policy.decide(result[0]) == MemoryDecision.REQUIRE_CONFIRMATION
    assert policy.decide(result[1]) == MemoryDecision.PERSIST


@pytest.mark.parametrize("task", ["Don't remember I live in Paris", "不要记住我的住址"])
def test_negative_memory_requests_never_fall_back_to_positive_opt_in(task):
    llm = FakeLLM("malformed")
    assert LLMMemoryExtractor(llm).extract(event(task)) == []
    assert LLMMemoryExtractor(llm, explicit_only=False).extract(event(task)) == []
    assert llm.calls == []


@pytest.mark.parametrize("task", [
    "Remember my password is hunter2", "记住我的密钥是 abcdef",
    "Remember sk-abcdefghijklmnopqrstuvwxyz", "Remember Bearer abcdefghijklmnop",
])
def test_credentials_never_reach_model_or_fallback(task):
    llm = FakeLLM({"candidates": []})
    assert LLMMemoryExtractor(llm).extract(event(task)) == []
    assert llm.calls == []


def test_bounded_input_is_skipped_without_turning_a_truncated_clause_into_memory():
    llm = FakeLLM({"candidates": []})
    assert LLMMemoryExtractor(llm, max_input_chars=10).extract(event()) == []
    assert llm.calls == []


def test_excess_candidates_and_oversized_output_use_safe_fallback():
    llm = FakeLLM({"candidates": [item(), item()]})
    result = LLMMemoryExtractor(llm, max_candidates=1).extract(event())
    assert result[0].metadata["extraction_fallback"]
    oversized = FakeLLM(" " * 20000)
    assert LLMMemoryExtractor(oversized).extract(event())[0].metadata["extraction_fallback"]


def test_duplicate_extracted_spans_do_not_create_repeated_evidence():
    result = LLMMemoryExtractor(FakeLLM({"candidates": [item(), item()]})).extract(event())
    assert len(result) == 1


def test_historical_evidence_cannot_supply_a_current_replacement_slot():
    task = "Remember I preferred Python in 2019."
    raw = item("I preferred Python in 2019", temporal_scope="historical")
    result = LLMMemoryExtractor(FakeLLM({"candidates": [raw]})).extract(event(task))
    assert result[0].fact_key == result[0].fact_value == ""
    assert result[0].metadata["temporal_scope"] == "historical"


def test_explicit_project_scope_requires_a_verbatim_qualifier():
    text = "For Project Atlas I prefer Python"
    raw = item(text, scope="Project Atlas")
    result = LLMMemoryExtractor(FakeLLM({"candidates": [raw]})).extract(event("Remember " + text))
    assert result[0].scope == "Project Atlas"
    assert result[0].namespace == "project"


def test_failed_run_and_empty_learning_do_not_create_memories():
    llm = FakeLLM({"candidates": []})
    failed = event()
    failed.success = False
    assert LLMMemoryExtractor(llm).extract(failed) == []
    assert llm.calls == []
    assert LLMMemoryExtractor(llm).extract(event()) == []


def test_cancellation_is_not_converted_into_a_fallback_write():
    with pytest.raises(ControlSignal):
        LLMMemoryExtractor(FakeLLM(ControlSignal())).extract(event())


@pytest.mark.parametrize("kwargs", [{"max_candidates": 0}, {"max_input_chars": -1}, {"explicit_only": "yes"}])
def test_invalid_configuration_fails_before_model_calls(kwargs):
    with pytest.raises(ValueError):
        LLMMemoryExtractor(FakeLLM({}), **kwargs)
