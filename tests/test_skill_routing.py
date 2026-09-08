"""Skill selection must survive normalization without trusting invented names."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from agent import LLMResponse, MockLLM, Usage
from agent.skills import InMemorySkillRepository, Skill
from agent.trigger.router import (
    LLMQueryRouter, Route, RunPlan, SkillSelectionError, resolve_skill_selection,
)


class _VerdictLLM(MockLLM):
    def __init__(self, payload, *, broken=False):
        super().__init__()
        self.payload = payload
        self.broken = broken
        self.calls = []

    def chat(self, messages, tools=None):
        self.calls.append((messages, tools))
        if self.broken:
            raise RuntimeError("Classifier unavailable.")
        return LLMResponse(content=json.dumps(self.payload), usage=Usage(1, 1))


def _repository():
    return InMemorySkillRepository([
        Skill(name, "Description for " + name, "Private full body " + name, "version-one")
        for name in ("alpha", "beta", "gamma", "delta", "2026-guide")
    ])


def _plan(original_task="Question", **changes):
    return replace(RunPlan(Route.DIRECT, original_task, original_task, False), **changes)


def test_router_reuses_one_call_and_sends_only_name_and_description():
    repository = _repository()
    llm = _VerdictLLM({"route": "direct", "normalized": "Question", "skill_names": ["alpha"]})
    plan = LLMQueryRouter(llm, skill_catalog=repository.list_skills()).route("Question")

    assert plan.skill_names == ["alpha"]
    assert len(llm.calls) == 1
    system = llm.calls[0][0][0]["content"]
    assert "Description for alpha" in system
    assert "Private full body" not in system
    assert "version-one" not in system
    assert llm.calls[0][1] == []


@pytest.mark.parametrize("selection", [None, "alpha", 42, {}, [None, {}, 42, "unknown"]])
def test_invalid_model_skill_fields_do_not_become_tool_authority(selection):
    llm = _VerdictLLM({"route": "direct", "normalized": "Question", "skill_names": selection})
    plan = LLMQueryRouter(llm, skill_catalog=_repository().list_skills()).route("Question")
    assert plan.skill_names == []


def test_old_router_json_without_skill_names_is_compatible():
    llm = _VerdictLLM({"route": "direct", "normalized": "Question"})
    assert LLMQueryRouter(llm, skill_catalog=_repository().list_skills()).route("Question").skill_names == []


def test_model_selection_deduplicates_filters_and_caps_names():
    llm = _VerdictLLM({
        "route": "retrieval", "normalized": "Question",
        "skill_names": ["alpha", "alpha", "missing", "beta", "gamma"],
    })
    plan = LLMQueryRouter(llm, skill_catalog=_repository().list_skills(), max_skills=2).route("Question")
    assert plan.skill_names == ["alpha", "beta"]
    assert plan.needs_retrieval


def test_catalog_char_limit_omits_whole_entries_and_rejects_unoffered_names():
    llm = _VerdictLLM({"route": "direct", "normalized": "Question", "skill_names": ["alpha"]})
    plan = LLMQueryRouter(
        llm, skill_catalog=_repository().list_skills(), max_catalog_chars=2,
    ).route("Question")
    assert "Description for" not in llm.calls[0][0][0]["content"]
    assert plan.skill_names == []


def test_explicit_selection_uses_original_question_and_takes_priority():
    plan = _plan("Use $alpha to answer the question", task="Answer the question", skill_names=["beta", "gamma"])
    resolved = resolve_skill_selection(plan, _repository(), 2)
    assert resolved.skill_names == ["alpha", "beta"]
    assert resolved.route is Route.REACT
    assert resolved.needs_retrieval is False
    assert plan.route is Route.DIRECT


def test_explicit_repeats_consume_one_selection_slot():
    result = resolve_skill_selection(_plan("$alpha and $alpha"), _repository(), 1)
    assert result.skill_names == ["alpha"]


@pytest.mark.parametrize("needs_retrieval", [False, True])
def test_skill_upgrade_never_changes_existing_retrieval_requirement(needs_retrieval):
    result = resolve_skill_selection(_plan("$alpha", needs_retrieval=needs_retrieval), _repository())
    assert result.route is Route.REACT
    assert result.needs_retrieval is needs_retrieval


def test_retrieval_route_is_not_downgraded_when_a_skill_is_selected():
    result = resolve_skill_selection(_plan("$alpha", route=Route.RETRIEVAL, needs_retrieval=True), _repository())
    assert result.route is Route.RETRIEVAL
    assert result.needs_retrieval


def test_unknown_explicit_skill_fails_instead_of_falling_back_to_another():
    with pytest.raises(SkillSelectionError, match="missing"):
        resolve_skill_selection(_plan("$missing", skill_names=["alpha"]), _repository())


def test_excess_explicit_skills_fail_instead_of_silently_truncating():
    with pytest.raises(SkillSelectionError, match="at most 2"):
        resolve_skill_selection(_plan("$alpha $beta $gamma"), _repository(), 2)


def test_disabled_skills_preserve_existing_dollar_text_behavior():
    plan = resolve_skill_selection(_plan("$missing", skill_names=["alpha"]), None)
    assert plan.route is Route.DIRECT
    assert plan.skill_names == []


def test_a_router_outage_still_honors_explicit_skills():
    llm = _VerdictLLM({}, broken=True)
    routed = LLMQueryRouter(llm, skill_catalog=_repository().list_skills()).route("Use $alpha")
    result = resolve_skill_selection(routed, _repository())
    assert result.skill_names == ["alpha"]
    assert result.route is Route.REACT
    assert result.task == "Use $alpha"


def test_numeric_prefix_skill_names_work_without_treating_currency_as_a_skill():
    result = resolve_skill_selection(_plan("Use $2026-guide with a budget of $100"), _repository())
    assert result.skill_names == ["2026-guide"]


def test_plain_conversation_without_a_skill_stays_direct():
    result = resolve_skill_selection(_plan("Hello"), _repository())
    assert result.route is Route.DIRECT
    assert result.skill_names == []
