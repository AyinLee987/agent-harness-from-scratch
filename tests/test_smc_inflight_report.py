"""Diagnostics must not label macro self-agreement or stale state as accuracy."""

from __future__ import annotations

import copy

from agent.speculation import Macro, MacroLibrary, normalize_actions
from examples.smc_inflight import GainPolicy, InflightRunner
from examples.smc_inflight_report import decision_context, prediction_metrics
from examples.smc_virtual import VirtualToolCost
from test_smc_virtual import CounterLLM, MESSAGES, environment


def test_pairing_ignores_provider_ids_but_preserves_observations() -> None:
    call = {"input_state_hash": "s", "messages": [*MESSAGES, {"role": "assistant", "content": None,
            "tool_calls": [{"id": "a", "function": {"name": "inspect", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "a", "content": "ok"}]}
    draft = copy.deepcopy(call)
    draft["messages"].insert(0, {"role": "system", "content": "Reference templates"})
    draft["messages"][-2]["tool_calls"][0]["id"] = "b"
    draft["messages"][-1]["tool_call_id"] = "b"
    assert decision_context(call) == decision_context(draft)
    draft["messages"][-1]["content"] = "different observation"
    assert decision_context(call) != decision_context(draft)


def test_matching_windows_are_scored_only_when_actor_confirmed() -> None:
    result = InflightRunner(CounterLLM(), CounterLLM(), gain_policy=GainPolicy(enabled=False),
                            model_seconds=lambda role, *_: 1 if role == "actor" else .5).run(MESSAGES, environment(), mode="sa")
    metrics = prediction_metrics(result)
    assert metrics["tool_pairs"] == metrics["first_action_matches"] == 3
    assert metrics["multi_step"]["2"] == {"eligible": 2, "matched": 2, "unverified_macro_windows": 0}
    assert metrics["multi_step"]["4"]["eligible"] == 0


def test_unconfirmed_macro_does_not_become_its_own_accuracy_evidence() -> None:
    skeleton = normalize_actions([{"name": "advance", "arguments": {"step": i}} for i in range(1, 4)])
    library = MacroLibrary([Macro("known", skeleton, ["r1", "r2", "r3"], 3, 3, .6)])
    result = InflightRunner(CounterLLM(), CounterLLM(), cost=VirtualToolCost(2, 100), library=library,
                            model_seconds=lambda role, *_: 10 if role == "actor" else 1).run(MESSAGES, environment(), mode="smc")
    metrics = prediction_metrics(result)
    assert result["macro_actions"] == 2
    assert metrics["multi_step"]["2"]["eligible"] == 0
    assert metrics["multi_step"]["2"]["unverified_macro_windows"] == 1


def test_different_state_or_history_cannot_be_paired() -> None:
    result = InflightRunner(CounterLLM(), CounterLLM(), gain_policy=GainPolicy(enabled=False),
                            model_seconds=lambda role, *_: 1 if role == "actor" else .5).run(MESSAGES, environment(), mode="sa")
    for call in result["calls"]:
        if call["role"] == "drafter":
            call["input_state_hash"] = "different"
    metrics = prediction_metrics(result)
    assert metrics["paired"] == metrics["tool_pairs"] == 0
    assert metrics["unpaired_draft_calls"] == result["usage"]["drafter"]["calls"]
