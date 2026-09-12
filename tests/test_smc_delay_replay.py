"""Latency sensitivity must use existing answers, not unobserved model behavior."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from agent.speculation import Macro, MacroLibrary, normalize_actions
from examples.smc_delay_replay import DelayReplayRunner, RecordedModel, source_references, zero_delay_matches
from examples.smc_inflight import GainPolicy
from examples.smc_readiness import ReadinessRunner
from examples.smc_virtual import VirtualToolCost
from test_smc_virtual import CounterLLM, MESSAGES, environment


def recorded_source() -> Any:
    env = environment()
    result = ReadinessRunner(CounterLLM(), CounterLLM(), gain_policy=GainPolicy(enabled=False),
                             cost=VirtualToolCost(.1, 100), model_seconds=lambda *_: .85).run(MESSAGES, env, mode="sa")
    # Unit fixtures assign known sample durations; paid records already store them.
    for call in result["calls"]:
        call["wall_seconds"] = call["virtual_end"] - call["virtual_start"]
    return result


def macro_library() -> MacroLibrary:
    actions = [{"name": "advance", "arguments": {"step": i}} for i in range(1, 4)]
    return MacroLibrary([Macro("known", normalize_actions(actions), ["r1", "r2", "r3"], 3, 3, .6)])


def test_zero_delay_reconstructs_original_decisions_usage_and_timing(monkeypatch: Any) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Replay must never use a network or sleep")
    monkeypatch.setattr("socket.create_connection", forbidden)
    monkeypatch.setattr("time.sleep", forbidden)
    source = recorded_source()
    result = DelayReplayRunner(source, cost=VirtualToolCost(.1, 100)).run(MESSAGES, environment(), mode="sa")
    assert zero_delay_matches(result, source)
    assert result["new_api_calls"] == result["new_real_model_tokens"] == 0
    assert result["usage"]["estimated"]


def test_same_added_latency_applies_to_every_actor_call_in_each_mode() -> None:
    source = recorded_source()
    sequential = DelayReplayRunner(source, actor_delay=3, cost=VirtualToolCost(.1, 100)).run(MESSAGES, environment())
    speculative = DelayReplayRunner(source, actor_delay=3, cost=VirtualToolCost(.1, 100), library=macro_library()).run(
        MESSAGES, environment(), mode="smc")
    assert sequential["error"] is speculative["error"] is None
    assert speculative["macro_actions"] == 2
    assert speculative["usage"]["actor"]["calls"] == 2
    assert sequential["usage"]["actor"]["calls"] == 4
    assert speculative["simulated"]["elapsed_seconds"] < sequential["simulated"]["elapsed_seconds"]
    for result in (sequential, speculative):
        for call in result["calls"]:
            expected = call["recorded_model_seconds"] + (3 if call["role"] == "actor" else 0)
            assert call["virtual_end"] - call["virtual_start"] == pytest.approx(expected)
        assert result["usage"]["total_tokens"] == result["budget"]["spent_tokens"]


def test_missing_state_stops_instead_of_borrowing_another_roles_answer() -> None:
    source = recorded_source()
    source["calls"] = [c for c in source["calls"] if c["role"] == "actor"]
    result = DelayReplayRunner(source).run(MESSAGES, environment(), mode="sa")
    assert "ReplayGap" in result["error"]
    assert result["replay_gap"]["role"] == "drafter"
    assert not result["calls"] and result["new_real_model_tokens"] == 0


def test_changed_prompt_is_not_silently_given_a_recorded_response() -> None:
    messages = copy.deepcopy(MESSAGES)
    messages[0]["content"] += " An additional instruction."
    result = DelayReplayRunner(recorded_source()).run(messages, environment())
    assert "ReplayGap" in result["error"] and result["replay_gap"]["role"] == "actor"


def test_ambiguous_same_context_records_are_rejected() -> None:
    source = recorded_source()
    source["calls"].append(copy.deepcopy(next(c for c in source["calls"] if c["role"] == "actor")))
    with pytest.raises(ValueError, match="ambiguous"):
        RecordedModel(source, "actor")


@pytest.mark.parametrize("delay", [-1, float("nan"), float("inf")])
def test_invalid_delays_are_rejected(delay: float) -> None:
    with pytest.raises(ValueError):
        DelayReplayRunner(recorded_source(), actor_delay=delay)


def test_source_without_reference_hints_keeps_them_absent() -> None:
    assert source_references(recorded_source()) == ""
