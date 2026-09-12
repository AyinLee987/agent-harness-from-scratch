"""Waiting must reuse exactly one safe tool without inventing future results."""

from __future__ import annotations

import json
from typing import Any

import pytest

from agent.speculation import ExecutionMode, Macro, MacroLibrary, normalize_actions
from examples.smc_inflight import GainPolicy, InflightRunner, compact_references, _InflightSimulation
from examples.smc_virtual import VirtualToolCost
from test_smc_virtual import CounterLLM, MESSAGES, environment


def runner(**kwargs: Any) -> InflightRunner:
    return InflightRunner(CounterLLM(), CounterLLM(), gain_policy=GainPolicy(enabled=False),
                          model_seconds=lambda role, *_: 1 if role == "actor" else .5, **kwargs)


def test_correct_inflight_tools_are_not_executed_twice(monkeypatch: Any) -> None:
    def forbidden(*args: Any) -> None:
        pytest.fail("Virtual waits cannot call sleep")
    monkeypatch.setattr("time.sleep", forbidden)
    env = environment()
    result = runner().run(MESSAGES, env, mode="sa")
    assert result["error"] is None and env.state["next"] == 4
    assert result["wait_reuses"] == result["anchor_hits"] == 3
    assert result["simulated"]["tool_invocations"] == 3
    assert result["simulated"]["tool_tokens"] == 30_000
    assert result["simulated"]["discarded_tool_tokens"] == 0
    assert result["simulated"]["elapsed_seconds"] == 92.5
    assert result["estimated_saved_seconds"] == 1.5
    assert result["usage"]["total_tokens"] == result["budget"]["spent_tokens"]
    for action in result["actions"]:
        record = next(t for t in result["tools"] if t["tool_id"] == action["tool_id"])
        assert action["virtual_committed"] >= record["virtual_end"]
        assert record["phase"] == "committed"


@pytest.mark.parametrize("mode", ["sa", "smc"])
def test_matching_does_not_wait_when_remaining_cost_exceeds_limit(mode: str) -> None:
    result = runner(max_wait_seconds=1).run(MESSAGES, environment(), mode=mode)
    assert result["error"] is None and result["wait_reuses"] == 0
    assert result["simulated"]["elapsed_seconds"] == 94
    assert result["simulated"]["tool_tokens"] == 60_000
    assert all(d["status"] == "wait_limit" for d in result["decisions"])


def test_mismatched_action_cancels_draft_without_reusing_its_effects() -> None:
    result = InflightRunner(CounterLLM(), CounterLLM("alternate"), gain_policy=GainPolicy(enabled=False),
                            model_seconds=lambda role, *_: 1 if role == "actor" else .5).run(MESSAGES, environment(), mode="smc")
    assert result["error"] is None and result["wait_reuses"] == result["anchor_hits"] == 0
    assert all(a["name"] == "advance" for a in result["actions"])
    assert all(d["status"] == "different_action" for d in result["decisions"])


def test_state_change_during_wait_rejects_stale_snapshot() -> None:
    env = environment()
    simulation = _InflightSimulation(runner(), MESSAGES, env, ExecutionMode.SA, "")
    simulation._schedule(2, lambda: env.state.update(external_version=1))
    result = simulation.run()
    assert result["error"] is None and env.state["next"] == 4
    assert env.state["external_version"] == 1
    assert result["decisions"][0]["status"] == "wait_failed"
    assert result["actions"][0]["source"] == "actor"
    assert result["simulated"]["discarded_tool_tokens"] == 10_000


def test_wait_timeout_resumes_actor_once_without_adopting_draft(monkeypatch: Any) -> None:
    original = _InflightSimulation._schedule

    def delayed(self: Any, seconds: float, callback: Any) -> None:
        if seconds == 30 and callback.__name__ == "complete":
            seconds += 10
        original(self, seconds, callback)
    monkeypatch.setattr(_InflightSimulation, "_schedule", delayed)
    result = runner().run(MESSAGES, environment(), mode="sa")
    assert result["error"] is None and len(result["actions"]) == 3
    assert all(d["status"] == "wait_timeout" for d in result["decisions"])
    assert result["wait_reuses"] == 0
    assert all(a["source"] == "actor" for a in result["actions"])


def test_waiting_still_obeys_committed_step_budget() -> None:
    result = runner(max_steps=2).run(MESSAGES, environment(), mode="smc")
    assert "BudgetExceeded" in result["error"]
    assert len(result["actions"]) == 2
    assert result["usage"]["total_tokens"] == result["budget"]["spent_tokens"]


def test_slow_model_prediction_is_not_available_before_its_response() -> None:
    result = InflightRunner(CounterLLM(), CounterLLM(), gain_policy=GainPolicy(enabled=False),
                            model_seconds=lambda role, *_: 100 if role == "drafter" else 1).run(MESSAGES, environment(), mode="sa")
    assert result["error"] is None and result["wait_reuses"] == 0
    assert result["usage"]["drafter"]["calls"] == 1
    assert result["simulated"]["elapsed_seconds"] == 94
    assert result["simulated"]["drained_seconds"] == 100


def test_low_gain_gate_stops_new_draft_requests_but_settles_started_work() -> None:
    result = InflightRunner(CounterLLM(), CounterLLM(), gain_policy=GainPolicy(warmup_decisions=1),
                            model_seconds=lambda role, *_: 1 if role == "actor" else .5).run(MESSAGES, environment(), mode="smc")
    assert result["error"] is None and len(result["gate_events"]) == 1
    assert result["gate_events"][0]["estimated_saved_fraction"] < .05
    assert result["usage"]["drafter"]["calls"] < result["usage"]["actor"]["calls"]
    assert result["usage"]["total_tokens"] == result["budget"]["spent_tokens"]
    assert len(result["actions"]) == 3


def test_short_tool_and_fast_drafter_can_still_commit_a_macro() -> None:
    skeleton = normalize_actions([{"name": "advance", "arguments": {"step": i}} for i in range(1, 4)])
    library = MacroLibrary([Macro("known", skeleton, ["r1", "r2", "r3"], 3, 3, .6)])
    result = InflightRunner(CounterLLM(), CounterLLM(), cost=VirtualToolCost(2, 100), library=library,
                            gain_policy=GainPolicy(warmup_decisions=1),
                            model_seconds=lambda role, *_: 10 if role == "actor" else 1).run(MESSAGES, environment(), mode="smc")
    assert result["error"] is None
    assert result["macro_actions"] == 2 and result["usage"]["actor"]["calls"] == 2
    assert result["simulated"]["elapsed_seconds"] == 20
    assert not result["gate_events"]
    macro_tools = [t for t in result["tools"] if t.get("confirmed_by_actor_request_id") is None and t["committed"]]
    assert len(macro_tools) == 2


def test_actor_batch_is_not_misreported_as_macro_skips() -> None:
    result = InflightRunner(CounterLLM(multi=True), CounterLLM(), gain_policy=GainPolicy(enabled=False),
                            model_seconds=lambda role, *_: 1 if role == "actor" else .5).run(MESSAGES, environment(), mode="smc")
    assert result["error"] is None and result["macro_actions"] == result["wait_reuses"] == 0
    assert len(result["actions"]) == 3 and result["simulated"]["elapsed_seconds"] == 92


def test_compact_reference_hides_old_ids_observations_and_does_not_change_actor_prompt() -> None:
    reference = compact_references([{"task_id": "ref-one", "family": "test", "actions": [
        {"name": "get_line", "arguments": {"line_id": "SECRET-OLD-ID"}, "observation": "OLD-OBSERVATION"}]}])
    assert "SECRET-OLD-ID" not in reference and "OLD-OBSERVATION" not in reference
    result = runner().run(MESSAGES, environment(), mode="sa", references=reference)
    for call in result["calls"]:
        assert ("ref-one" in json.dumps(call["messages"])) == (call["role"] == "drafter")
        assert "input_state_hash" in call


@pytest.mark.parametrize("options", [{"warmup_decisions": 0}, {"warmup_decisions": True},
                                     {"minimum_saved_fraction": float("nan")}, {"overhead_ratio": -1}])
def test_invalid_gate_configuration_is_rejected(options: Any) -> None:
    with pytest.raises(ValueError):
        GainPolicy(**options)


@pytest.mark.parametrize("wait", [-1, float("inf"), float("nan")])
def test_invalid_wait_limit_is_rejected(wait: float) -> None:
    with pytest.raises(ValueError):
        runner(max_wait_seconds=wait)
