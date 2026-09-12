"""Observational probes must neither create lead nor certify their own macros."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from agent.speculation import ExecutionMode, Macro, MacroLibrary, normalize_actions
from examples.smc_inflight import GainPolicy, InflightRunner
from examples.smc_readiness import ReadinessRunner, _ReadinessSimulation, readiness_audit, readiness_metrics
from examples.smc_readiness_experiment import calibration_decision
from examples.smc_virtual import VirtualToolCost
from test_smc_virtual import CounterLLM, MESSAGES, environment


def library() -> MacroLibrary:
    actions = [{"name": "advance", "arguments": {"step": i}} for i in range(1, 4)]
    return MacroLibrary([Macro("known", normalize_actions(actions), ["r1", "r2", "r3"], 3, 3, .6)])


def options(**kwargs: Any) -> Any:
    return {"gain_policy": GainPolicy(enabled=False), "cost": VirtualToolCost(2, 100), "library": library(),
            "model_seconds": lambda role, *_: 10 if role == "actor" else 1, **kwargs}


def test_observational_probe_does_not_change_the_event_schedule() -> None:
    baseline = InflightRunner(CounterLLM(), CounterLLM(), **options()).run(MESSAGES, environment(), mode="sa")
    result = ReadinessRunner(CounterLLM(), CounterLLM(), **options()).run(MESSAGES, environment(), mode="sa")
    assert result["error"] is None
    assert result["actions"] == baseline["actions"]
    assert result["simulated"] == baseline["simulated"]
    assert result["usage"]["total_tokens"] == baseline["usage"]["total_tokens"]
    assert [(c["role"], c["virtual_start"], c["virtual_end"]) for c in result["calls"]] == [
        (c["role"], c["virtual_start"], c["virtual_end"]) for c in baseline["calls"]]
    assert all(readiness_audit(result).values())


def test_ready_macro_is_only_a_shadow_candidate_and_actor_confirms_suffix() -> None:
    result = ReadinessRunner(CounterLLM(), CounterLLM(), **options()).run(MESSAGES, environment(), mode="sa")
    metrics = readiness_metrics(result)
    assert result["macro_actions"] == 0 and result["usage"]["actor"]["calls"] == 4
    assert metrics["max_ready_depth"] == 3
    assert metrics["usable_two_step_events"] == metrics["shadow_exact_candidates"] == 2
    assert metrics["actor_tool_decisions"] == 3
    first = result["readiness"][0]
    assert first["candidate_length"] == 3
    assert first["future_checks"]["3"] == {"actor_confirmed": True, "exact_actions": True, "exact_observations": True}


def test_inflight_tool_never_counts_as_completed_lookahead() -> None:
    result = ReadinessRunner(CounterLLM(), CounterLLM(), **options(cost=VirtualToolCost(30, 100),
                            model_seconds=lambda role, *_: 1 if role == "actor" else .5)).run(MESSAGES, environment(), mode="sa")
    assert result["error"] is None and result["wait_reuses"] == 3
    metrics = readiness_metrics(result)
    assert metrics["usable_two_step_events"] == metrics["max_ready_depth"] == 0
    assert sum(e["inflight_tool_id"] is not None for e in result["readiness"]) == 3
    assert all(readiness_audit(result).values())


def test_stale_ready_branch_cannot_count_as_usable_lead() -> None:
    env = environment()
    runner = ReadinessRunner(CounterLLM(), CounterLLM(), **options())
    simulation = _ReadinessSimulation(runner, MESSAGES, env, ExecutionMode.SA, "")
    simulation._schedule(2, lambda: env.state.update(external_version=1))
    result = simulation.run()
    first = result["readiness"][0]
    assert first["ready_depth"] == 3 and first["valid_ready_depth"] == 0
    assert not first["anchor_match"] and not first["usable_two_step_lead"]
    assert result["error"] is None and env.state["external_version"] == 1
    assert all(readiness_audit(result).values())


def test_shadow_counterfactual_can_reject_a_matching_anchor() -> None:
    class DivergentActor(CounterLLM):
        def chat(self, messages: Any, tools: Any = None) -> Any:
            response = super().chat(messages, tools)
            if response.tool_calls and response.tool_calls[0].arguments["step"] == 2:
                response.tool_calls[0].name = "alternate"
            return response
    result = ReadinessRunner(DivergentActor(), CounterLLM(), **options()).run(MESSAGES, environment(), mode="sa")
    first = result["readiness"][0]
    assert first["anchor_match"] and first["candidate_length"] == 3
    assert first["future_checks"]["3"]["actor_confirmed"]
    assert not first["future_checks"]["3"]["exact_actions"]
    assert result["macro_actions"] == 0 and result["actions"][1]["name"] == "alternate"


@pytest.mark.parametrize("mode,gate,drafter", [("smc", False, CounterLLM()), ("sa", True, CounterLLM()), ("sa", False, None)])
def test_probe_rejects_configuration_that_changes_its_purpose(mode: str, gate: bool, drafter: Any) -> None:
    runner = ReadinessRunner(CounterLLM(), drafter, gain_policy=GainPolicy(enabled=gate))
    with pytest.raises(ValueError):
        runner.run(MESSAGES, environment(), mode=mode)


def test_one_favorable_repeat_is_insufficient_to_trigger_calibration() -> None:
    positive = ReadinessRunner(CounterLLM(), CounterLLM(), **options()).run(MESSAGES, environment(), mode="sa")
    negative = ReadinessRunner(CounterLLM(), CounterLLM(), **options(model_seconds=lambda *_: 1)).run(MESSAGES, environment(), mode="sa")
    baseline = ReadinessRunner(CounterLLM(), **options()).run(MESSAGES, environment())
    for run in (positive, negative, baseline):
        run["success"] = True
    config = {"repeats": 3, "minimum_usable_fraction": .05, "minimum_positive_repeats": 2}
    runs = [positive, negative, copy.deepcopy(negative), *[copy.deepcopy(baseline) for _ in range(3)]]
    assert not calibration_decision(runs[:-1], config)["complete"]
    assert not calibration_decision(runs, config)["proceed_to_calibration"]
    runs[1] = copy.deepcopy(positive)
    assert calibration_decision(runs, config)["proceed_to_calibration"]
    runs[1]["success"] = False
    assert not calibration_decision(runs, config)["proceed_to_calibration"]
