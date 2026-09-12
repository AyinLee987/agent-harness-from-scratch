"""A sleeping actor must not stop drafting or expose its answer early."""

from __future__ import annotations

import time
from typing import Any

import pytest

from examples.smc_realtime import RealtimeRunner
from examples.smc_virtual import VirtualToolCost
from test_smc_delay_replay import macro_library
from test_smc_virtual import CounterLLM, MESSAGES, environment


@pytest.mark.parametrize("mode,actor_calls,skips", [("sequential", 4, 0), ("sa", 4, 0), ("smc", 2, 2)])
def test_actual_sleep_preserves_tools_and_macro_semantics(mode: str, actor_calls: int, skips: int) -> None:
    env = environment()
    result = RealtimeRunner(CounterLLM(), CounterLLM(), actor_sleep_seconds=.15,
                            cost=VirtualToolCost(.005, 100), library=macro_library()).run(MESSAGES, env, mode=mode)
    assert result["error"] is None and env.state["next"] == 4
    assert result["usage"]["actor"]["calls"] == actor_calls
    assert result["macro_actions"] == skips
    assert result["answer_wall_seconds"] >= .15 * actor_calls
    assert result["drained_wall_seconds"] >= result["answer_wall_seconds"]
    assert result["usage"]["total_tokens"] == result["budget"]["spent_tokens"] == len(result["calls"]) * 30
    assert result["budget"]["usage_complete"]
    for call in result["calls"]:
        assert call["virtual_end"] <= call.get("delivered_at", float("inf"))
        assert call["sleep_seconds"] >= .15 if call["role"] == "actor" else call["sleep_seconds"] == 0
    tools = {t["tool_id"]: t for t in result["tools"]}
    assert all(tools[a["tool_id"]]["virtual_end"] <= a["virtual_committed"] for a in result["actions"])


def test_drafter_advances_while_actor_is_really_asleep() -> None:
    result = RealtimeRunner(CounterLLM(), CounterLLM(), actor_sleep_seconds=.2,
                            cost=VirtualToolCost(.005, 100)).run(MESSAGES, environment(), mode="sa")
    actor = next(c for c in result["calls"] if c["role"] == "actor")
    concurrent = [c for c in result["calls"] if c["role"] == "drafter"
                  and actor["api_returned"] <= c["api_start"] < c["virtual_end"] < actor["virtual_end"]]
    assert len(concurrent) >= 2
    assert result["readiness"][0]["valid_ready_depth"] == 3


def test_mismatched_drafts_do_not_change_official_state_and_are_billed() -> None:
    env = environment()
    result = RealtimeRunner(CounterLLM(), CounterLLM("alternate"), actor_sleep_seconds=.06,
                            cost=VirtualToolCost(.001, 100)).run(MESSAGES, env, mode="smc")
    assert result["error"] is None and env.state["next"] == 4
    assert result["anchor_hits"] == result["macro_actions"] == 0
    assert all(a["name"] == "advance" for a in result["actions"])
    assert result["simulated"]["discarded_tool_tokens"] > 0
    assert result["usage"]["total_tokens"] == len(result["calls"]) * 30


def test_deadline_drains_already_sent_requests_without_executing_their_results() -> None:
    result = RealtimeRunner(CounterLLM(), actor_sleep_seconds=.1, max_wall_seconds=.02).run(MESSAGES, environment())
    assert result["error"].startswith("BudgetExceeded")
    assert not result["actions"]
    assert result["usage"]["total_tokens"] == 30 and result["budget"]["usage_complete"]
    assert result["drained_wall_seconds"] >= .1 > result["answer_wall_seconds"]
    assert not result["calls"][0]["delivered"]


@pytest.mark.parametrize("options", [{"max_steps": 2}, {"max_model_calls": 1}, {"max_tokens": 1}])
def test_explicit_limits_stop_real_requests(options: Any) -> None:
    result = RealtimeRunner(CounterLLM(), actor_sleep_seconds=0, cost=VirtualToolCost(0, 100), **options).run(MESSAGES, environment())
    assert result["error"].startswith("BudgetExceeded")
    assert len(result["actions"]) <= options.get("max_steps", 3)
    assert len(result["calls"]) <= options.get("max_model_calls", 4)


@pytest.mark.parametrize("delay", [-1, float("nan"), float("inf")])
def test_invalid_actual_sleep_is_rejected(delay: float) -> None:
    with pytest.raises(ValueError):
        RealtimeRunner(CounterLLM(), actor_sleep_seconds=delay)


def test_model_api_work_itself_overlaps_between_lanes() -> None:
    class SlowCounter(CounterLLM):
        def chat(self, *args: Any, **kwargs: Any) -> Any:
            time.sleep(.05)
            return super().chat(*args, **kwargs)
    result = RealtimeRunner(SlowCounter(), SlowCounter(), actor_sleep_seconds=.1,
                            cost=VirtualToolCost(.001, 100)).run(MESSAGES, environment(), mode="sa")
    first = {role: next(c for c in result["calls"] if c["role"] == role) for role in ("actor", "drafter")}
    assert max(c["api_start"] for c in first.values()) < min(c["api_returned"] for c in first.values())
