"""Virtual tool costs must not become sleeps, real tokens, or future results."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import pytest

from agent.errors import RecoverableToolError
from agent.llm import BaseLLM, LLMResponse, ToolCall, Usage
from agent.speculation import InMemoryToolEnvironment, Macro, MacroLibrary, normalize_actions
from agent.tools import ToolRegistry, tool
from examples.smc_virtual import VirtualRunner, VirtualToolCost


def factory(state: Dict[str, Any]) -> ToolRegistry:
    @tool
    def advance(step: int) -> str:
        """Complete one numbered step and return the next step."""
        if step != state["next"]:
            raise RecoverableToolError("Wrong step")
        state["next"] += 1
        return json.dumps({"next": state["next"]})

    @tool
    def alternate(step: int) -> str:
        """A different action with the same sandbox effect."""
        return advance.run(step=step)
    return ToolRegistry([advance, alternate])


class CounterLLM(BaseLLM):
    def __init__(self, name: str = "advance", multi: bool = False) -> None:
        self.name, self.multi = name, multi

    def chat(self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None) -> LLMResponse:
        observations = [m for m in messages if m["role"] == "tool"]
        index = json.loads(observations[-1]["content"])["next"] if observations else 1
        calls = [] if index > 3 else [ToolCall(f"call-{index}", self.name, {"step": index})]
        if self.multi and index == 1:
            calls = [ToolCall(f"call-{i}", self.name, {"step": i}) for i in range(1, 4)]
        return LLMResponse(content="Complete" if not calls else None, tool_calls=calls, usage=Usage(20, 10))

    def embed(self, text: str) -> List[float]:
        raise NotImplementedError


MESSAGES = [{"role": "system", "content": "Complete three steps"}, {"role": "user", "content": "Start"}]


def environment() -> InMemoryToolEnvironment:
    return InMemoryToolEnvironment({"next": 1}, factory, {"advance", "alternate"})


def test_thirty_seconds_and_ten_k_tokens_do_not_sleep_or_inflate_real_usage(monkeypatch: Any) -> None:
    def forbidden(*args: Any) -> None:
        pytest.fail("A virtual tool must not sleep")
    monkeypatch.setattr("time.sleep", forbidden)
    env = environment()
    result = VirtualRunner(CounterLLM(), model_seconds=lambda *args: 1).run(MESSAGES, env)
    assert result["error"] is None and env.state["next"] == 4
    assert result["simulated"]["elapsed_seconds"] == 94
    assert result["simulated"]["tool_tokens"] == 30_000
    assert result["usage"]["total_tokens"] == 120 == result["budget"]["spent_tokens"]
    assert len(result["calls"][-1]["messages"]) == 8
    assert len(json.dumps(result["messages"])) < 3_000


def test_unfinished_draft_cannot_be_reused_and_discarded_work_is_billed() -> None:
    result = VirtualRunner(CounterLLM(), CounterLLM(), model_seconds=lambda *args: 1).run(MESSAGES, environment(), mode="smc")
    assert result["anchor_hits"] == result["macro_actions"] == 0
    assert result["simulated"]["elapsed_seconds"] == 94
    assert result["simulated"]["tool_work_seconds"] == 180
    assert result["simulated"]["tool_tokens"] == 60_000
    assert result["simulated"]["discarded_tool_tokens"] == 30_000
    for action in result["actions"]:
        record = next(t for t in result["tools"] if t["tool_id"] == action["tool_id"])
        assert action["virtual_committed"] >= record["virtual_end"]


@pytest.mark.parametrize("mode, elapsed, skips", [("sequential", 46, 0), ("sa", 40, 0), ("smc", 20, 2)])
def test_virtual_dependencies_and_macro_commits(mode: str, elapsed: int, skips: int) -> None:
    skeleton = normalize_actions([{"name": "advance", "arguments": {"step": i}} for i in range(1, 4)])
    library = MacroLibrary([Macro("known", skeleton, ["reference-a", "reference-b", "reference-c"], 3, 3, .6)])
    env = environment()
    result = VirtualRunner(CounterLLM(), CounterLLM(), cost=VirtualToolCost(2, 100), library=library,
                           model_seconds=lambda role, *_: 10 if role == "actor" else 1).run(MESSAGES, env, mode=mode)
    assert result["error"] is None and env.state["next"] == 4
    assert result["simulated"]["elapsed_seconds"] == elapsed
    assert result["macro_actions"] == skips
    assert result["simulated"]["committed_tool_tokens"] == 300
    assert len({a["tool_id"] for a in result["actions"]}) == 3
    if mode == "smc":
        assert result["usage"]["actor"]["calls"] == 2
        assert result["simulated"]["tool_tokens"] == 300


def test_mismatch_discards_snapshot_without_touching_live_state() -> None:
    result = VirtualRunner(CounterLLM(), CounterLLM("alternate"), cost=VirtualToolCost(2, 100),
                           model_seconds=lambda role, *_: 10 if role == "actor" else 1).run(MESSAGES, environment(), mode="smc")
    assert result["error"] is None and result["anchor_hits"] == 0
    assert all(a["name"] == "advance" for a in result["actions"])
    assert result["simulated"]["discarded_tool_tokens"] > 0


def test_multi_tool_response_respects_sequential_dependencies() -> None:
    result = VirtualRunner(CounterLLM(multi=True), model_seconds=lambda *args: 1).run(MESSAGES, environment())
    assert result["error"] is None and result["simulated"]["elapsed_seconds"] == 92
    assert [t["virtual_start"] for t in result["tools"]] == [1, 31, 61]


def test_references_only_enter_drafter_context() -> None:
    result = VirtualRunner(CounterLLM(), CounterLLM(), model_seconds=lambda *args: 1).run(
        MESSAGES, environment(), mode="sa", references="PRIVATE_REFERENCE_MARKER")
    for call in result["calls"]:
        assert ("PRIVATE_REFERENCE_MARKER" in json.dumps(call["messages"])) == (call["role"] == "drafter")
    assert "PRIVATE_REFERENCE_MARKER" not in json.dumps(MESSAGES)


@pytest.mark.parametrize("options, expected", [({"max_steps": 2}, "steps"), ({"max_model_calls": 1}, "model calls"),
                                               ({"max_tokens": 1}, "reserve")])
def test_explicit_limits_stop_the_run(options: Dict[str, Any], expected: str) -> None:
    result = VirtualRunner(CounterLLM(), model_seconds=lambda *args: 1, **options).run(MESSAGES, environment())
    assert expected in result["error"]
    assert len(result["actions"]) <= options.get("max_steps", 3)


@pytest.mark.parametrize("seconds,tokens", [(-1, 0), (float("nan"), 0), (float("inf"), 0), (0, -1), (0, 1.2), (0, True)])
def test_invalid_simulated_costs_are_rejected(seconds: float, tokens: Any) -> None:
    with pytest.raises(ValueError):
        VirtualToolCost(seconds, tokens)


def test_zero_cost_event_queue_terminates() -> None:
    result = VirtualRunner(CounterLLM(), CounterLLM(), cost=VirtualToolCost(0, 0),
                           model_seconds=lambda *args: 0).run(MESSAGES, environment(), mode="sa")
    assert result["error"] is None and len(result["actions"]) == 3
    assert result["simulated"]["elapsed_seconds"] == 0


def test_cancelled_draft_request_still_occupies_its_model_lane() -> None:
    result = VirtualRunner(CounterLLM(), CounterLLM(),
                           model_seconds=lambda role, *_: 100 if role == "drafter" else 1).run(
        MESSAGES, environment(), mode="sa")
    assert result["error"] is None
    assert result["simulated"]["elapsed_seconds"] == 94
    assert result["simulated"]["drained_seconds"] == 100
    assert result["usage"]["drafter"]["calls"] == 1
