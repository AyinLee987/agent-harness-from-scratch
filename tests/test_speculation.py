"""Guard isolation, macro acceptance and accounting without provider calls."""

from __future__ import annotations

import copy
import json
import threading

import pytest

from agent.llm import LLMResponse, MockLLM, ToolCall, Usage
from agent.speculation import (
    ExecutionMode, InMemoryToolEnvironment, Macro, MacroLibrary, SpeculativeRunner,
    beta_lower_bound, normalize_actions,
)
from agent.tools import ToolRegistry, tool
from examples.smc_experiment import overlap, retrieve_references
from examples.smc_tasks import build_tasks, grade, initial_state, make_environment


def _registry(state):
    @tool
    def advance(value: int) -> str:
        """Append one value to the isolated sequence."""
        state["values"].append(value)
        return json.dumps(state["values"])

    @tool
    def alternate(value: int) -> str:
        """Append through an alternative authoritative action."""
        state["values"].append(value)
        return json.dumps(state["values"])

    return ToolRegistry([advance, alternate])


def _environment():
    return InMemoryToolEnvironment({"values": []}, _registry, {"advance", "alternate"})


def _actions():
    return [{"name": "advance", "arguments": {"value": index}} for index in range(1, 5)]


class _CountingLLM(MockLLM):
    max_output_tokens = 32

    def __init__(self, *, actor=False, gate=None, diverge=False):
        self.actor, self.gate, self.diverge = actor, gate, diverge

    def chat(self, messages, tools=None):
        count = sum(m["role"] == "tool" for m in messages)
        if self.gate:
            if not self.actor and count == 3:
                self.gate.set()
            if self.actor and count == 0:
                assert self.gate.wait(5), "Drafter did not fill its first three steps"
        usage = Usage(100, 10)
        if count >= 4:
            return LLMResponse(content="done", usage=usage)
        name = "alternate" if self.diverge and count == 0 else "advance"
        return LLMResponse(tool_calls=[ToolCall(f"call-{count}", name, {"value": count + 1})], usage=usage)


def _run(mode, *, diverge=False, max_steps=10, library=None):
    gate = threading.Event() if mode != ExecutionMode.SEQUENTIAL else None
    actor = _CountingLLM(actor=True, gate=gate, diverge=diverge)
    drafter = _CountingLLM(gate=gate)
    environment = _environment()
    if library is None:
        library = MacroLibrary([Macro("m1", normalize_actions(_actions()[:3]), ["r1", "r2", "r3"], 3, 3, 0.56)])
    runner = SpeculativeRunner(actor, drafter, library=library, max_steps=max_steps)
    result = runner.run([{"role": "system", "content": "Advance to four."}], environment, mode=mode)
    return result, environment


def test_fork_mutations_are_isolated_until_atomic_adoption():
    live = _environment()
    before = live.fingerprint()
    fork = live.fork()
    fork.execute(ToolCall("x", "advance", {"value": 1}))
    assert live.state["values"] == []
    assert live.adopt(fork, before)
    assert live.state["values"] == [1]
    fork.execute(ToolCall("x", "advance", {"value": 2}))
    assert live.state["values"] == [1]


def test_stale_snapshot_cannot_overwrite_new_live_effects():
    live = _environment()
    before, fork = live.fingerprint(), live.fork()
    fork.execute(ToolCall("x", "advance", {"value": 1}))
    live.execute(ToolCall("y", "advance", {"value": 9}))
    assert not live.adopt(fork, before)
    assert live.state["values"] == [9]


def test_unknown_and_invalid_calls_cannot_speculate():
    live = _environment()
    assert not live.can_speculate(ToolCall("x", "send_email", {}))
    assert not live.can_speculate(ToolCall("x", "advance", "broken json"))
    assert not live.can_speculate(ToolCall("x", "advance", {"value": "not an integer"}))


def test_snapshot_from_different_tool_contract_is_rejected():
    live = _environment()
    other = InMemoryToolEnvironment({"values": [99]}, lambda state: _registry(state), {"advance"})
    assert not live.adopt(other, live.fingerprint())


def test_normalization_preserves_id_binding_and_semantic_constants():
    actions = [{"name": "x", "arguments": {"line_id": "L1", "enabled": True}},
               {"name": "y", "arguments": {"line_id": "L1", "gb": 4}}]
    equivalent = copy.deepcopy(actions)
    for a in equivalent:
        a["arguments"]["line_id"] = "L9"
    assert normalize_actions(actions) == normalize_actions(equivalent)
    equivalent[1]["arguments"]["line_id"] = "L10"
    assert normalize_actions(actions) != normalize_actions(equivalent)
    equivalent = copy.deepcopy(actions)
    equivalent[0]["arguments"]["enabled"] = False
    assert normalize_actions(actions) != normalize_actions(equivalent)


def test_beta_lower_bound_matches_closed_form_for_perfect_labels():
    assert beta_lower_bound(4, 4) == pytest.approx(0.1 ** (1 / 5))
    assert beta_lower_bound(0, 4) == pytest.approx(1 - 0.9 ** (1 / 5))
    assert beta_lower_bound(3, 4) < beta_lower_bound(4, 4)


def test_frequent_patterns_without_drafter_evidence_are_rejected():
    traces = [{"task_id": f"r{i}", "success": True, "actions": _actions()} for i in range(4)]
    assert MacroLibrary.mine(traces, []).macros == []
    labels = [{"task_id": t["task_id"], "start": 0, "reference": _actions(), "predicted": _actions()} for t in traces]
    assert MacroLibrary.mine(traces, labels).macros
    for label in labels:
        label["predicted"] = []
    assert MacroLibrary.mine(traces, labels).macros == []


def test_duplicate_labels_do_not_inflate_reliability():
    traces = [{"task_id": f"r{i}", "success": True, "actions": _actions()} for i in range(4)]
    label = {"task_id": "r0", "start": 0, "reference": _actions(), "predicted": _actions()}
    assert MacroLibrary.mine(traces, [label] * 20).macros == []


def test_macro_can_align_with_history_suffix_but_must_skip_enough_calls():
    library = MacroLibrary([Macro("m", normalize_actions(_actions()), ["r"], 4, 4, 0.6)])
    assert library.select(_actions()[:1], _actions()[1:], min_skipped=2) == (3, "m")
    assert library.select(_actions()[:2], _actions()[2:], min_skipped=2) == (1, None)


@pytest.mark.parametrize("mode", list(ExecutionMode))
def test_all_modes_preserve_official_state_and_count_both_roles(mode):
    run, env = _run(mode)
    assert run["error"] is None
    assert env.state["values"] == [1, 2, 3, 4]
    usage = run["usage"]
    assert usage["total_tokens"] == sum(usage[r]["total_tokens"] for r in ("actor", "drafter"))
    assert usage["total_tokens"] == run["budget"]["spent_tokens"]
    if mode == ExecutionMode.SMC:
        assert run["skipped_actor_calls"] >= 2
        assert usage["actor"]["calls"] < 5
    else:
        assert run["skipped_actor_calls"] == 0
        assert usage["actor"]["calls"] == 5


def test_anchor_mismatch_discards_draft_effects_and_charges_wasted_tokens():
    run, env = _run(ExecutionMode.SMC, diverge=True)
    assert env.state["values"] == [1, 2, 3, 4]
    assert run["actions"][0]["name"] == "alternate"
    assert run["actions"][0]["source"] == "actor"
    assert run["usage"]["discarded_draft_tokens"] >= 330


def test_step_budget_bounds_final_state_in_speculative_mode():
    env = _environment()
    runner = SpeculativeRunner(_CountingLLM(actor=True), _CountingLLM(), max_steps=2)
    run = runner.run([{"role": "system", "content": "Advance"}], env, mode=ExecutionMode.SMC)
    assert len(run["actions"]) == 2
    assert env.state["values"] == [1, 2]
    assert run["error"] is not None


def test_drafter_multi_call_responses_execute_and_commit_in_order():
    gate = threading.Event()

    class BatchDrafter(_CountingLLM):
        def chat(self, messages, tools=None):
            count = sum(m["role"] == "tool" for m in messages)
            if count == 0:
                return LLMResponse(tool_calls=[ToolCall(f"batch-{n}", "advance", {"value": n})
                                                for n in (1, 2, 3)], usage=Usage(100, 30))
            gate.set()
            return super().chat(messages, tools)

    env = _environment()
    library = MacroLibrary([Macro("m", normalize_actions(_actions()[:3]), ["r"], 3, 3, 0.56)])
    runner = SpeculativeRunner(_CountingLLM(actor=True, gate=gate), BatchDrafter(), library=library)
    run = runner.run([{"role": "system", "content": "Advance"}], env, mode=ExecutionMode.SMC)
    assert run["error"] is None
    assert env.state["values"] == [1, 2, 3, 4]
    assert run["skipped_actor_calls"] == 2
    assert run["usage"]["total_tokens"] == run["budget"]["spent_tokens"]


def test_token_budget_stops_before_an_unaffordable_provider_call():
    env = _environment()
    runner = SpeculativeRunner(_CountingLLM(actor=True), max_tokens=10)
    run = runner.run([{"role": "system", "content": "Advance"}], env)
    assert env.state["values"] == []
    assert run["error"] == "BudgetExceeded"
    assert run["usage"]["total_tokens"] == 0


def test_references_are_disjoint_and_retrieval_excludes_self_and_test_tasks():
    tasks = build_tasks()
    assert len([t for t in tasks if t["split"] == "reference"]) == 20
    assert len([t for t in tasks if t["split"] == "test"]) == 5
    assert len({t["customer_name"] for t in tasks}) == 25
    traces = [{**t, "success": True, "actions": _actions()} for t in tasks]
    selected = retrieve_references(tasks[0], traces)
    assert len(selected) == 2
    assert all(t["split"] == "reference" and t["task_id"] != tasks[0]["task_id"] for t in selected)
    assert overlap(_actions(), traces)["length"] == 4


def test_all_telecom_environments_fork_without_external_effects():
    for task in build_tasks():
        env = make_environment(task)
        fork = env.fork()
        assert len(env.schemas()) == 15
        fork.execute(ToolCall("c", "lookup_customer", {"customer_name": task["customer_name"]}))
        assert env.state == initial_state(task)
        assert len(fork.state["audit"]) == 1


@pytest.mark.parametrize("corruption", ["other_device", "extra_purchase", "missing_verification"])
def test_telecom_grader_rejects_wrong_effects_even_with_a_successful_final_answer(corruption):
    task = build_tasks()[0]
    env = make_environment(task)
    steps = [
        ("lookup_customer", {"customer_name": "Customer-001"}),
        ("list_lines", {"customer_id": "C-31"}),
        ("get_line", {"line_id": "L-17"}),
        ("inspect_device", {"device_id": "D-23"}),
        ("set_mobile_data", {"device_id": "D-23", "enabled": True}),
        ("check_service", {"line_id": "L-17"}),
    ]
    actions = [{"name": name, "arguments": args, "observation": env.execute(ToolCall(str(i), name, args))}
               for i, (name, args) in enumerate(steps)]
    run = {"answer": "Successfully completed", "error": None, "actions": actions}
    assert grade(task, run, env.state) == (True, [])
    if corruption == "other_device":
        env.state["devices"]["D-other-1"]["mobile_data"] = False
    elif corruption == "extra_purchase":
        env.state["purchases"].append({"line_id": "L-17", "addon_id": "A-2"})
    else:
        run["actions"] = actions[:-1]
    assert grade(task, run, env.state)[0] is False
