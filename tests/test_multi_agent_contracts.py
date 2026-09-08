"""A completed Worker must still satisfy its requested output structure."""

from __future__ import annotations

import json

import pytest

from agent import LLMResponse, MockLLM, ReActAgent, ToolRegistry, Usage
from agent.errors import RecoverableToolError
from agent.multi_agent.contracts import (
    MAX_OUTPUT_BYTES, apply_result_contract, parse_contract, render_instruction,
)
from agent.multi_agent.models import AgentSpec, ExecutionState, SubagentResult
from agent.multi_agent.orchestrator import MultiAgentOrchestrator
from agent.multi_agent.tools import create_leader_tools
from agent.multi_agent.registry import AgentRegistry


def _result(answer: str, *, success: bool = True) -> SubagentResult:
    return SubagentResult(
        task_id="task", agent_name="worker", success=success, answer=answer,
        stop_reason="finished" if success else "max_steps", error_type=None,
        tokens=19, steps=2, stopped_at=7.0,
        execution_state=ExecutionState.STOPPED, selection_reason="explicit role",
    )


def _json_contract():
    return parse_contract({
        "output_format": "json",
        "output_schema": {
            "type": "object", "properties": {"value": {"type": "number"}},
            "required": ["value"], "additionalProperties": False,
        },
        "success_criteria": ["The answer agrees with the original measurements."],
    })


def test_legacy_delegation_does_not_add_output_requirements():
    result = _result("An ordinary report.")
    assert parse_contract(None) is None
    assert render_instruction("task", None) == "task"
    assert apply_result_contract(result, None) is result
    assert result.to_dict()["validation"]["status"] == "not_requested"


def test_valid_output_preserves_lifecycle_and_marks_semantic_criteria_unverified():
    result = apply_result_contract(_result('{"value": 42}'), _json_contract())
    assert result.success and result.execution_success
    assert result.data == {"value": 42}
    assert result.validation["status"] == "passed"
    assert result.validation["unverified_criteria"] == ["The answer agrees with the original measurements."]
    assert result.tokens == 19 and result.steps == 2 and result.stopped_at == 7.0
    assert result.selection_reason == "explicit role"
    assert result.to_dict()["execution_state"] == "stopped"


@pytest.mark.parametrize("answer", [
    "I succeeded", '{"value":"42"}', '{}', '{"value":42,"extra":1}',
    '{"value":NaN}', '{"value":Infinity}', '{"value":1,"value":2}',
    '```json\n{"value":42}\n```',
])
def test_completed_but_invalid_output_is_not_reported_as_success(answer):
    original = _result(answer)
    result = apply_result_contract(original, _json_contract())
    assert not result.success and result.execution_success
    assert result.answer == answer
    assert result.error_type == "contract_validation"
    assert result.validation["status"] == "failed" and result.validation["errors"]
    assert original.success


def test_worker_execution_failure_is_not_reclassified_as_output_failure():
    result = apply_result_contract(_result("out of steps", success=False), _json_contract())
    assert not result.success and not result.execution_success
    assert result.stop_reason == "max_steps"
    assert result.validation["status"] == "not_checked"


@pytest.mark.parametrize("payload", [
    {"owner_id": "other"}, {"timeout_seconds": 0}, {"timeout_seconds": float("inf")},
    {"max_tokens": True}, {"allowed_tools": "calculator"},
    {"output_schema": {"type": "object"}},
    {"output_format": "json", "output_schema": {"type": "imaginary"}},
    {"output_format": "json", "output_schema": {"$ref": "https://example.invalid/schema"}},
    {"output_format": "json", "output_schema": {"$ref": "#"}},
    {"output_format": "json", "output_schema": {"type": "string", "pattern": "(a+)+$"}},
    {"output_format": "json", "output_schema": {"anyOf": [{"type": "string"}]}},
    {"allowed_tools": [], "required_tools": ["calculator"]},
])
def test_invalid_or_unbounded_contracts_are_recoverable_before_execution(payload):
    with pytest.raises(RecoverableToolError):
        parse_contract(payload)


def test_schema_keywords_in_instance_data_are_not_treated_as_schema_instructions():
    contract = parse_contract({
        "output_format": "json",
        "output_schema": {"type": "object", "const": {"$ref": "https://example.invalid/data"}},
    })
    result = apply_result_contract(_result('{"$ref":"https://example.invalid/data"}'), contract)
    assert result.success


def test_contract_and_output_depth_and_size_are_bounded():
    deep = {"type": "string"}
    for _ in range(20):
        deep = {"type": "array", "items": deep}
    with pytest.raises(RecoverableToolError):
        parse_contract({"output_format": "json", "output_schema": deep})
    with pytest.raises(RecoverableToolError):
        parse_contract({"expected_output": "x" * 40000})
    result = apply_result_contract(_result("x" * (MAX_OUTPUT_BYTES + 1)), parse_contract({}))
    assert result.validation["status"] == "failed"
    deep_answer = "[" * 40 + "1" + "]" * 40
    assert not apply_result_contract(_result(deep_answer), parse_contract({"output_format": "json"})).success


def test_contract_input_is_copied_and_absent_allowed_tools_differ_from_empty():
    source = {"required_tools": ["calculator"]}
    contract = parse_contract(source)
    source["required_tools"].append("deploy")
    assert contract.required_tools == ["calculator"]
    assert contract.allowed_tools is None
    assert parse_contract({"allowed_tools": []}).allowed_tools == []


def test_spawn_schema_exposes_nested_contract_and_keeps_legacy_arguments():
    class Runtime:
        registry = AgentRegistry()

        def spawn_subagent(self, role, task, contract=None):
            return {"role": role, "task": task, "contract": contract}

    spawn = create_leader_tools(Runtime())[0]
    schema = spawn.parameters_schema()
    assert schema["required"] == ["role", "task"]
    assert "output_schema" in schema["properties"]["contract"]["anyOf"][0]["properties"]
    assert json.loads(spawn.run("analyst", "task"))["contract"] is None
    with pytest.raises(RecoverableToolError):
        spawn.run("analyst", "task", {"owner_id": "other"})


@pytest.mark.parametrize("answer, succeeded", [('{"value": 42}', True), ('{"value":"42"}', False)])
def test_orchestrator_reports_contract_validation_without_automatic_reexecution(answer, succeeded):
    calls = []

    class WorkerLLM(MockLLM):
        def chat(self, messages, tools=None):
            calls.append(messages)
            return LLMResponse(content=answer, usage=Usage(1, 1))

    registry = AgentRegistry()
    registry.register(
        AgentSpec("analyst", "Analyzes supplied data.", capabilities=["analysis"], tool_names=[]),
        lambda: ReActAgent(llm=WorkerLLM(), tools=ToolRegistry()),
    )
    contract = _json_contract().to_dict()
    contract["required_capabilities"] = ["analysis"]
    with MultiAgentOrchestrator(registry) as orchestrator:
        with orchestrator.leader_scope():
            handle = orchestrator.spawn_subagent("auto", "Analyze supplied data.", contract)
            result = orchestrator.wait_subagents([handle["task_id"]], 2.0)[0]
    assert handle["agent_name"] == "analyst" and handle["selection_reason"]
    assert result["success"] is succeeded
    assert result["execution_success"]
    assert result["validation"]["status"] == ("passed" if succeeded else "failed")
    assert result["answer"] == answer
    assert len(calls) == 1
    assert "Delegation output requirements" in str(calls[0])


def test_invalid_contract_is_rejected_before_a_task_or_worker_is_created():
    created = []

    def factory():
        created.append(True)
        return ReActAgent(llm=MockLLM(), tools=ToolRegistry())

    registry = AgentRegistry()
    registry.register(AgentSpec("worker", "A worker."), factory)
    with MultiAgentOrchestrator(registry) as orchestrator:
        with orchestrator.leader_scope() as root:
            with pytest.raises(RecoverableToolError):
                orchestrator.spawn_subagent("worker", "task", {"timeout_seconds": -1})
            assert orchestrator.tasks_for_run(root) == []
    assert created == []


def test_auto_and_explicit_role_share_the_existing_duplicate_task_limit():
    registry = AgentRegistry()
    registry.register(
        AgentSpec("worker", "An analysis worker.", capabilities=["analysis"]),
        lambda: ReActAgent(llm=MockLLM(), tools=ToolRegistry()),
    )
    contract = {"required_capabilities": ["analysis"]}
    with MultiAgentOrchestrator(registry) as orchestrator:
        with orchestrator.leader_scope():
            orchestrator.spawn_subagent("auto", "Analyze these numbers", contract)
            with pytest.raises(RecoverableToolError, match="equivalent subagent task"):
                orchestrator.spawn_subagent("worker", "Analyze these numbers", contract)


@pytest.mark.parametrize("first_value, second_value", [("A", "a"), ("a b", "a  b")])
def test_distinct_case_or_spacing_in_output_contracts_is_not_deduplicated(first_value, second_value):
    registry = AgentRegistry()
    registry.register(
        AgentSpec("worker", "Returns the requested token."),
        lambda: ReActAgent(llm=MockLLM(), tools=ToolRegistry()),
    )
    with MultiAgentOrchestrator(registry) as orchestrator:
        with orchestrator.leader_scope() as root:
            handles = [
                orchestrator.spawn_subagent("worker", "Return the requested token.", {
                    "output_format": "json",
                    "output_schema": {"type": "string", "const": value},
                })
                for value in (first_value, second_value)
            ]
            assert handles[0]["task_id"] != handles[1]["task_id"]
            assert len(orchestrator.tasks_for_run(root)) == 2
