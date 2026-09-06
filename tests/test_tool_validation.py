"""Regression tests for rejecting model arguments before tool side effects."""

from __future__ import annotations

from typing import Any, Literal, Optional, Union

import pytest

from agent import FatalToolError, LLMResponse, MockLLM, ReActAgent, RecoverableToolError, ToolCall, ToolRegistry, tool
from agent.tools import BaseTool


def test_bad_numeric_types_cannot_silently_change_a_result():
    calls = []

    @tool
    def double(value: int) -> int:
        calls.append(value)
        return value * 2

    registry = ToolRegistry([double])
    for value in ("2", True, None):
        with pytest.raises(RecoverableToolError):
            registry.dispatch("double", {"value": value})
    assert calls == []
    assert registry.dispatch("double", {"value": 2}) == "4"
    with pytest.raises(RecoverableToolError):
        double.run(value="2")
    assert calls == [2]


def test_model_can_correct_validation_error_without_ending_the_run():
    calls = []

    @tool
    def plus_one(value: int) -> int:
        calls.append(value)
        return value + 1

    class CorrectingLLM(MockLLM):
        def chat(self, messages, tools=None):
            results = [message for message in messages if message["role"] == "tool"]
            if not results:
                return LLMResponse(tool_calls=[ToolCall("bad", "plus_one", {"value": "2"})])
            if len(results) == 1:
                assert "Invalid arguments" in results[0]["content"]
                return LLMResponse(tool_calls=[ToolCall("good", "plus_one", {"value": 2})])
            return LLMResponse(content=results[-1]["content"])

    result = ReActAgent(llm=CorrectingLLM(), tools=ToolRegistry([plus_one])).run("add one")
    assert result.success
    assert result.answer == "3"
    assert calls == [2]


def test_required_extra_enum_and_nested_arguments_are_checked():
    @tool
    def total(values: list[int], mode: Literal["sum", "count"]) -> int:
        return sum(values) if mode == "sum" else len(values)

    registry = ToolRegistry([total])
    for arguments in (
        {"values": [1, 2]},
        {"values": [1, 2], "mode": "other"},
        {"values": [1, "2"], "mode": "sum"},
        {"values": [1, 2], "mode": "sum", "unexpected": 1},
    ):
        with pytest.raises(RecoverableToolError):
            registry.dispatch("total", arguments)
    assert registry.dispatch("total", {"values": [1, 2], "mode": "sum"}) == "3"


def test_optional_union_any_and_keyword_arguments_keep_their_contracts():
    @tool
    def flexible(value: Union[int, str], note: Optional[str] = None, **extras: Any) -> str:
        return str((value, note, extras))

    assert "(3, None" in flexible.run(value=3, payload={"items": [1]})
    assert "('x', None" in flexible.run(value="x", note=None)


def test_manual_schema_constraints_and_local_references_are_enforced():
    class LimitedTool(BaseTool):
        name = "limited"

        def parameters_schema(self):
            return {
                "type": "object", "required": ["values"], "additionalProperties": False,
                "$defs": {"positive": {"type": "integer", "minimum": 1}},
                "properties": {"values": {"type": "array", "minItems": 1, "maxItems": 2,
                                           "items": {"$ref": "#/$defs/positive"}}},
            }

        def run(self, values):
            return str(sum(values))

    registry = ToolRegistry([LimitedTool()])
    for values in ([], [0], [1, 2, 3]):
        with pytest.raises(RecoverableToolError):
            registry.dispatch("limited", {"values": values})
    assert registry.dispatch("limited", {"values": [1, 2]}) == "3"


def test_nonfinite_arguments_and_bad_schema_fail_before_execution():
    @tool
    def echo(value: Any) -> str:
        raise AssertionError("must not execute")

    for value in (float("nan"), float("inf"), {"nested": float("-inf")}):
        with pytest.raises(RecoverableToolError, match="finite JSON"):
            echo.run(value=value)

    class BadSchema(BaseTool):
        name = "bad"

        def parameters_schema(self):
            return {"type": "invalid-type"}

        def run(self, **kwargs):
            raise AssertionError("must not execute")

    with pytest.raises(Exception, match="invalid-type"):
        ToolRegistry([BadSchema()])


def test_schema_validation_never_fetches_remote_references():
    class RemoteSchema(BaseTool):
        name = "remote"

        def parameters_schema(self):
            return {"$ref": "https://example.invalid/schema.json"}

        def run(self, **kwargs):
            raise AssertionError("must not execute")

    with pytest.raises(ValueError, match="local JSON references"):
        ToolRegistry([RemoteSchema()])


def test_actual_tool_bug_remains_fatal():
    @tool
    def broken(value: int) -> int:
        raise TypeError("internal invariant failed")

    with pytest.raises(FatalToolError, match="internal invariant"):
        ToolRegistry([broken]).dispatch("broken", {"value": 2})



def test_variadic_tool_arguments_cannot_spoof_runtime_job_context():
    from agent.jobs import JobContext, JobRunner

    calls = []

    @tool
    def contextual(job_context=None, **extras: Any) -> str:
        calls.append(job_context)
        assert isinstance(job_context, JobContext)
        return job_context.job_id

    registry = ToolRegistry([contextual])
    with pytest.raises(RecoverableToolError, match="supplied by the runtime"):
        registry.dispatch("contextual", {"job_context": "spoofed"})
    with JobRunner(execution_mode="cooperative") as runner:
        with pytest.raises(RecoverableToolError, match="supplied by the runtime"):
            runner.submit(contextual, {"job_context": "spoofed"})
        assert calls == []
        job = runner.submit(contextual, {})
        completed = runner.await_jobs([job.job_id], 2)[0]
        assert completed.result == job.job_id
        assert len(calls) == 1


@pytest.mark.parametrize("keyword", ["$ref", "$dynamicRef"])
def test_missing_local_schema_reference_fails_at_registration(keyword):
    class MissingReference(BaseTool):
        name = "missing"

        def parameters_schema(self):
            return {"type": "object", "properties": {"value": {keyword: "#/$defs/missing"}}}

        def run(self, **kwargs):
            raise AssertionError("must not execute")

    with pytest.raises(ValueError, match="unresolved local reference"):
        ToolRegistry([MissingReference()])


def test_reference_named_instance_data_is_not_interpreted_as_a_schema_reference():
    class ReferenceData(BaseTool):
        name = "reference_data"

        def parameters_schema(self):
            return {
                "type": "object",
                "properties": {"$ref": {"type": "string"}},
                "default": {"$ref": "https://example.invalid/instance-data"},
            }

        def run(self, **kwargs):
            return kwargs["$ref"]

    registry = ToolRegistry([ReferenceData()])
    assert registry.dispatch("reference_data", {"$ref": "ordinary data"}) == "ordinary data"
