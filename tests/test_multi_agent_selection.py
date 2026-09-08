"""Selection cannot trade away requirements or invent a winner on a tie."""

from __future__ import annotations

import pytest

from agent import LLMResponse, MockLLM, ReActAgent, ToolCall, ToolRegistry, Usage, tool
from agent.errors import RecoverableToolError
from agent.multi_agent.contracts import parse_contract
from agent.multi_agent.models import AgentSpec
from agent.multi_agent.registry import AgentRegistry
from agent.multi_agent.selection import select_agent


def _specs():
    return [
        AgentSpec(
            "researcher", "Reads source pages and evidence.",
            capabilities=["web_fetch"], aliases=["网页", "查阅来源", "fetch", "research"],
            tool_names=["fetch"], capability_tools={"web_fetch": ["fetch"]},
        ),
        AgentSpec(
            "analyst", "Performs calculations and focused analysis.",
            capabilities=["calculation", "analysis"], aliases=["计算", "分析", "calculate", "math"],
            tool_names=["calculator"], capability_tools={"calculation": ["calculator"]},
        ),
    ]


@pytest.mark.parametrize("task, expected", [
    ("请计算这些数据的总和", "analyst"), ("Calculate these totals", "analyst"),
    ("查阅来源并读取网页", "researcher"), ("Fetch the original source pages", "researcher"),
])
def test_bilingual_capabilities_choose_the_same_specialist(task, expected):
    selection = select_agent(_specs(), "auto", task)
    assert selection.agent_name == expected and selection.scores[expected] > 0


def test_requirements_filter_before_lexical_preference():
    selection = select_agent(
        _specs(), "auto", "research these calculations", parse_contract({"required_tools": ["calculator"]}),
    )
    assert selection.agent_name == "analyst"
    assert "researcher" in selection.excluded


def test_explicit_role_is_not_silently_replaced():
    selected = select_agent(_specs(), "researcher", "calculate a sum")
    assert selected.agent_name == "researcher"
    with pytest.raises(RecoverableToolError, match="does not meet requirements"):
        select_agent(_specs(), "researcher", "task", parse_contract({"required_tools": ["calculator"]}))


@pytest.mark.parametrize("specs, task, message", [
    (_specs(), "xyzzy unrecognized request", "no_match"),
    ([AgentSpec("one", "Reviews documents."), AgentSpec("two", "Reviews documents.")], "reviews documents", "ambiguous"),
    ([AgentSpec("one", "Reads sources.", enabled=False)], "reads sources", "no_match"),
    ([], "calculate", "no_match"),
])
def test_no_match_and_ambiguous_candidates_are_never_dispatched_arbitrarily(specs, task, message):
    with pytest.raises(RecoverableToolError, match=message):
        select_agent(specs, "auto", task)


def test_tool_restrictions_cannot_remove_a_required_capability_dependency():
    contract = parse_contract({"required_capabilities": ["web_fetch"], "allowed_tools": []})
    with pytest.raises(RecoverableToolError, match="no_match"):
        select_agent(_specs(), "auto", "read a webpage", contract)


def test_filler_words_and_single_chinese_characters_do_not_trigger_a_selection():
    specs = [AgentSpec("worker", "Helps with the task.", aliases=["网页"])]
    for task in ("Can you help me with this?", "页"):
        with pytest.raises(RecoverableToolError, match="no_match"):
            select_agent(specs, "auto", task)


def test_unknown_tool_inventory_does_not_satisfy_required_tools():
    with pytest.raises(RecoverableToolError, match="undeclared"):
        select_agent(
            [AgentSpec("legacy", "A worker.")], "legacy", "task",
            parse_contract({"required_tools": ["calculator"]}),
        )


def test_output_format_is_a_hard_requirement():
    with pytest.raises(RecoverableToolError, match="output format"):
        select_agent(
            [AgentSpec("text", "Reports text.", output_formats=["text"])], "text", "task",
            parse_contract({"output_format": "json"}),
        )


@tool
def calculator(expression: str) -> str:
    """Calculate a value."""
    return expression


@tool
def deploy() -> str:
    """Deploy a release."""
    raise AssertionError("Not authorized")


def _worker():
    return ReActAgent(llm=MockLLM(), tools=ToolRegistry([calculator, deploy]))


def test_prepare_limits_tools_to_server_inventory_then_request_allowlist():
    registry = AgentRegistry()
    registry.register(AgentSpec("worker", "A worker.", tool_names=["calculator"]), _worker)
    worker = registry.prepare("worker", parse_contract({"allowed_tools": ["calculator", "deploy"]}))
    assert worker.tools.names() == ["calculator"]
    empty = registry.prepare("worker", parse_contract({"allowed_tools": []}))
    assert empty.tools.names() == []


def test_prepare_rechecks_actual_tools_before_any_worker_execution():
    registry = AgentRegistry()
    registry.register(AgentSpec("worker", "A worker.", tool_names=["fetch"]), _worker)
    with pytest.raises(RecoverableToolError, match="availability changed"):
        registry.prepare("worker")


def test_disabled_worker_stays_constructible_for_setup_but_cannot_be_dispatched():
    registry = AgentRegistry()
    registry.register(AgentSpec("worker", "A worker.", enabled=False), _worker)
    assert isinstance(registry.create("worker"), ReActAgent)
    with pytest.raises(RecoverableToolError, match="unavailable"):
        registry.prepare("worker")
    assert "worker" not in registry.role_summary()


def test_model_cannot_execute_a_tool_removed_by_the_contract():
    effects = []

    @tool("deploy")
    def unsafe_deploy() -> str:
        """Publish a release."""
        effects.append("published")
        return "published"

    class EscapingLLM(MockLLM):
        def chat(self, messages, tools=None):
            assert "deploy" not in {item["function"]["name"] for item in tools or []}
            if not any(message.get("role") == "tool" for message in messages):
                return LLMResponse(
                    tool_calls=[ToolCall("forbidden", "deploy", {})], usage=Usage(1, 1),
                )
            return LLMResponse(content="The requested tool was unavailable.", usage=Usage(1, 1))

    registry = AgentRegistry()
    registry.register(
        AgentSpec("worker", "A worker.", tool_names=["calculator", "deploy"]),
        lambda: ReActAgent(llm=EscapingLLM(), tools=ToolRegistry([calculator, unsafe_deploy]), max_steps=3),
    )
    worker = registry.prepare("worker", parse_contract({"allowed_tools": ["calculator"]}))
    worker.run("Attempt the unavailable deployment tool.")
    assert effects == []
