"""Selection cannot trade away requirements or invent a winner on a tie."""

from __future__ import annotations

from dataclasses import replace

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


def _fallback(**changes):
    spec = AgentSpec(
        "generalist", "Handles tasks across research, analysis, and calculations.",
        capabilities=["web_fetch", "calculation", "analysis"],
        aliases=["researcher", "analyst", "fetch", "calculate", "math", "网页", "计算"],
        tool_names=["fetch", "calculator"],
        capability_tools={"web_fetch": ["fetch"], "calculation": ["calculator"]},
        is_fallback=True,
    )
    return replace(spec, **changes)


@pytest.mark.parametrize("task, expected", [
    ("请计算这些数据的总和", "analyst"), ("Calculate these totals", "analyst"),
    ("查阅来源并读取网页", "researcher"), ("Fetch the original source pages", "researcher"),
])
def test_matching_fallback_never_changes_specialist_choice_or_scores(task, expected):
    baseline = select_agent(_specs(), "auto", task)
    selection = select_agent([*_specs(), _fallback()], "auto", task)
    assert selection.agent_name == expected
    assert selection.scores == baseline.scores
    assert "generalist" not in selection.scores


@pytest.mark.parametrize("specialists", [[], _specs()])
def test_unique_fallback_handles_tasks_without_a_specialist_match(specialists):
    selection = select_agent([*specialists, _fallback()], "auto", "xyzzy unrecognized request")
    assert selection.agent_name == "generalist"
    assert "fallback" in selection.reason


def test_unique_fallback_handles_tasks_without_an_eligible_specialist():
    selection = select_agent(
        [*_specs(), _fallback(tool_names=["fetch", "calculator", "deploy"])],
        "auto", "publish a release", parse_contract({"required_tools": ["deploy"]}),
    )
    assert selection.agent_name == "generalist"
    assert set(selection.excluded) == {"researcher", "analyst"}
    assert "no eligible specialist" in selection.reason


def test_fallback_does_not_displace_the_sole_specialist_satisfying_requirements():
    selection = select_agent(
        [*_specs(), _fallback()], "auto", "xyzzy unrecognized request",
        parse_contract({"required_tools": ["calculator"]}),
    )
    assert selection.agent_name == "analyst"
    assert "satisfying required capabilities/tools" in selection.reason


def test_fallback_is_used_below_the_specialist_score_threshold():
    selection = select_agent(
        [*_specs(), _fallback()], "auto", "calculations", min_score=10.0,
    )
    assert selection.agent_name == "generalist"
    assert 0 < selection.scores["analyst"] < 10.0


@pytest.mark.parametrize("changes, requirements, message", [
    ({"enabled": False}, {}, "disabled"),
    ({}, {"required_tools": ["deploy"]}, "missing tools"),
    ({}, {"required_capabilities": ["vision"]}, "missing capabilities"),
    ({"tool_names": None}, {"required_tools": ["calculator"]}, "undeclared"),
    ({"output_formats": ["text"]}, {"output_format": "json"}, "output format"),
    ({}, {"required_capabilities": ["calculation"], "allowed_tools": []}, "exceed allowed_tools"),
])
@pytest.mark.parametrize("role", ["auto", "generalist"])
def test_fallback_never_bypasses_hard_requirements(changes, requirements, message, role):
    with pytest.raises(RecoverableToolError, match=message):
        select_agent([_fallback(**changes)], role, "calculate", parse_contract(requirements))


def test_disabled_fallback_does_not_hide_a_specialist_no_match():
    with pytest.raises(RecoverableToolError, match="agent_selection.no_match"):
        select_agent([*_specs(), _fallback(enabled=False)], "auto", "xyzzy unrecognized request")


def test_explicit_fallback_is_allowed_even_when_a_specialist_matches():
    selection = select_agent(
        [*_specs(), _fallback()], "generalist", "calculate a sum",
        parse_contract({"required_tools": ["calculator"]}),
    )
    assert selection.agent_name == "generalist"
    assert selection.reason == "explicit role; requirements satisfied"


def test_matching_specialist_ambiguity_is_not_silently_replaced_by_fallback():
    specs = [
        AgentSpec("one", "Reviews documents."),
        AgentSpec("two", "Reviews documents."),
        _fallback(),
    ]
    with pytest.raises(RecoverableToolError, match="agent_selection.ambiguous: multiple Workers match"):
        select_agent(specs, "auto", "reviews documents")


@pytest.mark.parametrize("specialists", [[], _specs()])
def test_multiple_eligible_fallbacks_require_an_explicit_choice(specialists):
    specs = [*specialists, _fallback(), _fallback(name="backup")]
    with pytest.raises(RecoverableToolError, match="multiple eligible fallback Workers"):
        select_agent(specs, "auto", "xyzzy unrecognized request")
    assert select_agent(specs, "backup", "xyzzy unrecognized request").agent_name == "backup"


def test_multiple_fallbacks_do_not_interfere_with_a_matching_specialist():
    selection = select_agent(
        [*_specs(), _fallback(), _fallback(name="backup")], "auto", "calculate a sum",
    )
    assert selection.agent_name == "analyst"


def test_only_eligible_fallbacks_participate_in_fallback_ambiguity():
    selection = select_agent(
        [_fallback(), _fallback(name="backup", enabled=False)], "auto", "xyzzy unrecognized request",
    )
    assert selection.agent_name == "generalist"
    assert selection.excluded == {"backup": ["disabled"]}


@pytest.mark.parametrize("allowed_tools", [[], ["calculator"]])
def test_fallback_prepare_keeps_the_request_tool_allowlist(allowed_tools):
    registry = AgentRegistry()
    registry.register(
        AgentSpec("generalist", "General tasks.", tool_names=["calculator", "deploy"], is_fallback=True),
        _worker,
    )
    contract = parse_contract({"allowed_tools": allowed_tools})
    selection = registry.select("auto", "xyzzy unrecognized request", contract)
    worker = registry.prepare(selection.agent_name, contract)
    assert worker.tools.names() == allowed_tools


def test_agent_specs_remain_specialists_by_default():
    assert AgentSpec("worker", "A worker.").is_fallback is False


@pytest.mark.parametrize("invalid", [None, "true", 0, 1])
def test_fallback_marker_must_be_a_boolean(invalid):
    with pytest.raises(ValueError, match="AgentSpec.is_fallback must be a boolean"):
        AgentSpec("worker", "A worker.", is_fallback=invalid)


def test_role_summary_explains_fallback_preference_and_omits_disabled_roles():
    registry = AgentRegistry()
    registry.register(_specs()[1], _worker)
    registry.register(_fallback(), _worker)
    registry.register(_fallback(name="disabled_fallback", enabled=False), _worker)
    summary = registry.role_summary()
    assert "analyst: Performs calculations and focused analysis." in summary
    assert "generalist: Handles tasks across research, analysis, and calculations." in summary
    assert "Fallback role; prefer a matching specialist." in summary
    assert "disabled_fallback" not in summary
