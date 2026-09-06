"""A temporary tool-less reflection must not erase knowledge of recovery tools."""

from __future__ import annotations

import asyncio
import copy

import pytest

from agent import (
    ExecutionContext, FORCED_REFLECTION_PROMPT, LLMResponse, ObservationProgress,
    Pagination, ReActAgent, RecoverableToolError, ToolCall, ToolRegistry, Usage, tool,
)
from agent.state.memory import ShortTermMemory


@pytest.mark.parametrize("asynchronous", [False, True])
def test_reflection_lists_real_recovery_tools_without_calling_them_until_next_turn(asynchronous):
    effects = []

    @tool
    def primary_lookup() -> str:
        """Read the primary diagnostic source."""
        effects.append("primary")
        raise RecoverableToolError("Source temporarily unavailable")

    @tool
    def backup_lookup() -> str:
        """Read the independent verified diagnostic source."""
        effects.append("backup")
        return "verified diagnostic"

    class Model:
        def __init__(self):
            self.requests = []

        def chat(self, messages, tools=None):
            self.requests.append(copy.deepcopy({"messages": messages, "tools": tools}))
            phase = len(self.requests)
            if phase == 1:
                return LLMResponse(tool_calls=[ToolCall("first", "primary_lookup", {})], usage=Usage(10, 2))
            if phase == 2:
                assert not tools and effects == ["primary"]
                hint = messages[-1]["content"]
                assert hint.startswith(FORCED_REFLECTION_PROMPT)
                assert "only for this reflection reply" in hint
                assert '"name": "backup_lookup"' in hint
                assert "independent verified diagnostic source" in hint
                return LLMResponse(content="I will consult the independent diagnostic source next.", usage=Usage(10, 2))
            if phase == 3:
                assert any(row["function"]["name"] == "backup_lookup" for row in tools)
                return LLMResponse(tool_calls=[ToolCall("second", "backup_lookup", {})], usage=Usage(10, 2))
            assert effects == ["primary", "backup"]
            return LLMResponse(content="verified diagnostic", usage=Usage(10, 2))

    model = Model()
    agent = ReActAgent(model, ToolRegistry([primary_lookup, backup_lookup]), max_tool_retries=0)

    async def collect():
        result = None
        async for event in agent.aiter_run("Consult a reliable diagnostic source."):
            if event.kind == "run_completed":
                result = event.data["result"]
        return result

    result = asyncio.run(collect()) if asynchronous else agent.run("Consult a reliable diagnostic source.")

    assert result.success and result.answer == "verified diagnostic"
    assert len(model.requests) == 4 and effects == ["primary", "backup"]
    assert result.trajectory[1]["tool_calls"] == []


def test_reflection_reads_registry_without_invoking_selector_and_omits_completed_pagination():
    @tool
    def pages() -> str:
        """Read collection pages."""
        return '{"items":[],"next":null}'

    @tool
    def another_source() -> str:
        """Read another source."""
        return "available"

    class Selector:
        def select(self, *args, **kwargs):
            raise AssertionError("Constructing the reflection hint must not run a selector.")

    policy = ObservationProgress(pagination={"pages": Pagination()})
    agent = ReActAgent(object(), ToolRegistry([pages, another_source]),
                       tool_selector=Selector(), progress_policy=policy)
    ctx = ExecutionContext()
    policy.observe(ctx, "pages", {}, pages.run())

    hint = agent._loop._reflection_prompt(ctx)

    assert '"name": "pages"' not in hint
    assert '"name": "another_source"' in hint
    assert "routing may offer a subset" in hint


def test_large_tool_catalog_has_a_bounded_hint_with_explicit_omissions():
    functions = []
    for index in range(30):
        def read() -> str:
            return "source"
        read.__doc__ = "Read this diagnostic source. " * 100
        functions.append(tool(f"source_{index:02d}")(read))
    agent = ReActAgent(object(), ToolRegistry(functions))

    hint = agent._loop._reflection_prompt(ExecutionContext())

    assert hint.startswith(FORCED_REFLECTION_PROMPT)
    assert len(hint) <= 3000
    assert 1 <= hint.count('"name":') <= 12
    assert "Omitted" in hint and "not a complete capability list" in hint
    assert '"name": "source_29"' not in hint


def test_reflection_mentions_retained_output_reader_only_when_available():
    agent = ReActAgent(object(), ToolRegistry())
    ctx = ExecutionContext()
    assert "agent_read_tool_output" not in agent._loop._reflection_prompt(ctx)
    ctx.state["__tool_outputs__"] = {"output": {"text": "retained", "original_chars": 8}}
    assert '"name": "agent_read_tool_output"' in agent._loop._reflection_prompt(ctx)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_tool_like_reflection_is_only_a_plan_and_real_effect_requires_a_tool_call(asynchronous):
    effects = []
    state = {"staging_open": False}
    reflection = (
        '<｜DSML｜function_calls><｜DSML｜invoke name="close_staging">'
        '</｜DSML｜invoke></｜DSML｜function_calls>\n'
        + "The cleanup plan remains to be executed. " * 100
    )
    task = "Try staging the resource and clean up if validation fails."

    @tool
    def open_staging() -> str:
        """Open the local staging resource and validate it."""
        effects.append("open")
        state["staging_open"] = True
        raise RecoverableToolError("Validation failed after the staging resource was opened.")

    @tool
    def close_staging() -> str:
        """Close the local staging resource."""
        effects.append("close")
        state["staging_open"] = False
        return "staging closed"

    class Model:
        def __init__(self):
            self.requests = []

        def chat(self, messages, tools=None):
            self.requests.append(messages)
            phase = len(self.requests)
            if phase == 1:
                return LLMResponse(tool_calls=[ToolCall("open", "open_staging", {})], usage=Usage(10, 2))
            if phase == 2:
                assert not tools
                assert effects == ["open"] and state["staging_open"]
                assert messages[-1]["content"].startswith(FORCED_REFLECTION_PROMPT)
                return LLMResponse(content=reflection, usage=Usage(10, 2))
            if phase == 3:
                assert effects == ["open"] and state["staging_open"]
                assert messages[-1]["role"] == "system"
                assert "preceding reflection executed zero tools" in messages[-1]["content"]
                assert not any(m["content"].startswith(FORCED_REFLECTION_PROMPT) for m in messages)
                plans = [m["content"] for m in messages if m["content"].startswith("Unexecuted reflection plan")]
                assert len(plans) == 1 and len(plans[0]) <= 1024
                assert "<｜DSML｜function_calls>" in plans[0]
                assert [m["content"] for m in messages if m["role"] == "user"] == [task]
                return LLMResponse(tool_calls=[ToolCall("close", "close_staging", {})], usage=Usage(10, 2))
            assert effects == ["open", "close"] and not state["staging_open"]
            assert not any("Runtime execution receipt:" in m["content"] for m in messages)
            assert any(m.get("role") == "tool" and m.get("name") == "close_staging"
                       and m["content"] == "staging closed" for m in messages)
            return LLMResponse(content="The staging resource was closed after validation failed.", usage=Usage(10, 2))

    class CapturingMemory(ShortTermMemory):
        def __init__(self, llm):
            super().__init__(llm)
            self.seen = []

        def manage(self, messages):
            self.seen.append(messages)
            return messages

    model = Model()
    memory = CapturingMemory(model)
    agent = ReActAgent(model, ToolRegistry([open_staging, close_staging]),
                       short_term=memory, max_tool_retries=0)

    async def collect():
        result = None
        async for event in agent.aiter_run(task):
            if event.kind == "run_completed":
                result = event.data["result"]
        return result

    result = asyncio.run(collect()) if asynchronous else agent.run(task)

    assert result.success and effects == ["open", "close"]
    assert result.trajectory[1]["thought"] == reflection
    assert result.trajectory[1]["tool_calls"] == []
    assert result.trajectory[2]["tool_calls"][0]["name"] == "close_staging"
    assert memory.seen[1] is not memory.seen[2]
    assert memory.seen[1][-1].get("_reflection_prompt") is True
    assert all(not m.get("_reflection_prompt") for m in memory.seen[2])
    assert model.requests[1][-1]["content"].startswith(FORCED_REFLECTION_PROMPT)
