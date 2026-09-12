"""Skills remain complete, version-bound workflow context across loop effects."""

from __future__ import annotations

import asyncio
import copy
import json

import pytest

from agent import (
    ContextCompressor, ContextIntegrityError, ExecutionContext, InMemorySkillRepository,
    LLMResponse, MockLLM, ReActAgent, ShortTermMemory, Skill, SkillContextProvider,
    SkillToolExecution, ToolCall, ToolRegistry, create_skill_tools, tool,
)
from agent.skills import SKILL_STATE_KEY
from agent.token_budget import TokenBudget


def repository(body="Preserve the exact workflow ending: END-OF-SKILL.", version="v1"):
    return InMemorySkillRepository(
        [Skill("guide", "A testing workflow", body, version),
         Skill("second-guide", "Another testing workflow", "SECOND-WORKFLOW", "v1")],
        resources={("guide", "references/checklist.md"): "0123456789",
                   ("guide", "scripts/example.py"): "raise RuntimeError('must not execute')"},
    )


class RecordingModel(MockLLM):
    def __init__(self, responses=()):
        super().__init__()
        self.responses = list(responses)
        self.calls = []

    def chat(self, messages, tools=None):
        self.calls.append(copy.deepcopy(messages))
        return self.responses.pop(0) if self.responses else LLMResponse(content="finished")


def build_agent(provider, model=None, **kwargs):
    return ReActAgent(
        llm=model or RecordingModel(), tools=ToolRegistry(create_skill_tools(provider)),
        context_providers=[provider], tool_execution=SkillToolExecution(), **kwargs,
    )


def prepared(provider):
    ctx = ExecutionContext()
    ctx.messages = [{"role": "system", "content": "Application policy."}]
    ctx.messages.extend(provider.prepare_run("current task", ctx))
    ctx.add_message("user", "Current user request", _protected_context=True)
    return ctx


def test_selected_instructions_complete_on_first_model_call_and_private_metadata_removed():
    body = "FIRST-INSTRUCTION\n" + "Relevant procedure details. " * 100 + "\nLAST-INSTRUCTION"
    provider = SkillContextProvider(repository(body), selected=["guide"])
    model = RecordingModel()
    agent = build_agent(provider, model)
    result = agent.run("Follow the selected procedure")
    assert result.success
    assert any(body in message["content"] for message in model.calls[0])
    assert all(not key.startswith("_") for message in model.calls[0] for key in message)


def test_on_demand_activation_occurs_between_tool_batches_without_duplicate_instructions():
    model = RecordingModel([
        LLMResponse(tool_calls=[
            ToolCall(id="a", name="read_skill", arguments={"skill_name": "guide"}),
            ToolCall(id="b", name="read_skill", arguments={"skill_name": "guide"}),
        ]),
        LLMResponse(content="finished"),
    ])
    result = build_agent(SkillContextProvider(repository()), model).run("Use a workflow")
    assert result.success
    assert not any("END-OF-SKILL" in msg["content"] for msg in model.calls[0])
    second = model.calls[1]
    assert sum("END-OF-SKILL" in msg.get("content", "") for msg in second) == 1
    index = next(i for i, msg in enumerate(second) if msg.get("tool_calls"))
    assert [msg["role"] for msg in second[index:index + 3]] == ["assistant", "tool", "tool"]


def test_same_provider_and_registry_do_not_leak_activation_between_runs():
    model = RecordingModel([
        LLMResponse(tool_calls=[ToolCall(id="a", name="read_skill", arguments={"skill_name": "guide"})]),
        LLMResponse(content="first"), LLMResponse(content="second"),
    ])
    agent = build_agent(SkillContextProvider(repository()), model)
    assert agent.run("first").success
    assert agent.run("second").success
    assert not any("END-OF-SKILL" in msg.get("content", "") for msg in model.calls[-1])


def test_resource_pages_only_after_activation_and_python_is_never_executed():
    provider = SkillContextProvider(repository())
    ctx = prepared(provider)
    executor = SkillToolExecution()
    registry = ToolRegistry(create_skill_tools(provider))
    with pytest.raises(Exception, match="Activate"):
        executor.execute(registry, ctx, "read_skill_resource", {
            "skill_name": "guide", "path": "scripts/example.py",
        })
    executor.execute(registry, ctx, "read_skill", {"skill_name": "guide"})
    first = json.loads(executor.execute(registry, ctx, "read_skill_resource", {
        "skill_name": "guide", "path": "references/checklist.md", "max_chars": 4,
    }))
    assert first["text"] == "0123" and first["next_offset"] == 4
    second = json.loads(executor.execute(registry, ctx, "read_skill_resource", {
        "skill_name": "guide", "path": "references/checklist.md", "offset": 4,
    }))
    assert second["text"] == "456789" and second["next_offset"] is None
    script = json.loads(executor.execute(registry, ctx, "read_skill_resource", {
        "skill_name": "guide", "path": "scripts/example.py",
    }))
    assert script["read_only"] and "must not execute" in script["text"]


@pytest.mark.parametrize("extra", [
    {"offset": -1}, {"offset": True}, {"offset": "0"},
    {"max_chars": 0}, {"max_chars": 8001}, {"max_chars": False},
    {"unexpected": "field"},
])
def test_resource_schema_rejects_bad_ranges(extra):
    provider = SkillContextProvider(repository(), selected=["guide"])
    with pytest.raises(Exception):
        SkillToolExecution().execute(
            ToolRegistry(create_skill_tools(provider)), prepared(provider),
            "read_skill_resource", {"skill_name": "guide", "path": "scripts/example.py", **extra},
        )


def test_activation_budget_is_atomic_and_duplicate_load_is_free():
    provider = SkillContextProvider(repository(), max_selected=1)
    ctx = prepared(provider)
    provider.read_skill(ctx, "guide")
    assert not json.loads(provider.read_skill(ctx, "guide"))["activated"]
    with pytest.raises(Exception, match="max_selected"):
        provider.read_skill(ctx, "second-guide")
    assert [row["name"] for row in ctx.state[SKILL_STATE_KEY]["active"]] == ["guide"]


def test_resource_count_budget_counts_distinct_files_not_pages():
    provider = SkillContextProvider(repository(), selected=["guide"], max_resource_reads=1)
    ctx = prepared(provider)
    provider.read_resource(ctx, "guide", "references/checklist.md", max_chars=2)
    provider.read_resource(ctx, "guide", "references/checklist.md", offset=2)
    with pytest.raises(Exception, match="max_resource_reads"):
        provider.read_resource(ctx, "guide", "scripts/example.py")


def test_resource_character_budget_fails_before_retaining_text():
    provider = SkillContextProvider(repository(), selected=["guide"], max_resource_chars=5)
    ctx = prepared(provider)
    with pytest.raises(Exception, match="retained resource budget"):
        provider.read_resource(ctx, "guide", "references/checklist.md")
    assert ctx.state[SKILL_STATE_KEY]["resources"] == {}


def test_catalog_and_full_instruction_budgets_are_explicit():
    with pytest.raises(ValueError, match="catalog"):
        SkillContextProvider(repository(), max_catalog_chars=100)
    provider = SkillContextProvider(repository(), selected=["guide"], max_active_chars=10)
    result = build_agent(provider).run("task")
    assert result.stop_reason == "context_integrity"


def test_protected_skill_and_system_messages_survive_both_compression_stages():
    body = "ALPHA instruction. " * 150 + "OMEGA instruction."
    provider = SkillContextProvider(repository(body), selected=["guide"])
    model = RecordingModel()
    short_term = ShortTermMemory(model, window=1, max_tokens=50)
    agent = build_agent(provider, model, short_term=short_term,
                        compressor=ContextCompressor(min_tokens=1), compress_at_fraction=0.001)
    ctx = agent._loop._prepare_context("Live user task", None)
    ctx.add_message("assistant", "old response")
    ctx.add_message("user", "Latest actual request", _protected_context=True)
    ctx.token_budget = TokenBudget(100000)
    managed, _ = agent._loop._manage_context(ctx)
    assert managed[0]["content"] == agent.system_prompt
    assert any(body in message["content"] for message in managed)
    assert any(message["content"] == "Latest actual request" for message in managed)


def test_compressor_never_modifies_protected_assistant_or_tool_messages():
    content = "First important sentence. " * 80 + "Last required sentence."
    messages = [{"role": role, "content": content, "_protected_context": True}
                for role in ("system", "assistant", "tool")]
    compressed, saved = ContextCompressor(min_tokens=1).compress_messages(messages, "First")
    assert compressed == messages and saved == 0


@pytest.mark.parametrize("mutation", ["remove", "body", "marker", "protected"])
def test_context_mutation_is_detected(mutation):
    provider = SkillContextProvider(repository(), selected=["guide"])
    ctx = prepared(provider)
    target = next(msg for msg in ctx.messages if msg.get("_context_key") == "skills:guide")
    if mutation == "remove":
        ctx.messages.remove(target)
    elif mutation == "body":
        target["content"] = "changed"
    elif mutation == "marker":
        target.pop("_context_key")
    else:
        target["_protected_context"] = False
    with pytest.raises(ContextIntegrityError):
        provider.refresh_context(ctx)


def test_checkpoint_roundtrip_restores_activation_not_new_provider_selection():
    provider = SkillContextProvider(repository(), selected=["guide"])
    agent = build_agent(provider)
    ctx = agent._loop._prepare_context("task", None)
    provider.read_resource(ctx, "guide", "references/checklist.md", max_chars=2)
    checkpoint = json.loads(json.dumps(ctx.checkpoint()))
    restored_provider = SkillContextProvider(repository(), selected=["second-guide"])
    restored = build_agent(restored_provider)._loop._prepare_context("task", checkpoint)
    assert "__preparation_error__" not in restored.state
    assert [row["name"] for row in restored.state[SKILL_STATE_KEY]["active"]] == ["guide"]
    assert json.loads(restored_provider.read_resource(
        restored, "guide", "references/checklist.md", offset=2
    ))["text"] == "23456789"


@pytest.mark.parametrize("change", ["version", "missing", "disabled", "lost_state"])
def test_resume_fails_before_model_or_pending_tools_when_skills_unavailable(change):
    provider = SkillContextProvider(repository(), selected=["guide"])
    original = build_agent(provider)
    checkpoint = original._loop._prepare_context("task", None).checkpoint()
    model = RecordingModel()
    if change == "disabled":
        agent = ReActAgent(llm=model, tools=ToolRegistry())
    else:
        next_repository = (repository(version="v2") if change == "version"
                           else InMemorySkillRepository() if change == "missing" else repository())
        agent = build_agent(SkillContextProvider(next_repository), model)
    if change == "lost_state":
        checkpoint["state"].pop(SKILL_STATE_KEY)
    result = agent.run("task", resume_from=checkpoint)
    assert result.stop_reason == "context_integrity" and not model.calls


def test_skill_execution_keeps_non_skill_dispatch_unchanged():
    @tool
    def plus_one(number: int) -> str:
        return str(number + 1)

    assert SkillToolExecution().execute(
        ToolRegistry([plus_one]), ExecutionContext(), "plus_one", {"number": 2}
    ) == "3"


def test_async_driver_uses_the_same_activation_lifecycle():
    model = RecordingModel([
        LLMResponse(tool_calls=[ToolCall(id="a", name="read_skill", arguments={"skill_name": "guide"})]),
        LLMResponse(content="finished"),
    ])
    agent = build_agent(SkillContextProvider(repository()), model)

    async def collect():
        return [event async for event in agent.aiter_run("load a workflow")]

    events = asyncio.run(collect())
    assert events[-1].kind == "run_completed"
    assert any("END-OF-SKILL" in message.get("content", "") for message in model.calls[-1])


def test_skill_wrapper_validates_non_skill_tools_and_preserves_strict_policy():
    from agent.tool_execution import BoundedToolExecution

    provider = SkillContextProvider(repository())
    executor = SkillToolExecution(BoundedToolExecution(1))
    registry = ToolRegistry(create_skill_tools(provider))
    executor.validate_registry(registry)

    @tool("read_skill_impostor")
    def custom_tool() -> str:
        return "must be classified"

    registry.register(custom_tool)
    with pytest.raises(ValueError, match="read_skill_impostor"):
        executor.validate_registry(registry)


def test_skill_wrapper_forwards_cleanup_so_workers_retain_occupied_capacity():
    class PendingExecution:
        def __init__(self):
            self.pending = True
            self.timeout = None

        def has_pending_cleanup(self):
            return self.pending

        def cleanup_pending(self, reap_timeout_seconds):
            self.timeout = reap_timeout_seconds
            self.pending = False
            return True

    fallback = PendingExecution()
    executor = SkillToolExecution(fallback)
    assert executor.has_pending_cleanup()
    assert executor.cleanup_pending(0.02)
    assert fallback.timeout == 0.02
    assert not executor.has_pending_cleanup()
    assert not SkillToolExecution().has_pending_cleanup()
    assert SkillToolExecution().cleanup_pending()


@pytest.mark.parametrize("expired", [False, True])
def test_skill_action_does_not_activate_after_worker_cancel_or_deadline(expired):
    import threading
    import time

    from agent.execution_control import DeadlineExceeded, ExecutionCancelled, ExecutionControl

    provider = SkillContextProvider(repository())
    ctx = prepared(provider)
    cancellation = threading.Event()
    if not expired:
        cancellation.set()
    ctx.state["__execution_control__"] = ExecutionControl(
        time.monotonic() + (-1 if expired else 10), cancellation,
    )
    with pytest.raises(DeadlineExceeded if expired else ExecutionCancelled):
        SkillToolExecution().execute(
            ToolRegistry(create_skill_tools(provider)), ctx,
            "read_skill", {"skill_name": "guide"},
        )
    assert ctx.state[SKILL_STATE_KEY]["active"] == []


def test_skill_action_propagates_control_and_detects_cancellation_before_return():
    import threading
    import time

    from agent.execution_control import (
        ExecutionCancelled, ExecutionControl, get_execution_control, use_execution_control,
    )

    cancellation = threading.Event()
    control = ExecutionControl(time.monotonic() + 10, cancellation)

    class CancellingProvider(SkillContextProvider):
        def read_skill(self, context, skill_name):
            assert get_execution_control() is control
            result = super().read_skill(context, skill_name)
            cancellation.set()
            return result

    provider = CancellingProvider(repository())
    ctx = prepared(provider)
    with use_execution_control(control), pytest.raises(ExecutionCancelled):
        SkillToolExecution().execute(
            ToolRegistry(create_skill_tools(provider)), ctx,
            "read_skill", {"skill_name": "guide"},
        )
    assert [row["name"] for row in ctx.state[SKILL_STATE_KEY]["active"]] == ["guide"]