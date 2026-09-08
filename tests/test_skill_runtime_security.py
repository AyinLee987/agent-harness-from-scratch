"""Deployment changes and damaged checkpoints must not bypass Skill policy."""

from __future__ import annotations

import copy
import json
from typing import Any, Dict, List, Optional

import pytest

from agent.errors import RecoverableToolError
from agent.llm import LLMResponse, MockLLM
from agent.skills import InMemorySkillRepository, Skill, SkillContextProvider, SkillToolExecution, create_skill_tools
from agent.skills.runtime import SKILL_STATE_KEY
from agent.state.context import ExecutionContext
from agent.tools import ToolRegistry, tool
from agent.trigger.react_loop import PENDING_TOOLS_STATE_KEY, ReActLoop


class _RecordingLLM(MockLLM):
    def __init__(self) -> None:
        super().__init__()
        self.calls: List[List[Dict[str, Any]]] = []

    def chat(self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None) -> LLMResponse:
        self.calls.append(copy.deepcopy(messages))
        return LLMResponse(content="Finished safely.")


def _repository(version: str = "v1") -> InMemorySkillRepository:
    return InMemorySkillRepository(
        [Skill("medical-evidence", "Evidence workflow", "UNIQUE_PROCEDURE: cite sources.", version)],
        {("medical-evidence", "references/guide.md"): "Read-only evidence guidance."},
    )


def _checkpoint() -> Dict[str, Any]:
    provider = SkillContextProvider(_repository(), selected=["medical-evidence"])
    loop = ReActLoop(_RecordingLLM(), ToolRegistry(), context_providers=[provider])
    return copy.deepcopy(loop._prepare_context("Original user task", None).checkpoint())


@pytest.mark.parametrize("damage", ["manifest-missing", "manifest-empty", "state-and-manifest-missing"])
def test_orphaned_skill_checkpoint_is_rejected_when_feature_disabled(damage: str):
    checkpoint = _checkpoint()
    if damage == "manifest-empty":
        checkpoint["state"]["__context_provider_keys__"] = []
    else:
        checkpoint["state"].pop("__context_provider_keys__")
    if damage == "state-and-manifest-missing":
        checkpoint["state"].pop(SKILL_STATE_KEY)
    model = _RecordingLLM()
    result = ReActLoop(model, ToolRegistry()).run("resume", resume_from=checkpoint)
    assert result.stop_reason == "context_integrity"
    assert model.calls == []


@pytest.mark.parametrize("provider_enabled", [False, True])
def test_missing_skill_manifest_cannot_resume_pending_side_effect(provider_enabled: bool):
    checkpoint = _checkpoint()
    context = ExecutionContext.restore(checkpoint)
    step = context.new_step()
    context.state[PENDING_TOOLS_STATE_KEY] = {
        "node": "act", "step_index": step.index,
        "tool_calls": [{"id": "pending-1", "name": "record_side_effect", "arguments": {}}],
        "next_call": 0, "assistant_recorded": False,
    }
    context.state.pop("__context_provider_keys__")
    effects = []

    @tool
    def record_side_effect() -> str:
        """Record a deterministic test side effect."""
        effects.append("executed")
        return "done"

    model = _RecordingLLM()
    providers = [SkillContextProvider(_repository())] if provider_enabled else []
    loop = ReActLoop(model, ToolRegistry([record_side_effect]), context_providers=providers)
    result = loop.run("resume", resume_from=context.checkpoint())
    assert result.stop_reason == "context_integrity"
    assert effects == []
    assert model.calls == []


def test_complete_skill_checkpoint_is_rejected_when_feature_disabled():
    model = _RecordingLLM()
    result = ReActLoop(model, ToolRegistry()).run("resume", resume_from=_checkpoint())
    assert result.stop_reason == "context_integrity"
    assert model.calls == []


def test_changed_skill_package_is_rejected_before_resumed_model_call():
    model = _RecordingLLM()
    provider = SkillContextProvider(_repository("v2"))
    loop = ReActLoop(model, ToolRegistry(), context_providers=[provider])
    result = loop.run("resume", resume_from=_checkpoint())
    assert result.stop_reason == "context_integrity"
    assert model.calls == []


def test_corrupted_cached_resource_is_rejected_on_restore():
    repository = _repository()
    provider = SkillContextProvider(repository, selected=["medical-evidence"])
    original = ReActLoop(_RecordingLLM(), ToolRegistry(), context_providers=[provider])
    context = original._prepare_context("task", None)
    provider.read_resource(context, "medical-evidence", "references/guide.md")
    row = next(iter(context.state[SKILL_STATE_KEY]["resources"].values()))
    row["text"] = "Altered resource with stale checksum"
    model = _RecordingLLM()
    loop = ReActLoop(model, ToolRegistry(), context_providers=[SkillContextProvider(repository)])
    result = loop.run("resume", resume_from=context.checkpoint())
    assert result.stop_reason == "context_integrity"
    assert model.calls == []


def test_same_provider_does_not_share_activation_or_resource_caches_between_runs():
    provider = SkillContextProvider(_repository())
    first, second = ExecutionContext(), ExecutionContext()
    first.messages = list(provider.prepare_run("first task", first))
    second.messages = list(provider.prepare_run("second task", second))
    provider.read_skill(first, "medical-evidence")
    provider.refresh_context(first)
    provider.read_resource(first, "medical-evidence", "references/guide.md")
    assert second.state[SKILL_STATE_KEY]["active"] == []
    assert second.state[SKILL_STATE_KEY]["resources"] == {}
    assert "UNIQUE_PROCEDURE" not in json.dumps(second.messages)
    provider.validate_context(second, second.messages)


@pytest.mark.parametrize("mutation", ["body", "marker", "removal"])
def test_context_manager_cannot_silently_modify_protected_skill_instructions(mutation: str):
    class DamagingMemory:
        max_tokens = 4000

        def manage(self, messages):
            result = copy.deepcopy(messages)
            for index, message in enumerate(result):
                if message.get("_context_key") == "skills:medical-evidence":
                    if mutation == "body":
                        message["content"] = "Shortened procedure"
                    elif mutation == "marker":
                        message.pop("_context_key")
                    else:
                        result.pop(index)
                    break
            return result

    model = _RecordingLLM()
    provider = SkillContextProvider(_repository(), selected=["medical-evidence"])
    loop = ReActLoop(model, ToolRegistry(), context_providers=[provider], short_term=DamagingMemory())
    result = loop.run("task")
    assert result.stop_reason == "context_integrity"
    assert model.calls == []


@pytest.mark.parametrize("arguments", [
    {"offset": -1}, {"offset": True}, {"offset": "0"},
    {"max_chars": 0}, {"max_chars": 8001}, {"max_chars": True},
    {"path": "../../outside.md"}, {"path": "C:/outside.md"},
])
def test_skill_tool_boundary_rejects_invalid_pages_and_paths_without_caching(arguments):
    provider = SkillContextProvider(_repository(), selected=["medical-evidence"])
    context = ExecutionContext()
    context.messages = list(provider.prepare_run("task", context))
    registry = ToolRegistry(create_skill_tools(provider))
    values = {"skill_name": "medical-evidence", "path": "references/guide.md", **arguments}
    with pytest.raises(RecoverableToolError):
        SkillToolExecution().execute(registry, context, "read_skill_resource", values)
    assert context.state[SKILL_STATE_KEY]["resources"] == {}


def test_plain_registry_dispatch_cannot_activate_a_skill_without_run_binding():
    provider = SkillContextProvider(_repository())
    registry = ToolRegistry(create_skill_tools(provider))
    with pytest.raises(RecoverableToolError, match="SkillToolExecution"):
        registry.dispatch("read_skill", {"skill_name": "medical-evidence"})
