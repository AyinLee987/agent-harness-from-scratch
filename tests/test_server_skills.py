"""The HTTP entry points must agree on read-only, request-scoped skills."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import pytest
from fastapi import HTTPException

from agent import InMemoryCheckpointStore, InMemorySessionStore, LLMResponse, MockLLM, ToolCall, ToolRegistry, Usage, tool
from agent.memory.integrity import ContextIntegrityError
from agent.skills import InMemorySkillRepository, Skill, SkillContextProvider, SkillToolExecution
from agent.state.checkpoints import RunCheckpoint
from agent.trigger.router import Route
from app import server
from app.config import AgentConfig, JobsConfig, RouterConfig, SkillsConfig, ToolRouterConfig, load_agent_config
from agent.token_budget import TokenBudget

def _resumable(checkpoint):
    """Add the root ledger the server stores with every resumable checkpoint."""
    return {**checkpoint, server.ROOT_BUDGET_CHECKPOINT_KEY: TokenBudget(100_000).snapshot()}


_ALPHA_BODY = "ALPHA_PROCEDURE_MARKER: Follow this local workflow."
_BETA_BODY = "BETA_PROCEDURE_MARKER: Follow the alternate local workflow."


def _repository():
    return InMemorySkillRepository([
        Skill("alpha", "A local answer workflow.", _ALPHA_BODY, "alpha-v1"),
        Skill("beta", "An alternate local answer workflow.", _BETA_BODY, "beta-v1"),
        Skill("gamma", "Another workflow.", "GAMMA_PROCEDURE_MARKER", "gamma-v1"),
        Skill("delta", "A fourth workflow.", "DELTA_PROCEDURE_MARKER", "delta-v1"),
    ], {("alpha", "references/details.md"): "REFERENCE_DETAIL_MARKER"})


class _RouterLLM(MockLLM):
    def __init__(self, *, selected=(), route="direct", broken=False):
        super().__init__()
        self.selected = selected
        self.route = route
        self.broken = broken
        self.calls = []

    def chat(self, messages, tools=None):
        self.calls.append(messages)
        if self.broken:
            raise RuntimeError("No classifier.")
        return LLMResponse(content=json.dumps({
            "route": self.route, "normalized": "Please answer the question using the available workflow.",
            "skill_names": list(self.selected),
        }), usage=Usage(1, 1))


class _BodyWatchingLLM(MockLLM):
    def __init__(self):
        super().__init__()
        self.calls = []

    def chat(self, messages, tools=None):
        self.calls.append((messages, tools))
        content = "\n".join(str(message.get("content") or "") for message in messages)
        answer = "seen-alpha" if _ALPHA_BODY in content else "seen-beta" if _BETA_BODY in content else "no-body"
        return LLMResponse(content=answer, usage=Usage(1, 1))


@pytest.fixture
def skill_server(monkeypatch):
    router = _RouterLLM()
    monkeypatch.setattr(server, "CONFIG", replace(AgentConfig(), router=RouterConfig(enabled=True, use_rewrite=True)))
    monkeypatch.setattr(server, "SKILL_REPOSITORY", _repository())
    monkeypatch.setattr(server, "REGISTRY", ToolRegistry([server.calculator, server.datetime_now]))
    monkeypatch.setattr(server, "RAG_PIPELINE", None)
    monkeypatch.setattr(server, "MEMORY_MANAGER", None)
    monkeypatch.setattr(server, "JOB_RUNNER", None)
    monkeypatch.setattr(server, "GATEWAY", None)
    monkeypatch.setattr(server, "SESSION_STORE", InMemorySessionStore())
    monkeypatch.setattr(server, "_build_fast_llm", lambda: router)
    monkeypatch.setattr(server, "_build_llm", _BodyWatchingLLM)
    monkeypatch.setattr(server, "_build_worker_llm", MockLLM)
    return router


async def _answer(task, streaming=False, conversation_id=None):
    if not streaming:
        result = await server.run(server.RunRequest(task=task, conversation_id=conversation_id))
        assert result.success
        return result.answer
    response = await server.stream(task, conversation_id=conversation_id)
    text = "".join([chunk async for chunk in response.body_iterator])
    event = next(frame for frame in text.split("\n\n") if frame.startswith("event: answer\n"))
    return json.loads(event.split("data: ", 1)[1])["text"]


@pytest.mark.parametrize("streaming", [False, True])
def test_explicit_skill_survives_rewrite_and_bypasses_direct(skill_server, streaming):
    assert asyncio.run(_answer("Use $alpha to answer this question.", streaming)) == "seen-alpha"
    assert len(skill_server.calls) == 1


@pytest.mark.parametrize("streaming", [False, True])
def test_model_selected_skill_also_bypasses_direct(skill_server, streaming):
    skill_server.selected = ["beta"]
    assert asyncio.run(_answer("Please apply the relevant local workflow.", streaming)) == "seen-beta"


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("router_enabled", [False, True])
def test_explicit_selection_survives_disabled_or_failed_router(monkeypatch, skill_server, streaming, router_enabled):
    skill_server.broken = True
    monkeypatch.setattr(server, "CONFIG", replace(server.CONFIG, router=RouterConfig(enabled=router_enabled)))
    assert asyncio.run(_answer("Use $alpha to answer.", streaming)) == "seen-alpha"
    assert len(skill_server.calls) == int(router_enabled)


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("task, fragment", [
    ("Use $missing to answer.", "missing"),
    ("Use $alpha $beta $gamma $delta.", "at most 3"),
])
def test_invalid_explicit_selection_is_http_422_before_a_response_body(skill_server, streaming, task, fragment):
    async def execute():
        if streaming:
            await server.stream(task)
        else:
            await server.run(server.RunRequest(task=task))

    with pytest.raises(HTTPException) as error:
        asyncio.run(execute())
    assert error.value.status_code == 422
    assert fragment in error.value.detail
    assert skill_server.calls == []


def test_skills_do_not_force_rag_off_when_domain_route_was_selected(skill_server):
    skill_server.route = "retrieval"
    plan = server._plan_run("Use $alpha to explain this medical question.")
    assert plan.route is Route.RETRIEVAL
    assert plan.needs_retrieval
    assert plan.skill_names == ["alpha"]


def test_turns_and_conversations_do_not_share_active_skill_state(skill_server):
    async def execute():
        first, other = await asyncio.gather(
            _answer("Use $alpha", conversation_id="one"),
            _answer("Use $beta", conversation_id="two"),
        )
        plain = await _answer("Hello", conversation_id="one")
        return first, other, plain

    assert asyncio.run(execute()) == ("seen-alpha", "seen-beta", "no-body")


def test_disabling_skills_keeps_plain_direct_behavior(monkeypatch, skill_server):
    monkeypatch.setattr(server, "SKILL_REPOSITORY", None)
    assert asyncio.run(_answer("Use $alpha if available")) == "no-body"
    assert server._plan_run("Hello").skill_names == []


def test_specialists_do_not_inherit_leader_skill_tools_and_providers(skill_server):
    orchestrator, leader = server._build_leader_runtime(skill_names=["alpha"], attach_rag=False)
    try:
        assert {"read_skill", "read_skill_resource"} <= set(leader.tools.names())
        assert any(isinstance(provider, SkillContextProvider) for provider in leader.context_providers)
        assert isinstance(leader.tool_execution, SkillToolExecution)
        for name in ("researcher", "analyst"):
            worker = orchestrator.registry.create(name)
            assert not {"read_skill", "read_skill_resource"} & set(worker.tools.names())
            assert not any(isinstance(provider, SkillContextProvider) for provider in worker.context_providers)
            assert not {"read_skill", "read_skill_resource"} & set(orchestrator.registry.get(name).tool_names)
    finally:
        orchestrator.close()


def test_skill_tools_survive_enabled_tool_routing_without_mutating_config(monkeypatch, skill_server):
    config = ToolRouterConfig(enabled=True, top_k=1, min_tools=1, pinned=["spawn_subagent"])
    monkeypatch.setattr(server, "CONFIG", replace(server.CONFIG, tool_router=config))
    orchestrator, leader = server._build_leader_runtime()
    try:
        offered = leader.tool_selector.select(leader.tools, "calculator expression arithmetic")
        assert {"read_skill", "read_skill_resource", "spawn_subagent"} <= set(offered.names)
        assert config.pinned == ["spawn_subagent"]
    finally:
        orchestrator.close()


@pytest.mark.parametrize("name", ["read_skill", "read_skill_resource"])
def test_job_startup_rejects_skill_tools_before_creating_a_runner(monkeypatch, skill_server, name):
    monkeypatch.setattr(server, "CONFIG", replace(server.CONFIG, jobs=JobsConfig(enabled=True, long_running=[name])))
    with pytest.raises(ValueError, match="cannot be configured as long-running"):
        server._start_jobs()


def test_job_wrapping_cannot_move_skill_state_to_another_process(monkeypatch, skill_server):
    orchestrator, leader = server._build_leader_runtime()
    try:
        monkeypatch.setattr(server, "JOB_RUNNER", object())
        monkeypatch.setattr(server, "CONFIG", replace(server.CONFIG, jobs=JobsConfig(enabled=True, long_running=["read_skill"])))
        with pytest.raises(ValueError, match="cannot be configured as long-running"):
            server._register_job_tools(leader.tools)
    finally:
        orchestrator.close()


@pytest.mark.parametrize("streaming", [False, True])
def test_late_skill_read_activates_full_body_for_the_next_model_call(monkeypatch, skill_server, streaming):
    skill_server.route = "react"

    class _ReadsSkill(_BodyWatchingLLM):
        def chat(self, messages, tools=None):
            if not self.calls:
                self.calls.append((messages, tools))
                return LLMResponse(tool_calls=[ToolCall("read", "read_skill", {"skill_name": "alpha"})], usage=Usage(1, 1))
            return super().chat(messages, tools)

    monkeypatch.setattr(server, "_build_llm", _ReadsSkill)
    assert asyncio.run(_answer("Use a suitable local workflow when helpful.", streaming)) == "seen-alpha"


@pytest.mark.parametrize("streaming", [False, True])
def test_selected_skill_can_read_a_reference_through_the_normal_tool_loop(monkeypatch, skill_server, streaming):
    class _ReadsReference(_BodyWatchingLLM):
        def chat(self, messages, tools=None):
            self.calls.append((messages, tools))
            if len(self.calls) == 1:
                return LLMResponse(tool_calls=[ToolCall("reference", "read_skill_resource", {
                    "skill_name": "alpha", "path": "references/details.md",
                })], usage=Usage(1, 1))
            content = "\n".join(str(message.get("content") or "") for message in messages)
            assert _ALPHA_BODY in content
            assert "REFERENCE_DETAIL_MARKER" in content
            return LLMResponse(content="read-reference", usage=Usage(1, 1))

    monkeypatch.setattr(server, "_build_llm", _ReadsReference)
    assert asyncio.run(_answer("Use $alpha and its references.", streaming)) == "read-reference"


@pytest.mark.parametrize("changed", [None, "disabled", "version"])
def test_resume_uses_checkpoint_skill_selection_or_fails_closed(monkeypatch, skill_server, changed):
    models = []

    def model():
        llm = _BodyWatchingLLM()
        models.append(llm)
        return llm

    monkeypatch.setattr(server, "_build_llm", model)
    monkeypatch.setattr(server, "CHECKPOINT_STORE", InMemoryCheckpointStore())
    orchestrator, leader = server._build_leader_runtime(skill_names=["alpha"], attach_rag=False)
    try:
        context = leader._loop._prepare_context("Use $alpha to answer.", None)
        server.CHECKPOINT_STORE.save(RunCheckpoint(
            run_id="skill-resume", task="Use $alpha to answer.", checkpoint=_resumable(context.checkpoint()),
        ))
    finally:
        orchestrator.close()
    if changed == "disabled":
        monkeypatch.setattr(server, "SKILL_REPOSITORY", None)
    elif changed == "version":
        monkeypatch.setattr(server, "SKILL_REPOSITORY", InMemorySkillRepository([
            replace(skill, version="new-version") if skill.name == "alpha" else skill
            for skill in _repository().list_skills()
        ], {("alpha", "references/details.md"): "REFERENCE_DETAIL_MARKER"}))

    result = asyncio.run(server.resume_run("skill-resume"))
    assert skill_server.calls == [], "resuming must not classify or reselect the original request"
    if changed is None:
        assert result.success
        assert result.answer == "seen-alpha"
        assert server.CHECKPOINT_STORE.load("skill-resume") is None
    else:
        assert not result.success
        assert result.stop_reason == "context_integrity"
        assert all(not llm.calls for llm in models)
        assert result.run_id == "skill-resume"
        assert result.resume_available
        assert "original checkpoint is preserved" in result.resume_message
        saved = server.CHECKPOINT_STORE.load("skill-resume")
        assert saved is not None
        assert saved.claim_owner is None
        assert saved.checkpoint == _resumable(context.checkpoint())
        claimed = server.CHECKPOINT_STORE.claim("skill-resume", "inspect-owner")
        assert claimed is not None
        assert server.CHECKPOINT_STORE.release_claim("skill-resume", "inspect-owner", claimed.revision)
        monkeypatch.setattr(server, "SKILL_REPOSITORY", _repository())
        recovered = asyncio.run(server.resume_run("skill-resume"))
        assert recovered.success
        assert recovered.answer == "seen-alpha"
        assert server.CHECKPOINT_STORE.load("skill-resume") is None


def test_skill_startup_is_opt_in_and_clears_stale_catalog(monkeypatch, skill_server):
    monkeypatch.delenv("ENABLE_SKILLS", raising=False)
    server._start_skills()
    assert server.SKILL_REPOSITORY is None


def test_runtime_context_failure_after_a_side_effect_cannot_replay_the_checkpoint(monkeypatch, skill_server):
    effects = []

    @tool
    def record_effect() -> str:
        """Record one observable side effect for this run."""
        effects.append("executed")
        return "recorded"

    class _FailsAfterAction(SkillContextProvider):
        def refresh_context(self, context):
            if effects:
                raise ContextIntegrityError("Context failed after a tool already ran.")
            return super().refresh_context(context)

    class _RunsAction(MockLLM):
        def chat(self, messages, tools=None):
            return LLMResponse(tool_calls=[ToolCall("effect", "record_effect", {})], usage=Usage(1, 1))

    monkeypatch.setattr(server, "SkillContextProvider", _FailsAfterAction)
    monkeypatch.setattr(server, "REGISTRY", ToolRegistry([record_effect]))
    monkeypatch.setattr(server, "_build_llm", _RunsAction)
    monkeypatch.setattr(server, "CHECKPOINT_STORE", InMemoryCheckpointStore())
    orchestrator, leader = server._build_leader_runtime(skill_names=["alpha"], attach_rag=False)
    try:
        context = leader._loop._prepare_context("Run the side-effecting action.", None)
        server.CHECKPOINT_STORE.save(RunCheckpoint(
            run_id="side-effect-resume", task="Run the side-effecting action.", checkpoint=_resumable(context.checkpoint()),
        ))
    finally:
        orchestrator.close()

    result = asyncio.run(server.resume_run("side-effect-resume"))
    assert effects == ["executed"]
    assert not result.success
    assert result.stop_reason == "context_integrity"
    assert not result.resume_available
    assert server.CHECKPOINT_STORE.load("side-effect-resume") is None


def test_skill_root_is_relative_to_project_not_process_working_directory(monkeypatch, skill_server, tmp_path):
    captured = {}

    def repository(root, **limits):
        captured.update(root=root, limits=limits)
        return _repository()

    monkeypatch.setenv("ENABLE_SKILLS", "1")
    monkeypatch.setenv("SKILL_ROOT", "local-skills")
    monkeypatch.setattr(server, "_REPO_ROOT", tmp_path / "project")
    monkeypatch.setattr(server, "FileSkillRepository", repository)
    monkeypatch.chdir(tmp_path)
    server._start_skills()
    assert captured["root"] == tmp_path / "project" / "local-skills"
    assert captured["limits"] == {
        "max_skills": 64, "max_skill_bytes": 32768,
        "max_resource_bytes": 65536, "max_package_bytes": 1048576,
    }


def test_skills_config_loads_partial_overrides(tmp_path):
    path = tmp_path / "agent.yaml"
    path.write_text("skills:\n  max_selected: 2\n  max_resource_reads: 4\n", encoding="utf-8")
    config = load_agent_config(path)
    assert config.skills == SkillsConfig(max_selected=2, max_resource_reads=4)


def test_oversized_catalog_fails_at_startup_without_publishing_a_repository(monkeypatch, skill_server):
    monkeypatch.setenv("ENABLE_SKILLS", "1")
    monkeypatch.setattr(server, "FileSkillRepository", lambda *args, **kwargs: _repository())
    monkeypatch.setattr(server, "CONFIG", replace(server.CONFIG, skills=SkillsConfig(max_catalog_chars=8)))
    with pytest.raises(ValueError, match="catalog exceeds"):
        server._start_skills()
    assert server.SKILL_REPOSITORY is None


@pytest.mark.parametrize("field", ["max_selected", "max_catalog_chars", "max_active_chars", "max_resource_reads", "max_resource_chars"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5, "3"])
def test_skill_budgets_require_positive_integers(field, value):
    with pytest.raises(ValueError, match="skills." + field):
        SkillsConfig(**{field: value})
