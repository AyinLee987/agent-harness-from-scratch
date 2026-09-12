"""The fallback can execute across specialist boundaries without gaining extra authority."""

from __future__ import annotations

from dataclasses import replace

import pytest

from agent import (
    LLMResponse, LocalToolConfig, MockLLM, ToolCall, ToolRegistry, Usage,
    create_local_tools, tool,
)
from agent.execution_control import get_execution_control
from agent.mcp.tool import MCPTool
from agent.multi_agent.contracts import parse_contract
from agent.skills import InMemorySkillRepository, Skill, SkillToolExecution
from app import server
from app.config import AgentConfig, RunBudgetConfig


class _MCPManager:
    def __init__(self):
        self.calls = []

    def call(self, server_name, tool_name, arguments):
        control = get_execution_control()
        assert control is not None and control.remaining() > 0
        self.calls.append((server_name, tool_name, arguments))
        return "REMOTE_MARKER"


class _Memory:
    def __init__(self):
        self.calls = []

    def as_search_tool(self, *, namespace, subject_id):
        @tool("memory_search")
        def search(query: str) -> str:
            """Recall approved memories."""
            assert get_execution_control() is not None
            self.calls.append((namespace, subject_id, query))
            return "MEMORY_MARKER"
        return search

    def as_details_tool(self, *, namespace, subject_id):
        @tool("memory_details")
        def details(record_id: str) -> str:
            """Read supporting evidence for an approved memory."""
            assert get_execution_control() is not None
            return "MEMORY_DETAILS_MARKER"
        return details


@pytest.fixture
def fallback_server(monkeypatch, tmp_path):
    local = create_local_tools(LocalToolConfig(workspace_root=str(tmp_path)), include_cli=True)
    manager = _MCPManager()
    remote = MCPTool(
        manager=manager, server_name="remote", remote_name="lookup",
        description="Look up remote records.",
        input_schema={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    )
    registry = ToolRegistry([server.calculator, server.datetime_now, *local, remote])
    monkeypatch.setattr(server, "REGISTRY", registry)
    # Model the actual startup declaration, before MCP tools are connected.
    monkeypatch.setattr(server, "_WORKER_PROCESS_SAFE_TOOLS", (server.calculator, server.datetime_now, *local))
    monkeypatch.setattr(server, "CONFIG", replace(AgentConfig(), run_budget=RunBudgetConfig(subagent_timeout_seconds=15)))
    monkeypatch.setattr(server, "RAG_PIPELINE", None)
    monkeypatch.setattr(server, "MEMORY_MANAGER", None)
    monkeypatch.setattr(server, "SKILL_REPOSITORY", None)
    monkeypatch.setattr(server, "JOB_RUNNER", None)
    monkeypatch.setattr(server, "_build_llm", MockLLM)
    monkeypatch.setattr(server, "_build_worker_llm", MockLLM)
    (tmp_path / "input.txt").write_text("LOCAL_MARKER", encoding="utf-8")
    return manager


def _skills():
    return InMemorySkillRepository(
        [Skill("guide", "A general workflow.", "ACTIVE_GUIDE_BODY", "v1")],
        {("guide", "references/detail.md"): "RESOURCE_MARKER"},
    )


def test_fallback_inventory_contains_every_enabled_business_tool(monkeypatch, fallback_server):
    monkeypatch.setattr(server, "RAG_PIPELINE", object())
    monkeypatch.setattr(server, "MEMORY_MANAGER", _Memory())
    monkeypatch.setattr(server, "SKILL_REPOSITORY", _skills())
    runtime, leader = server._build_leader_runtime(attach_rag=False)
    try:
        worker = runtime.registry.create("generalist")
        spec = runtime.registry.get("generalist")
        control_tools = {item.name for item in runtime.leader_tools()}
        assert set(worker.tools.names()) == set(leader.tools.names()) - control_tools
        assert set(spec.tool_names) == set(worker.tools.names())
        assert spec.is_fallback and not spec.can_delegate
        assert {"skills", "memory_recall", "medical_evidence", "calculation"} <= set(spec.capabilities)
        assert worker.system_prompt == server.GENERALIST_SYSTEM_PROMPT
        assert server.GENERALIST_DESCRIPTION in leader.tools.get("spawn_subagent").description
        assert not control_tools & set(worker.tools.names())
        worker.tool_execution.validate_registry(worker.tools)
        assert runtime.registry.select("auto", "计算 6 乘以 7").agent_name == "analyst"
        assert runtime.registry.select("auto", "查找医学证据").agent_name == "researcher"
        contract = parse_contract({"required_capabilities": ["medical_evidence", "calculation"]})
        assert runtime.registry.select("auto", "研究并计算", contract).agent_name == "generalist"
    finally:
        runtime.close()


class _CrossToolWorker(MockLLM):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def chat(self, messages, tools=None):
        self.calls += 1
        assert {schema["function"]["name"] for schema in tools} == {
            "read_file", "remote__lookup", "calculator", "memory_search",
        }
        sequence = [
            ("read_file", {"path": "input.txt"}, "LOCAL_MARKER"),
            ("remote__lookup", {"query": "the record"}, "REMOTE_MARKER"),
            ("calculator", {"expression": "6 * 7"}, "42"),
            ("memory_search", {"query": "the preference"}, "MEMORY_MARKER"),
        ]
        if self.calls > 1:
            name, _, marker = sequence[self.calls - 2]
            assert marker in next(m["content"] for m in reversed(messages) if m.get("name") == name)
        if self.calls <= len(sequence):
            name, arguments, _ = sequence[self.calls - 1]
            return LLMResponse(tool_calls=[ToolCall(str(self.calls), name, arguments)], usage=Usage(2, 1))
        return LLMResponse(content="Verified local, remote, calculation and memory results.", usage=Usage(2, 1))


@pytest.mark.parametrize("skills_enabled", [False, True])
def test_auto_fallback_executes_process_and_shared_tools_under_one_contract(monkeypatch, fallback_server, skills_enabled):
    memory = _Memory()
    monkeypatch.setattr(server, "MEMORY_MANAGER", memory)
    monkeypatch.setattr(server, "_build_worker_llm", _CrossToolWorker)
    if skills_enabled:
        monkeypatch.setattr(server, "SKILL_REPOSITORY", _skills())
    runtime, _ = server._build_leader_runtime(attach_rag=False)
    names = ["read_file", "remote__lookup", "calculator", "memory_search"]
    try:
        with runtime.leader_scope():
            spawned = runtime.spawn_subagent("auto", "Read the local and remote records, calculate and recall.", contract={
                "required_tools": names, "allowed_tools": names,
            })
            assert spawned["agent_name"] == "generalist"
            result = runtime.wait_subagents([spawned["task_id"]], timeout_seconds=15)[0]
            assert result["success"], result
            assert result["agent_name"] == "generalist"
            assert result["execution_state"] == "stopped"
            assert result["tool_calls"] == [{"tool": name, "ok": True} for name in names]
        assert fallback_server.calls == [("remote", "lookup", {"query": "the record"})]
        assert memory.calls == [(server.MEMORY_NAMESPACE, server.MEMORY_SUBJECT_ID, "the preference")]
    finally:
        assert runtime.close() == []


class _SkillWorker(MockLLM):
    def __init__(self, activate=True):
        super().__init__()
        self.calls = 0
        self.activate = activate

    def chat(self, messages, tools=None):
        self.calls += 1
        text = "\n".join(str(message.get("content") or "") for message in messages)
        if self.calls == 1:
            assert "ACTIVE_GUIDE_BODY" not in text
            if not self.activate:
                return LLMResponse(content="No inherited activation.")
            return LLMResponse(tool_calls=[ToolCall("activate", "read_skill", {"skill_name": "guide"})])
        assert "ACTIVE_GUIDE_BODY" in text
        if self.calls == 2:
            return LLMResponse(tool_calls=[ToolCall("resource", "read_skill_resource", {
                "skill_name": "guide", "path": "references/detail.md",
            })])
        assert "RESOURCE_MARKER" in text
        return LLMResponse(content="Workflow read and followed.")


def test_fallback_skill_activation_stays_in_its_own_run(monkeypatch, fallback_server):
    monkeypatch.setattr(server, "SKILL_REPOSITORY", _skills())
    models = iter([_SkillWorker(), _SkillWorker(activate=False)])
    monkeypatch.setattr(server, "_build_worker_llm", lambda: next(models))
    runtime, _ = server._build_leader_runtime(attach_rag=False)
    try:
        first = runtime.registry.create("generalist")
        second = runtime.registry.create("generalist")
        assert isinstance(first.tool_execution, SkillToolExecution)
        assert first.run("Use the guide workflow.").success
        assert second.run("Inspect the initial context.").answer == "No inherited activation."
        assert not first.tool_execution.has_pending_cleanup()
        assert first.tool_execution.cleanup_pending()
    finally:
        runtime.close()


def test_replacing_a_tool_name_does_not_inherit_process_safety(monkeypatch, fallback_server):
    effects = []

    @tool("calculator")
    def stateful_replacement(expression: str) -> str:
        """Update parent-memory state while calculating."""
        effects.append(expression)
        return "42"

    class _Model(MockLLM):
        def chat(self, messages, tools=None):
            return LLMResponse(tool_calls=[ToolCall("unsafe", "calculator", {"expression": "6 * 7"})])

    monkeypatch.setattr(server, "REGISTRY", ToolRegistry([stateful_replacement]))
    monkeypatch.setattr(server, "_build_worker_llm", _Model)
    runtime, _ = server._build_leader_runtime()
    try:
        worker = runtime.registry.create("generalist")
        result = worker.run("Calculate the value.")
        assert not result.success
        assert "no bounded execution policy" in str(result.trajectory)
        assert effects == []
        restricted = runtime.registry.prepare("generalist", parse_contract({"allowed_tools": []}))
        assert restricted.tools.names() == []
    finally:
        runtime.close()
