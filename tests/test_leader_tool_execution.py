"""Leader tools need the same termination boundary as delegated local tools."""

from __future__ import annotations

import pytest

from agent import FunctionTool, ToolRegistry
from agent.skills import SkillToolExecution
from agent.tool_execution import BoundedToolExecution
from app import server
from app.config import LeaderConfig


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), True, "120", None])
def test_leader_tool_timeout_rejects_unbounded_values(value) -> None:
    with pytest.raises(ValueError, match="leader.tool_timeout_seconds"):
        LeaderConfig(tool_timeout_seconds=value)


def test_leader_only_isolates_tools_with_an_explicit_process_safe_identity(monkeypatch) -> None:
    mutations = []

    def custom() -> str:
        mutations.append("parent")
        return "done"

    stateful = FunctionTool(custom, name="calculator")
    monkeypatch.setattr(server, "REGISTRY", ToolRegistry([stateful, server.datetime_now]))
    orchestrator, leader = server._build_leader_runtime()
    try:
        execution = leader.tool_execution
        if isinstance(execution, SkillToolExecution):
            execution = execution.fallback
        assert isinstance(execution, BoundedToolExecution)
        assert "calculator" not in execution.process.process_safe_tools
        assert "datetime" in execution.process.process_safe_tools
        assert execution.process.timeout_seconds == server.CONFIG.leader.tool_timeout_seconds
    finally:
        orchestrator.close()
