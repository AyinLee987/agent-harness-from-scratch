"""Exercise the real server wiring for bounded, capability-aware delegation."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import Any, Dict

import pytest

from agent import LLMResponse, MockLLM, RecoverableToolError, ToolCall, ToolRegistry, Usage
from app import server
from app.config import AgentConfig, RouterConfig, RunBudgetConfig


class _ContractWorker(MockLLM):
    def __init__(self, valid: bool) -> None:
        super().__init__()
        self.valid = valid
        self.calls = 0

    def chat(self, messages, tools=None):
        self.calls += 1
        if self.calls == 1:
            assert "calculator" in {item["function"]["name"] for item in tools}
            return LLMResponse(
                tool_calls=[ToolCall("calculate", "calculator", {"expression": "6 * 7"})],
                usage=Usage(2, 1),
            )
        observation = next(m["content"] for m in messages if m.get("name") == "calculator")
        assert observation == "42"
        return LLMResponse(
            content=json.dumps({"value": 42 if self.valid else "forty-two"}),
            usage=Usage(2, 1),
        )


class _ContractLeader(MockLLM):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0
        self.worker_result: Dict[str, Any] = {}

    def chat(self, messages, tools=None):
        self.calls += 1
        if self.calls == 1:
            return LLMResponse(
                tool_calls=[ToolCall("spawn", "spawn_subagent", {
                    "role": "auto", "task": "计算 6 乘以 7，返回数值。",
                    "contract": {
                        "required_capabilities": ["calculation"],
                        "required_tools": ["calculator"],
                        "output_format": "json",
                        "output_schema": {
                            "type": "object", "properties": {"value": {"type": "number"}},
                            "required": ["value"], "additionalProperties": False,
                        },
                        "success_criteria": ["The calculation is correct."],
                        "timeout_seconds": 10,
                    },
                })],
                usage=Usage(2, 1),
            )
        if self.calls == 2:
            spawned = json.loads(next(
                m["content"] for m in messages if m.get("name") == "spawn_subagent"
            ))
            assert spawned["agent_name"] == "analyst"
            assert spawned["selection_reason"]
            return LLMResponse(
                tool_calls=[ToolCall("wait", "wait_subagents", {
                    "task_ids": [spawned["task_id"]], "timeout_seconds": 15,
                })],
                usage=Usage(2, 1),
            )
        self.worker_result = json.loads(next(
            m["content"] for m in messages if m.get("name") == "wait_subagents"
        ))[0]
        return LLMResponse(content="Worker result received.", usage=Usage(2, 1))


def _configure(monkeypatch, valid: bool = True):
    leader = _ContractLeader()
    worker = _ContractWorker(valid)
    config = replace(
        AgentConfig(), router=RouterConfig(enabled=True),
        run_budget=RunBudgetConfig(subagent_timeout_seconds=15),
    )
    monkeypatch.setattr(server, "CONFIG", config)
    monkeypatch.setattr(server, "REGISTRY", ToolRegistry([server.calculator, server.datetime_now]))
    monkeypatch.setattr(server, "RAG_PIPELINE", None)
    monkeypatch.setattr(server, "MEMORY_MANAGER", None)
    monkeypatch.setattr(server, "_build_llm", lambda: leader)
    monkeypatch.setattr(server, "_build_worker_llm", lambda: worker)
    monkeypatch.setattr(server, "_build_fast_llm", MockLLM)
    return leader, worker


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("valid", [False, True])
def test_endpoints_report_auto_selection_and_verified_output_contract(monkeypatch, streaming, valid):
    leader, worker = _configure(monkeypatch, valid)

    async def execute():
        if not streaming:
            return (await server.run(server.RunRequest(task="请委派计算 6 乘以 7"))).model_dump()
        response = await server.stream("请委派计算 6 乘以 7")
        rendered = "".join([chunk async for chunk in response.body_iterator])
        done = next(frame for frame in rendered.split("\n\n") if frame.startswith("event: done\n"))
        return json.loads(done.split("data: ", 1)[1])

    payload = asyncio.run(execute())
    assert payload["usage_complete"] is True
    assert len(payload["subagents"]) == 1
    child = payload["subagents"][0]
    assert child["agent_name"] == "analyst"
    assert child["selection_reason"]
    assert child["execution_state"] == "stopped"
    assert child["stopped_at"] is not None
    assert child["execution_success"] is True
    assert child["success"] is valid
    assert child["validation"]["status"] == ("passed" if valid else "failed")
    assert child["validation"]["unverified_criteria"] == ["The calculation is correct."]
    assert child["tool_calls"] == [{"tool": "calculator", "ok": True}]
    assert child["data"] == ({"value": 42} if valid else None)
    assert leader.worker_result["validation"] == child["validation"]
    assert worker.calls == 2, "contract failure must not automatically rerun the Worker"
    assert payload["tokens"] == 15


def test_missing_research_tools_rejects_retrieval_before_worker_construction(monkeypatch):
    _configure(monkeypatch)
    created = []
    monkeypatch.setattr(server, "_build_worker_llm", lambda: created.append(True) or MockLLM())
    orchestrator, _ = server._build_leader_runtime()
    try:
        researcher = orchestrator.registry.get("researcher")
        assert not researcher.enabled
        assert researcher.capabilities == []
        assert researcher.tool_names == []
        with orchestrator.leader_scope():
            with pytest.raises(RecoverableToolError, match="no_match"):
                orchestrator.spawn_subagent("auto", "找医学证据", contract={
                    "required_capabilities": ["medical_evidence"],
                })
        assert created == []
    finally:
        orchestrator.close()


def test_worker_capabilities_follow_the_tools_that_the_factory_can_build(monkeypatch):
    _configure(monkeypatch)
    monkeypatch.setattr(server, "REGISTRY", ToolRegistry([server.datetime_now]))
    orchestrator, _ = server._build_leader_runtime()
    try:
        analyst = orchestrator.registry.get("analyst")
        assert "calculation" not in analyst.capabilities
        assert set(analyst.tool_names) == {"datetime"}
        assert set(orchestrator.registry.create("analyst").tools.names()) == {"datetime"}
        with orchestrator.leader_scope():
            with pytest.raises(RecoverableToolError):
                orchestrator.spawn_subagent("analyst", "calculate", contract={
                    "required_capabilities": ["calculation"],
                })
    finally:
        orchestrator.close()
