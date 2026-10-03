"""A root budget includes worker threads without charging them to the leader."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agent import AgentRegistry, AgentSpec, MultiAgentOrchestrator, ReActAgent, RunBudget, ToolRegistry
from agent.llm import LLMResponse, MockLLM, ToolCall, Usage
from agent.token_budget import BudgetExceeded, TokenBudget, active_budgets, budget_scope, budgeted_chat


class _ExactLLM(MockLLM):
    def __init__(self, prompt, completion=100):
        super().__init__()
        self.prompt = prompt
        self.max_output_tokens = completion
        self.calls = 0

    def estimate_input_tokens(self, messages, tools=None):
        return self.prompt

    def chat(self, messages, tools=None):
        self.calls += 1
        return LLMResponse(content="done", usage=Usage(self.prompt, self.max_output_tokens))


def _outcome(response):
    return SimpleNamespace(
        success=True, answer=response.content, steps=1,
        tokens=response.usage.total_tokens, stop_reason="finished", trajectory=[],
    )


class _BudgetWorker(ReActAgent):
    def __init__(self, llm, forbidden_budget):
        super().__init__(llm=llm, tools=ToolRegistry())
        self.forbidden_budget = forbidden_budget

    def run(self, task, **kwargs):
        assert self.forbidden_budget not in active_budgets()
        with budget_scope(TokenBudget(2000)):
            return _outcome(budgeted_chat(self.llm, [{"role": "user", "content": task}]))


def test_root_shared_budget_rejects_worker_before_3400_tokens_can_be_spent():
    leader_local = TokenBudget(700)
    worker_a = _ExactLLM(1100)
    worker_b = _ExactLLM(1400)
    registry = AgentRegistry()
    registry.register(AgentSpec("a", "first worker"), lambda: _BudgetWorker(worker_a, leader_local))
    registry.register(AgentSpec("b", "second worker"), lambda: _BudgetWorker(worker_b, leader_local))

    class Leader(ReActAgent):
        def run(self, task, **kwargs):
            with budget_scope(leader_local):
                first = budgeted_chat(_ExactLLM(400), [])
                a = orchestrator.spawn_subagent("a", "first")
                b = orchestrator.spawn_subagent("b", "second")
                statuses = orchestrator.wait_subagents([a["task_id"], b["task_id"]], 2)
                assert sum(bool(s["success"]) for s in statuses) == 1
                response = budgeted_chat(_ExactLLM(100), [])
                result = _outcome(response)
                result.tokens += first.usage.total_tokens
                return result

    with MultiAgentOrchestrator(registry, RunBudget(max_total_tokens=3000, max_parallel_tasks=2)) as orchestrator:
        result = orchestrator.run_leader(Leader(llm=MockLLM(), tools=ToolRegistry()), "dispatch")

    assert result.success
    assert worker_a.calls + worker_b.calls == 1
    assert result.tokens in (1900, 2200)
    assert leader_local.total_tokens == 700
    assert result.token_budget["spent_tokens"] == result.tokens
    assert result.token_budget["pending_requests"] == 0
    assert result.token_budget["unknown_requests"] == 0
    assert len(result.subagents) == 2
    assert sum(r.success for r in result.subagents) == 1


def test_leader_scope_keeps_external_session_budget_across_distinct_roots():
    registry = AgentRegistry()
    session = TokenBudget(750)

    class Leader(ReActAgent):
        def run(self, task, **kwargs):
            return _outcome(budgeted_chat(_ExactLLM(400), []))

    with MultiAgentOrchestrator(registry, RunBudget(max_total_tokens=1000)) as orchestrator:
        with budget_scope(session):
            result = orchestrator.run_leader(Leader(llm=MockLLM(), tools=ToolRegistry()), "first")
            assert result.tokens == 500
            with pytest.raises(BudgetExceeded):
                orchestrator.run_leader(Leader(llm=MockLLM(), tools=ToolRegistry()), "second")
    assert session.total_tokens == 500
    assert active_budgets() == ()


def test_native_react_and_delegation_tools_share_request_budget_before_worker_calls():
    worker_a = _ExactLLM(1100)
    worker_b = _ExactLLM(1400)
    registry = AgentRegistry()
    registry.register(AgentSpec("a", "first worker"), lambda: ReActAgent(
        llm=worker_a, tools=ToolRegistry(), system_prompt="worker", max_tokens=3000,
    ))
    registry.register(AgentSpec("b", "second worker"), lambda: ReActAgent(
        llm=worker_b, tools=ToolRegistry(), system_prompt="worker", max_tokens=3000,
    ))

    class LeaderLLM(MockLLM):
        def __init__(self):
            super().__init__()
            self.phase = 0

        @property
        def max_output_tokens(self):
            return 100 if self.phase == 0 else 10

        def estimate_input_tokens(self, messages, tools=None):
            return 400 if self.phase == 0 else 90

        def chat(self, messages, tools=None):
            self.phase += 1
            if self.phase == 1:
                return LLMResponse(tool_calls=[
                    ToolCall("a", "spawn_subagent", {"role": "a", "task": "first"}),
                    ToolCall("b", "spawn_subagent", {"role": "b", "task": "second"}),
                ], usage=Usage(400, 100))
            if self.phase == 2:
                spawned = [json.loads(m["content"]) for m in messages
                           if m.get("role") == "tool" and m.get("name") == "spawn_subagent"]
                return LLMResponse(tool_calls=[ToolCall(
                    "wait", "wait_subagents", {"task_ids": [s["task_id"] for s in spawned], "timeout_seconds": 2},
                )], usage=Usage(90, 10))
            return LLMResponse(content="One worker completed; another was blocked by the shared budget.", usage=Usage(90, 10))

    with MultiAgentOrchestrator(registry, RunBudget(max_total_tokens=3000, max_parallel_tasks=2)) as orchestrator:
        result = orchestrator.run_leader(ReActAgent(
            llm=LeaderLLM(), tools=ToolRegistry(orchestrator.leader_tools()),
            system_prompt="delegate and report", max_tokens=3000,
        ), "Run both workers and report their actual state.")
    assert result.success
    assert worker_a.calls + worker_b.calls == 1
    assert sum(r.success for r in result.subagents) == 1
    assert result.tokens in (1900, 2200)
    assert result.token_budget["total_tokens"] == result.tokens
    rejected = next(r for r in result.subagents if not r.success)
    assert rejected.stop_reason.startswith("budget:")
    assert rejected.tokens == 0
    assert len(result.trajectory) == 3


@pytest.mark.parametrize("limit", [0, -1, 1.5, True])
def test_invalid_root_token_budget_is_rejected_at_setup(limit):
    with pytest.raises(ValueError, match="max_total_tokens"):
        RunBudget(max_total_tokens=limit)


def test_resume_restores_shared_root_budget_including_worker_spend():
    registry = AgentRegistry()
    registry.register(AgentSpec("w", "worker"), lambda: _BudgetWorker(_ExactLLM(1400), None))
    attempts = []

    class Leader(ReActAgent):
        def run(self, task, resume_from=None, **kwargs):
            if resume_from is None:
                budgeted_chat(_ExactLLM(1400), [])
                spawned = orchestrator.spawn_subagent("w", "work")
                orchestrator.wait_subagents([spawned["task_id"]], 2)
                return SimpleNamespace(
                    success=False, answer="", steps=1, tokens=1500, trajectory=[],
                    stop_reason="suspended", checkpoint={"cursor": 1},
                )
            try:
                budgeted_chat(_ExactLLM(2900), [])
                attempts.append("spent")
            except BudgetExceeded:
                attempts.append("refused")
            return _outcome(LLMResponse(content="done", usage=Usage(0, 0)))

    budget = RunBudget(max_total_tokens=5000)
    with MultiAgentOrchestrator(registry, budget) as orchestrator:
        suspended = orchestrator.run_leader(Leader(llm=MockLLM(), tools=ToolRegistry()), "task")
    assert suspended.token_budget["spent_tokens"] == 3000
    checkpoint = json.loads(json.dumps(suspended.checkpoint))  # Survives a durable store.

    with MultiAgentOrchestrator(registry, budget) as orchestrator:
        resumed = orchestrator.run_leader(
            Leader(llm=MockLLM(), tools=ToolRegistry()), "task", resume_from=checkpoint,
        )

    assert attempts == ["refused"]
    assert resumed.tokens == 3000
    assert resumed.token_budget["max_total_tokens"] == 5000
