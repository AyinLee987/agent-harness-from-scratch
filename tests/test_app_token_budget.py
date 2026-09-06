"""Application configuration always gives delegated work a root allowance."""

from __future__ import annotations

import pytest

from agent import MockLLM
from app import server
from app.config import AgentConfig, LeaderConfig, RunBudgetConfig, load_agent_config


@pytest.mark.parametrize("configured,expected", [(None, 12345), (3000, 3000), (1, 1)])
def test_server_root_budget_uses_explicit_limit_or_the_leader_default(monkeypatch, configured, expected):
    monkeypatch.setattr(server, "_build_llm", MockLLM)
    monkeypatch.setattr(server, "CONFIG", AgentConfig(
        leader=LeaderConfig(max_tokens=12345),
        run_budget=RunBudgetConfig(max_total_tokens=configured),
    ))
    orchestrator, leader = server._build_leader_runtime()
    try:
        assert orchestrator.budget.max_total_tokens == expected
        assert leader.max_tokens == 12345
    finally:
        orchestrator.close()


@pytest.mark.parametrize("raw", ["0", "-1", "true", "1.5", "'3000'"])
def test_invalid_yaml_root_limit_is_rejected_instead_of_silently_falling_back(tmp_path, raw):
    path = tmp_path / "agent.yaml"
    path.write_text(f"run_budget:\n  max_total_tokens: {raw}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="run_budget.max_total_tokens"):
        load_agent_config(path)


@pytest.mark.parametrize("raw,expected", [("null", None), ("3000", 3000)])
def test_yaml_root_budget_loads_null_and_positive_values(tmp_path, raw, expected):
    path = tmp_path / "agent.yaml"
    path.write_text(f"run_budget:\n  max_total_tokens: {raw}\n", encoding="utf-8")
    assert load_agent_config(path).run_budget.max_total_tokens == expected


def test_application_root_budget_stops_a_request_even_when_local_leader_budget_fits(monkeypatch):
    calls = []

    class CountedLLM(MockLLM):
        def chat(self, messages, tools=None):
            calls.append(messages)
            return super().chat(messages, tools=tools)

    monkeypatch.setattr(server, "_build_llm", CountedLLM)
    monkeypatch.setattr(server, "CONFIG", AgentConfig(
        leader=LeaderConfig(max_tokens=10000),
        run_budget=RunBudgetConfig(max_total_tokens=1),
    ))
    orchestrator, leader = server._build_leader_runtime()
    try:
        result = orchestrator.run_leader(leader, "Hello")
    finally:
        orchestrator.close()
    assert not result.success
    assert result.stop_reason.startswith("budget:")
    assert result.token_budget["max_total_tokens"] == 1
    assert result.tokens == 0
    assert calls == []
