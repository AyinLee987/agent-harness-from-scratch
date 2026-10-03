"""Keep provider protection and account admission attached to the intended tier and owner."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

import agent
from agent import AgentGateway, MockLLM, UserLimitExceeded
from agent.auth import current_user
from agent.metrics import MetricsRegistry
from agent.provider_gate import ProviderGate, ProviderLimits
from app import server
from app.config import AgentConfig, ModelConfig, ModelsConfig, ProviderLimitsConfig

_BUILD_LLM = server._build_llm
_BUILD_FAST_LLM = server._build_fast_llm


@pytest.fixture
def gates(monkeypatch):
    result = {
        tier: ProviderGate(tier, ProviderLimits(rpm=rpm), clock=lambda: 0.0, registry=MetricsRegistry())
        for tier, rpm in (("react", 60), ("fast", 20))
    }
    monkeypatch.setattr(server, "PROVIDER_GATES", result)
    return result


@pytest.mark.parametrize("provider", ["deepseek", "bailian", "openai", "openai_compatible"])
@pytest.mark.parametrize("tier", [None, "react", "fast"])
def test_explicit_provider_receives_the_selected_gate(monkeypatch, gates, provider, tier):
    captured = []

    def build(**kwargs):
        captured.append(kwargs)
        return SimpleNamespace(**kwargs)

    monkeypatch.setattr(server, "DeepSeekLLM", build)
    monkeypatch.setattr(agent, "BailianLLM", build)
    monkeypatch.setattr(agent, "OpenAILLM", build)
    monkeypatch.setenv("FIXTURE_API_KEY", "fixture")
    spec = ModelConfig(provider=provider, model="fixture", temperature=0.2, max_output_tokens=123,
                       base_url="https://fixture.invalid/v1", api_key_env="FIXTURE_API_KEY")
    model = server._llm_for(spec, tier=tier)
    assert model.gate is gates.get(tier)
    assert model.retry_policy is server.RETRY_POLICY
    assert model.model == "fixture"
    assert model.temperature == 0.2
    assert model.max_output_tokens == 123
    assert len(captured) == 1
    if provider in ("openai", "openai_compatible"):
        assert model.base_url == spec.base_url
        assert model.api_key == "fixture"


@pytest.mark.parametrize("provider", ["deepseek", "openai", "mock"])
def test_auto_provider_chain_passes_the_gate_only_to_real_providers(monkeypatch, gates, provider):
    for name in ("DEEPSEEK_API_KEY", "OPENAI_API_KEY", "USE_OPENAI"):
        monkeypatch.delenv(name, raising=False)
    calls = []

    def build(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(**kwargs)

    monkeypatch.setattr(server, "DeepSeekLLM", build)
    monkeypatch.setattr(agent, "OpenAILLM", build)
    if provider == "deepseek":
        monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture")
    if provider != "mock":
        monkeypatch.setenv("OPENAI_API_KEY", "fixture")
        monkeypatch.setenv("USE_OPENAI", "1")
    model = server._llm_for(ModelConfig(), tier="fast")
    if provider == "mock":
        assert type(model) is MockLLM
        assert calls == []
        assert not hasattr(model, "_gate")
    else:
        assert model.gate is gates["fast"]
        assert model.retry_policy is server.RETRY_POLICY
        assert len(calls) == 1


def test_mock_latency_receives_fault_settings_policy_and_gate(monkeypatch, gates):
    for name, value in {"MIN_MS": "0", "MAX_MS": "0", "TOKEN_DELAY_MS": "0", "SEED": "17",
                        "ERROR_RATE": "0.2", "ERROR_KIND": "503", "RETRY_AFTER_SECONDS": "2.5"}.items():
        monkeypatch.setenv("MOCK_LLM_" + name, value)
    model = server._llm_for(ModelConfig(provider="mock_latency"), tier="react")
    assert model._gate is gates["react"]
    assert model.retry_policy is server.RETRY_POLICY
    assert model.error_rate == 0.2
    assert model.error_kind == "503"
    assert model.retry_after_seconds == 2.5
    assert model.min_ms == model.max_ms == model.token_delay_ms == 0
    assert type(server._llm_for(ModelConfig(provider="mock"), tier="react")) is MockLLM


def test_mock_latency_fault_environment_defaults(monkeypatch, gates):
    for name in ("ERROR_RATE", "ERROR_KIND", "RETRY_AFTER_SECONDS"):
        monkeypatch.delenv("MOCK_LLM_" + name, raising=False)
    model = server._llm_for(ModelConfig(provider="mock_latency"))
    assert model._gate is None
    assert model.error_rate == 0
    assert model.error_kind == "mixed"
    assert model.retry_after_seconds == 1


@pytest.mark.parametrize("fast", [ModelConfig(provider="mock_latency"), ModelConfig(model="named-fast")])
def test_fast_resolution_keeps_fast_gate_when_copying_react_spec(monkeypatch, gates, fast):
    monkeypatch.delenv("REACT_MODEL", raising=False)
    monkeypatch.delenv("FAST_MODEL", raising=False)
    react = ModelConfig(provider="mock_latency", limits=ProviderLimitsConfig(rpm=60))
    fast = replace(fast, limits=ProviderLimitsConfig(rpm=20))
    monkeypatch.setattr(server, "CONFIG", replace(AgentConfig(), models=ModelsConfig(react, fast)))
    monkeypatch.setattr(server, "_build_llm", _BUILD_LLM)
    monkeypatch.setattr(server, "_build_fast_llm", _BUILD_FAST_LLM)
    assert server._build_llm()._gate is gates["react"]
    assert server._build_worker_llm()._gate is gates["react"]
    assert server._build_fast_llm()._gate is gates["fast"]
    assert server._build_fast_llm()._gate.limits.rpm == 20


def test_unnamed_auto_fast_fallback_keeps_react_gate_and_injection(monkeypatch, gates):
    monkeypatch.delenv("FAST_MODEL", raising=False)
    monkeypatch.setattr(server, "CONFIG", replace(
        AgentConfig(), models=ModelsConfig(react=ModelConfig(provider="mock_latency")),
    ))
    monkeypatch.setattr(server, "_build_llm", _BUILD_LLM)
    monkeypatch.setattr(server, "_build_fast_llm", _BUILD_FAST_LLM)
    assert server._build_fast_llm()._gate is gates["react"]
    injected = MockLLM()
    monkeypatch.setattr(server, "_build_llm", lambda: injected)
    assert server._build_fast_llm() is injected


@pytest.mark.parametrize("reason,detail", [
    ("concurrency", "Too many concurrent runs for this account."),
    ("rate", "Too many runs for this account; retry later."),
])
@pytest.mark.parametrize("seconds,header", [(0, "1"), (0.1, "1"), (1.1, "2"), (60, "60")])
def test_user_limit_maps_to_429_with_rounded_up_retry_after(reason, detail, seconds, header):
    error = server._gateway_http_error(UserLimitExceeded(reason, seconds))
    assert error.status_code == 429
    assert error.detail == detail
    assert error.headers == {"Retry-After": header}


def test_admission_captures_account_once_and_releases_its_lease(monkeypatch):
    gateway = AgentGateway(max_concurrency=3, per_user_max_inflight=1, per_user_rate_limit=10)
    monkeypatch.setattr(server, "GATEWAY", gateway)

    async def check():
        token = current_user.set(SimpleNamespace(user_id="alice-private"))
        first = second = None
        try:
            first = await server._admit("first")
            assert first.trace_id == "first"
            with pytest.raises(UserLimitExceeded) as caught:
                await server._admit("second")
            assert caught.value.reason == "concurrency"
            current_user.set(SimpleNamespace(user_id="bob-private"))
            second = await server._admit("other")
            first.release()
            assert gateway.snapshot_users()["inflight"] == 1
            with pytest.raises(UserLimitExceeded):
                await server._admit("bob-again")
            current_user.set(SimpleNamespace(user_id="alice-private"))
            third = await server._admit("alice-again")
            third.release()
        finally:
            if first is not None:
                first.release()
            if second is not None:
                second.release()
            current_user.reset(token)
        assert gateway.snapshot_users()["inflight"] == 0
        assert gateway.concurrency_guard.available == 3

    asyncio.run(check())


def test_unbound_admission_skips_account_limits(monkeypatch):
    gateway = AgentGateway(max_concurrency=2, per_user_max_inflight=1, per_user_rate_limit=1)
    monkeypatch.setattr(server, "GATEWAY", gateway)

    async def check():
        token = current_user.set(None)
        tickets = []
        try:
            for _ in range(2):
                tickets.append(await server._admit())
            assert gateway.snapshot_users() == {"tracked": 0, "inflight": 0}
        finally:
            for ticket in tickets:
                ticket.release()
            current_user.reset(token)

    asyncio.run(check())


@pytest.mark.parametrize("endpoint", ["run", "stream"])
def test_user_rejections_reach_run_and_stream_as_http_429(monkeypatch, endpoint):
    async def reject(*args, **kwargs):
        raise UserLimitExceeded("rate", 1.2)

    monkeypatch.setattr(server, "_admit", reject)
    monkeypatch.setattr(server, "CHECKPOINT_STORE", agent.InMemoryCheckpointStore())
    monkeypatch.setattr(server, "SKILL_REPOSITORY", None)

    async def check():
        with pytest.raises(HTTPException) as caught:
            if endpoint == "run":
                await server.run(server.RunRequest(task="hello"))
            else:
                await server.stream(task="hello")
        assert caught.value.status_code == 429
        assert caught.value.headers == {"Retry-After": "2"}
        assert caught.value.detail == "Too many runs for this account; retry later."

    asyncio.run(check())


@pytest.mark.parametrize("enabled", [False, True])
def test_health_exposes_provider_snapshots_and_aggregate_users_only(monkeypatch, gates, enabled):
    gateway = AgentGateway(per_user_max_inflight=2)
    monkeypatch.setattr(server, "GATEWAY", gateway if enabled else None)
    monkeypatch.setattr(server, "RUN_EXECUTOR", None)
    monkeypatch.setattr(server, "MODEL_NAME", "cached")
    permit = gates["react"].acquire(1)
    try:
        with gateway.admit(subject="private-user-id"):
            payload = asyncio.run(server.health())
            assert payload["providers"] == {tier: gate.snapshot() for tier, gate in gates.items()}
            assert payload["providers"]["react"]["inflight"] == 1
            if enabled:
                assert payload["gateway"]["users"] == {"tracked": 1, "inflight": 1}
            else:
                assert set(payload) == {"status", "model", "tools", "providers"}
                assert "gateway" not in payload
            assert "private-user-id" not in json.dumps(payload)
    finally:
        permit.complete(agent.PermitOutcome.CANCELLED)
