"""Model names can change independently of providers and endpoint credentials."""

from __future__ import annotations

from dataclasses import replace

import pytest

from app import server
from app.config import AgentConfig, ModelConfig, ModelsConfig

_BUILD_LLM = server._build_llm
_BUILD_FAST_LLM = server._build_fast_llm


@pytest.fixture(autouse=True)
def model_settings(monkeypatch):
    monkeypatch.delenv("REACT_MODEL", raising=False)
    monkeypatch.delenv("FAST_MODEL", raising=False)
    monkeypatch.setattr(server, "CONFIG", AgentConfig())
    monkeypatch.setattr(server, "_build_llm", _BUILD_LLM)
    monkeypatch.setattr(server, "_build_fast_llm", _BUILD_FAST_LLM)
    # Return the resolved immutable spec without constructing a network client.
    monkeypatch.setattr(server, "_llm_for", lambda spec, tier=None: spec)


def configure(monkeypatch, react, fast=None):
    monkeypatch.setattr(
        server, "CONFIG",
        replace(server.CONFIG, models=ModelsConfig(react=react, fast=fast or ModelConfig())),
    )


def test_react_environment_overrides_yaml_without_changing_provider(monkeypatch):
    spec = ModelConfig(
        provider="openai_compatible", model="yaml-model",
        base_url="https://models.example.test/v1", api_key_env="CUSTOM_API_KEY",
        temperature=0.3,
    )
    configure(monkeypatch, spec)
    monkeypatch.setenv("REACT_MODEL", "  deployed-model  ")

    assert server._build_llm() == replace(spec, model="deployed-model")
    assert server.CONFIG.models.react == spec
    assert server._build_worker_llm() == replace(spec, model="deployed-model")


@pytest.mark.parametrize("value", [None, "", "   "])
def test_missing_react_override_preserves_yaml_model(monkeypatch, value):
    spec = ModelConfig(provider="deepseek", model="yaml-model")
    configure(monkeypatch, spec)
    if value is not None:
        monkeypatch.setenv("REACT_MODEL", value)

    assert server._build_llm() == spec


@pytest.mark.parametrize("value", [None, "", "   "])
def test_auto_fast_without_its_own_name_inherits_react_override(monkeypatch, value):
    configure(monkeypatch, ModelConfig(provider="bailian", model="yaml-react"))
    monkeypatch.setenv("REACT_MODEL", "deployed-react")
    if value is not None:
        monkeypatch.setenv("FAST_MODEL", value)

    assert server._build_fast_llm() == server._build_llm()
    assert server._build_fast_llm().model == "deployed-react"


def test_auto_fast_fallback_preserves_injected_model_factory(monkeypatch):
    fake = object()
    monkeypatch.setattr(server, "_build_llm", lambda: fake)

    assert server._build_fast_llm() is fake


def test_auto_fast_override_keeps_react_endpoint_and_uses_fast_temperature(monkeypatch):
    react = ModelConfig(
        provider="openai_compatible", model="yaml-react",
        base_url="https://custom.example.test/v1", api_key_env="CUSTOM_API_KEY",
        temperature=0.4,
    )
    fast = ModelConfig(model="yaml-fast", temperature=0.1)
    configure(monkeypatch, react, fast)
    monkeypatch.setenv("REACT_MODEL", "deployed-react")
    monkeypatch.setenv("FAST_MODEL", "  deployed-fast  ")

    assert server._build_fast_llm() == replace(react, model="deployed-fast", temperature=0.1)
    assert server.CONFIG.models == ModelsConfig(react=react, fast=fast)


def test_auto_fast_yaml_name_is_honored_without_environment_override(monkeypatch):
    react = ModelConfig(provider="bailian", model="yaml-react")
    configure(monkeypatch, react, ModelConfig(model="yaml-fast"))
    monkeypatch.setenv("REACT_MODEL", "deployed-react")

    assert server._build_fast_llm() == replace(react, model="yaml-fast")


def test_explicit_fast_provider_keeps_its_own_endpoint_and_key(monkeypatch):
    fast = ModelConfig(
        provider="openai_compatible", model="yaml-fast",
        base_url="https://fast.example.test/v1", api_key_env="FAST_API_KEY",
        temperature=0.2,
    )
    configure(monkeypatch, ModelConfig(provider="deepseek"), fast)
    monkeypatch.setenv("REACT_MODEL", "deployed-react")
    monkeypatch.setenv("FAST_MODEL", "deployed-fast")

    assert server._build_fast_llm() == replace(fast, model="deployed-fast")


@pytest.mark.parametrize("value", [None, "", "   "])
def test_missing_fast_override_preserves_explicit_fast_yaml_model(monkeypatch, value):
    fast = ModelConfig(provider="bailian", model="yaml-fast")
    configure(monkeypatch, ModelConfig(provider="deepseek"), fast)
    monkeypatch.setenv("REACT_MODEL", "deployed-react")
    if value is not None:
        monkeypatch.setenv("FAST_MODEL", value)

    assert server._build_fast_llm() == fast
