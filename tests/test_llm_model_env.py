"""Provider model settings must reach requests without leaking across providers."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Type

import pytest

from agent.llm import BailianLLM, DeepSeekLLM, MockLLM, OpenAILLM


_PROVIDERS = [
    (OpenAILLM, "OPENAI_MODEL", "gpt-4o-mini"),
    (DeepSeekLLM, "DEEPSEEK_MODEL", "deepseek-chat"),
    (BailianLLM, "BAILIAN_MODEL", "qwen-plus"),
]
_MODEL_ENV_VARS = [
    "OPENAI_MODEL", "DEEPSEEK_MODEL", "BAILIAN_MODEL",
    "OPENAI_EMBED_MODEL", "BAILIAN_EMBED_MODEL",
]


class _FakeOpenAI:
    def __init__(self, **kwargs: Any) -> None:
        self.chat_requests: List[Dict[str, Any]] = []
        self.embedding_requests: List[Dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._chat))
        self.embeddings = SimpleNamespace(create=self._embed)

    def _chat(self, **kwargs: Any) -> SimpleNamespace:
        self.chat_requests.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=[]))],
            usage=SimpleNamespace(prompt_tokens=2, completion_tokens=1),
        )

    def _embed(self, **kwargs: Any) -> SimpleNamespace:
        self.embedding_requests.append(kwargs)
        return SimpleNamespace(data=[SimpleNamespace(embedding=[0.25, 0.75])])


@pytest.fixture(autouse=True)
def _offline_provider_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _MODEL_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    for provider in ("OPENAI", "DEEPSEEK", "BAILIAN"):
        monkeypatch.setenv(f"{provider}_API_KEY", "offline-test-key")
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=_FakeOpenAI))


@pytest.mark.parametrize("provider,env_name,default", _PROVIDERS)
@pytest.mark.parametrize("env_value", [None, "", " \t\n "])
def test_unset_or_blank_chat_model_keeps_provider_default(
    monkeypatch: pytest.MonkeyPatch, provider: Type[OpenAILLM],
    env_name: str, default: str, env_value: Optional[str],
) -> None:
    if env_value is not None:
        monkeypatch.setenv(env_name, env_value)

    llm = provider()
    assert llm.chat([{"role": "user", "content": "hello"}]).content == "ok"
    assert llm._client.chat_requests[0]["model"] == default


@pytest.mark.parametrize("provider,env_name,default", _PROVIDERS)
def test_provider_chat_model_uses_its_trimmed_environment_value(
    monkeypatch: pytest.MonkeyPatch, provider: Type[OpenAILLM],
    env_name: str, default: str,
) -> None:
    for _, other_env_name, _ in _PROVIDERS:
        monkeypatch.setenv(other_env_name, "another-provider-model")
    monkeypatch.setenv(env_name, " \tconfigured-model\n")

    llm = provider()
    llm.chat([{"role": "user", "content": "hello"}])
    assert llm._client.chat_requests[0]["model"] == "configured-model"


@pytest.mark.parametrize("provider,env_name,default", _PROVIDERS)
def test_explicit_chat_model_overrides_environment(
    monkeypatch: pytest.MonkeyPatch, provider: Type[OpenAILLM],
    env_name: str, default: str,
) -> None:
    monkeypatch.setenv(env_name, "environment-model")

    llm = provider(model="explicit-model")
    llm.chat([{"role": "user", "content": "hello"}])
    assert llm._client.chat_requests[0]["model"] == "explicit-model"


@pytest.mark.parametrize("provider,env_name,default", _PROVIDERS)
def test_other_providers_model_settings_do_not_override_defaults(
    monkeypatch: pytest.MonkeyPatch, provider: Type[OpenAILLM],
    env_name: str, default: str,
) -> None:
    for name in _MODEL_ENV_VARS:
        if name != env_name:
            monkeypatch.setenv(name, "another-provider-model")

    llm = provider()
    llm.chat([{"role": "user", "content": "hello"}])
    assert llm._client.chat_requests[0]["model"] == default


@pytest.mark.parametrize("env_value", [None, "", " \t\n "])
def test_unset_or_blank_openai_embedding_model_keeps_default(
    monkeypatch: pytest.MonkeyPatch, env_value: Optional[str],
) -> None:
    if env_value is not None:
        monkeypatch.setenv("OPENAI_EMBED_MODEL", env_value)
    monkeypatch.setenv("BAILIAN_EMBED_MODEL", "another-provider-embedding")

    llm = OpenAILLM()
    assert llm.embed("sample") == [0.25, 0.75]
    assert llm._client.embedding_requests[0]["model"] == "text-embedding-3-small"


@pytest.mark.parametrize("explicit_model,expected", [
    (None, "configured-embedding"),
    ("explicit-embedding", "explicit-embedding"),
])
def test_openai_embedding_model_honors_environment_and_explicit_override(
    monkeypatch: pytest.MonkeyPatch, explicit_model: Optional[str], expected: str,
) -> None:
    monkeypatch.setenv("OPENAI_EMBED_MODEL", " \tconfigured-embedding\n")

    llm = OpenAILLM(embed_model=explicit_model)
    llm.embed("sample")
    assert llm._client.embedding_requests[0]["model"] == expected


@pytest.mark.parametrize("bailian_embedding,expected", [
    (None, "text-embedding-v3"),
    ("bailian-embedding", "bailian-embedding"),
])
def test_openai_embedding_setting_preserves_other_provider_behavior(
    monkeypatch: pytest.MonkeyPatch,
    bailian_embedding: Optional[str], expected: str,
) -> None:
    monkeypatch.setenv("OPENAI_EMBED_MODEL", "openai-only-embedding")
    if bailian_embedding is not None:
        monkeypatch.setenv("BAILIAN_EMBED_MODEL", bailian_embedding)

    bailian = BailianLLM()
    bailian.embed("sample")
    assert bailian._client.embedding_requests[0]["model"] == expected
    deepseek = DeepSeekLLM()
    assert deepseek.embed("sample") == MockLLM().embed("sample")
    assert deepseek._client.embedding_requests == []
