"""Server-created agents must turn the configured threshold into compression."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from agent import LLMResponse, MockLLM
from agent.llm import estimate_tokens
from app import server
from app.config import AgentConfig, ReActLoopConfig


_REPORT = (
    "Shipping delays in the northern corridor were caused by severe winter weather. "
    "Warehouse A processed 12,400 units in March. "
    "The cafeteria introduced a new vegetarian menu. "
    "The company picnic was rescheduled to August. "
    "Marketing launched a campaign with the new logo. "
    "The IT team migrated the inventory database over the weekend. "
) * 8
_TASK = (
    "Why were there shipping delays this winter? "
    + "Preserve the deadline 2026-09-17 and the quantity 12,400 exactly. " * 10
)


class _NoModelCallsLLM(MockLLM):
    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> LLMResponse:
        raise AssertionError("This transcript must not require model summarization.")

    def embed(self, text: str) -> List[float]:
        raise AssertionError("The default compressor must not request embeddings.")


@pytest.fixture
def isolated_server(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    for name in (
        "AUTH", "SESSION", "CHECKPOINT", "JOBS", "SANDBOX", "EXPERIENCE",
        "RAG", "MEMORY", "MEMORY_DICTIONARY",
    ):
        monkeypatch.setenv(f"{name}_DB_PATH", str(tmp_path / f"{name.lower()}.sqlite"))
    for name in ("RAG_PIPELINE", "MEMORY_MANAGER", "SKILL_REPOSITORY", "SANDBOX_MANAGER"):
        monkeypatch.setattr(server, name, None)
    monkeypatch.setattr(server, "_build_llm", _NoModelCallsLLM)
    monkeypatch.setattr(server, "_build_worker_llm", _NoModelCallsLLM)


@pytest.mark.parametrize("agent_name", ["leader", "researcher", "analyst", "generalist"])
@pytest.mark.parametrize(
    ("fraction", "should_compress"),
    [(0.99, False), (0.001, True)],
    ids=["below-threshold", "above-threshold"],
)
def test_server_agents_apply_compression_threshold_and_preserve_protected_context(
    isolated_server: None,
    monkeypatch: pytest.MonkeyPatch,
    agent_name: str,
    fraction: float,
    should_compress: bool,
) -> None:
    monkeypatch.setattr(
        server, "CONFIG",
        AgentConfig(react_loop=ReActLoopConfig(compress_at_fraction=fraction)),
    )
    orchestrator, leader = server._build_leader_runtime()
    try:
        agent = leader if agent_name == "leader" else orchestrator.registry.create(agent_name)
        ctx = agent._loop._prepare_context(_TASK, None)
        ctx.add_message(
            "assistant", _REPORT,
            tool_calls=[{
                "id": "lookup-report", "type": "function",
                "function": {"name": "lookup", "arguments": "{}"},
            }],
        )
        ctx.add_message("tool", _REPORT, tool_call_id="lookup-report")
        ctx.add_message(
            "assistant", _REPORT, _protected_context=True,
            tool_calls=[{
                "id": "lookup-protected", "type": "function",
                "function": {"name": "lookup", "arguments": "{}"},
            }],
        )
        ctx.add_message(
            "tool", _REPORT, tool_call_id="lookup-protected", _protected_context=True,
        )
        ctx.add_message("user", _TASK)
        original = deepcopy(ctx.messages)
        prompt_tokens = sum(estimate_tokens(message["content"]) for message in original)
        assert (prompt_tokens >= fraction * agent.max_tokens) == should_compress

        managed, saved = agent._loop._manage_context(ctx)

        assert ctx.messages == original
        assert len(managed) == len(original)
        assert managed[0]["content"] == agent.system_prompt
        for before, after in zip(original, managed):
            if before["role"] in ("system", "user") or before.get("_protected_context"):
                assert after == before
            elif should_compress:
                assert estimate_tokens(after["content"]) < estimate_tokens(before["content"])
                assert "Shipping delays" in after["content"]
                assert {key: value for key, value in after.items() if key != "content"} == {
                    key: value for key, value in before.items() if key != "content"
                }
        if should_compress:
            assert saved > 0
        else:
            assert saved == 0
            assert managed == original
    finally:
        orchestrator.close()
