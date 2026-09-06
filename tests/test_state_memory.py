"""Context windowing must not turn compression into a permission change."""

from __future__ import annotations

from agent import LLMResponse, MockLLM, ShortTermMemory, Usage
from agent.memory.integrity import PROTECTED_CONTEXT_KEY
from agent.token_budget import TokenBudget, budget_scope


class _SummaryLLM(MockLLM):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def chat(self, messages, tools=None):
        self.calls += 1
        return LLMResponse(content="Derived background.", usage=Usage(40, 10))


def test_protected_user_instructions_are_retained_without_duplicate_summarization():
    llm = _SummaryLLM()
    memory = ShortTermMemory(llm, window=1, max_tokens=20)
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "Keep changes local.", PROTECTED_CONTEXT_KEY: True},
        {"role": "user", "content": "Continue.", PROTECTED_CONTEXT_KEY: True},
    ]

    assert memory.manage(messages) == messages
    assert llm.calls == 0


def test_short_term_summary_is_background_and_charges_the_active_budget():
    llm = _SummaryLLM()
    memory = ShortTermMemory(llm, window=1, max_tokens=20)
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "Keep changes local.", PROTECTED_CONTEXT_KEY: True},
        {"role": "assistant", "content": "Many old diagnostic observations."},
        {"role": "user", "content": "Continue.", PROTECTED_CONTEXT_KEY: True},
    ]
    budget = TokenBudget(1000)
    with budget_scope(budget):
        result = memory.manage(messages)

    assert [m["role"] for m in result] == ["system", "assistant", "user", "user"]
    assert result[2] == messages[1]
    assert result[3] == messages[-1]
    assert budget.total_tokens == 50 and llm.calls == 1


def test_protected_member_retains_the_entire_tool_call_group():
    llm = _SummaryLLM()
    memory = ShortTermMemory(llm, window=1, max_tokens=20)
    call = {"role": "assistant", "content": "", "tool_calls": [
        {"id": "read-1", "type": "function", "function": {"name": "read", "arguments": "{}"}},
        {"id": "read-2", "type": "function", "function": {"name": "read", "arguments": "{}"}},
    ]}
    observations = [
        {"role": "tool", "content": "first", "tool_call_id": "read-1", PROTECTED_CONTEXT_KEY: True},
        {"role": "tool", "content": "second", "tool_call_id": "read-2"},
    ]
    messages = [
        {"role": "system", "content": "system"},
        {"role": "assistant", "content": "Earlier background."},
        call, *observations,
        {"role": "user", "content": "Continue.", PROTECTED_CONTEXT_KEY: True},
    ]

    result = memory.manage(messages)

    index = result.index(call)
    assert result[index:index + 3] == [call, *observations]
