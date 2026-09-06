"""Large raw observations remain inspectable while model inputs stay bounded."""
import json

from agent import LLMResponse, ReActAgent, RecoverableToolError, ToolCall, ToolRegistry, Usage, tool
from agent.state.memory import ShortTermMemory


def test_large_log_and_small_summary_fit_next_prompt_without_losing_raw_trace():
    raw = "unrelated debug line\n" * 15_000
    @tool
    def get_log() -> str:
        return raw
    @tool
    def get_summary() -> str:
        return '{"error":"E42","count":3}'
    class Model:
        count = 0
        def chat(self, messages, tools=None):
            self.count += 1
            if self.count == 1:
                return LLMResponse(tool_calls=[ToolCall("a", "get_log", {}), ToolCall("b", "get_summary", {})], usage=Usage(100, 20))
            logs = [m["content"] for m in messages if m.get("name") == "get_log"]
            assert logs and len(logs[0]) <= 2400
            assert "retained as" in logs[0]
            assert any(m.get("content") == '{"error":"E42","count":3}' for m in messages)
            return LLMResponse(content='{"error":"E42","count":3}', usage=Usage(900, 20))
    model = Model()
    result = ReActAgent(model, ToolRegistry([get_log, get_summary]), max_tokens=6000,
                        short_term=ShortTermMemory(model, max_tokens=1200)).run("Give error and count")
    assert result.success and json.loads(result.answer)["count"] == 3
    assert result.trajectory[0]["tool_calls"][0]["observation"] == raw


def test_budget_stop_does_not_return_entire_large_observation():
    @tool
    def get_log() -> str:
        return "log detail " * 25_000
    class Model:
        def chat(self, messages, tools=None):
            return LLMResponse(tool_calls=[ToolCall("a", "get_log", {})], usage=Usage(50, 10))
    result = ReActAgent(Model(), ToolRegistry([get_log]), max_steps=1).run("Read log")
    assert not result.success and len(result.answer) < 2200
    assert len(result.trajectory[0]["tool_calls"][0]["observation"]) > 200_000


def test_repeated_noise_is_compacted_without_losing_a_middle_structured_record():
    from agent.state.context import ExecutionContext
    from agent.tool_outputs import bounded_observation
    ctx = ExecutionContext()
    critical = '{"failed_test":"middle-record","code":"E42"}'
    raw = "heartbeat\n" * 20_000 + critical + "\n" + "cleanup\n" * 20_000
    preview = bounded_observation(ctx, raw, max_chars=600)
    assert len(preview) <= 600 and critical in preview
    assert "20000 consecutive times" in preview
    assert next(iter(ctx.state["__tool_outputs__"].values()))["text"] == raw


def test_multiple_large_outputs_fit_whole_context_with_tool_schemas_and_small_evidence():
    from agent.trigger.react_loop import _prompt_tokens
    raw = "\n".join(f"unique record {i} unrelated details" for i in range(10_000))
    @tool
    def get_log(part: str) -> str:
        return part + raw
    @tool
    def get_summary() -> str:
        return '{"code":"E42"}'
    class Model:
        count = 0
        def chat(self, messages, tools=None):
            self.count += 1
            assert _prompt_tokens(messages, tools) <= 1200
            if self.count == 1:
                return LLMResponse(tool_calls=[ToolCall("a", "get_log", {"part":"A"}),
                    ToolCall("b", "get_log", {"part":"B"}), ToolCall("c", "get_summary", {})], usage=Usage(100, 20))
            assert any(m.get("content") == '{"code":"E42"}' for m in messages)
            assert {m["tool_call_id"] for m in messages if m["role"] == "tool"} == {"a", "b", "c"}
            assert any(m.get("content") == "Read all logs; do not modify files." for m in messages)
            return LLMResponse(content="E42", usage=Usage(1100, 10))
    model = Model()
    result = ReActAgent(model, ToolRegistry([get_log, get_summary]), max_tokens=6000,
        short_term=ShortTermMemory(model, max_tokens=1200)).run("Read all logs; do not modify files.")
    assert result.success
    assert result.trajectory[0]["tool_calls"][0]["observation"] == "A" + raw
    assert result.trajectory[0]["tool_calls"][1]["observation"] == "B" + raw


def test_context_fit_never_discards_instructions_to_make_schema_space():
    import pytest
    from agent.state.context import ExecutionContext
    from agent.token_budget import BudgetExceeded
    from agent.tool_outputs import fit_tool_context
    from agent.trigger.react_loop import _prompt_tokens
    messages = [{"role":"user", "content":"Original restriction. " * 500, "_protected_context":True}]
    with pytest.raises(BudgetExceeded, match="preserved instructions"):
        fit_tool_context(ExecutionContext(), messages, [], max_tokens=100, token_counter=_prompt_tokens)
    assert len(messages[0]["content"]) > 1000


def test_untrusted_preview_prefix_cannot_prevent_context_reduction():
    from agent.state.context import ExecutionContext
    from agent.tool_outputs import fit_tool_context
    from agent.trigger.react_loop import _prompt_tokens
    messages = [{"role":"tool", "content":"[Tool output preview;" + "x" * 10_000, "tool_call_id":"a"}]
    managed = fit_tool_context(ExecutionContext(), messages, [], max_tokens=100, token_counter=_prompt_tokens)
    assert _prompt_tokens(managed, []) <= 100
    assert managed[0]["tool_call_id"] == "a"


def test_verbose_tool_reasoning_is_bounded_in_context_but_complete_in_trace():
    thought = ("Intermediate deliberation. " * 1200).strip()
    final = ("Full final answer. " * 400).strip()
    @tool
    def lookup() -> str:
        return "verified result"
    class Model:
        count = 0
        def chat(self, messages, tools=None):
            self.count += 1
            if self.count == 1:
                return LLMResponse(content=thought, tool_calls=[ToolCall("a", "lookup", {})], usage=Usage(100, 8000))
            assistant = next(m for m in messages if m.get("tool_calls"))
            assert len(assistant["content"]) < 1150
            assert assistant["tool_calls"][0]["function"]["name"] == "lookup"
            assert any(m.get("content") == "verified result" for m in messages)
            return LLMResponse(content=final, usage=Usage(500, 2000))
    result = ReActAgent(Model(), ToolRegistry([lookup])).run("Read the value")
    assert result.success and result.answer == final
    assert result.trajectory[0]["thought"] == thought


def test_large_recoverable_error_stays_failed_and_triggers_bounded_reflection():
    @tool
    def broken_read() -> str:
        raise RecoverableToolError("Detailed service failure: " + "x" * 2000)

    class Model:
        count = 0

        def chat(self, messages, tools=None):
            self.count += 1
            if self.count == 1:
                return LLMResponse(tool_calls=[ToolCall("a", "broken_read", {})], usage=Usage(10, 5))
            errors = [m["content"] for m in messages if m.get("name") == "broken_read"]
            assert errors and len(errors[0]) <= 256
            if self.count == 2:
                assert tools is None
                return LLMResponse(content="The read failed; report the failure honestly.", usage=Usage(10, 5))
            return LLMResponse(content="The service failed to supply the requested data.", usage=Usage(10, 5))

    model = Model()
    result = ReActAgent(model, ToolRegistry([broken_read]), max_tool_output_chars=256).run("Read data")
    failed_call = result.trajectory[0]["tool_calls"][0]
    assert failed_call["ok"] is False
    assert failed_call["observation"].startswith("ERROR") and len(failed_call["observation"]) > 2000
    assert result.trajectory[1]["observation"] == "reflection"
    assert model.count == 3 and result.answer == "The service failed to supply the requested data."
