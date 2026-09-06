"""The V4 estimator must count provider framing without changing the request."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.llm import DeepSeekLLM
from agent import token_estimation
from agent.token_estimation import DeepSeekV4TokenEstimator, is_deepseek_v4_model


TOOLS = [{"type": "function", "function": {
    "name": "lookup", "description": "查找工单", "parameters": {
        "type": "object", "properties": {"ticket_id": {"type": "string"}}, "required": ["ticket_id"],
    },
}}]


@pytest.fixture(scope="module")
def estimator():
    pytest.importorskip("tokenizers")
    return DeepSeekV4TokenEstimator()


@pytest.mark.parametrize("text,raw", [
    ("Hello", 5), ("你好，世界 🌍", 9), ("日本語のテスト", 7),
    ("مرحبا بالعالم", 10), ("café e\u0301 😀", 11),
])
def test_pinned_unicode_counts_include_chat_special_tokens(estimator, text, raw):
    count = estimator.estimate([{"role": "user", "content": text}])
    assert count.raw_tokens == raw
    assert count.tokens == raw + 16
    assert count.method == "deepseek_v4_official"
    assert count.fallback_reason is None
    assert count.as_dict()["tokenizer_sha256"] == token_estimation.TOKENIZER_SHA256


def test_tool_templates_and_missing_system_message_are_counted(estimator):
    messages = [{"role": "user", "content": "查询 T1"}]
    result = estimator.estimate(messages, TOOLS)
    assert result.raw_tokens == 277
    assert result.tokens == 293
    assert result == estimator.estimate([{"role": "system", "content": ""}] + messages, TOOLS)
    assert result.raw_tokens > estimator.estimate(messages).raw_tokens + 200


def test_special_tokens_are_recognized_without_an_extra_automatic_bos(estimator):
    marker_text = "<｜begin▁of▁sentence｜><｜Assistant｜></think>"
    result = estimator.estimate([{"role": "user", "content": marker_text}])
    assert result.raw_tokens == 7
    rendered = estimator._encoder.encode_messages([{"role": "user", "content": "Hello"}], thinking_mode="chat")
    assert rendered.count("<｜begin▁of▁sentence｜>") == 1
    assert len(estimator._tokenizer.encode(rendered, add_special_tokens=False).ids) == 5


def test_tool_arguments_nested_values_and_result_order_survive_conversion(estimator):
    arguments = {"text": '引号"与换行\n', "enabled": False, "value": None,
                 "nested": {"ids": [1, "二"], "amount": 1.5}}
    messages = [
        {"role": "user", "content": "Read both records"},
        {"role": "assistant", "content": "Fetching", "tool_calls": [
            {"id": "first", "type": "function", "function": {"name": "lookup", "arguments": arguments}},
            {"id": "second", "type": "function", "function": {"name": "lookup", "arguments": '{"ticket_id":"T2"}'}},
        ]},
        {"role": "tool", "tool_call_id": "second", "name": "lookup", "content": "SECOND RESULT"},
        {"role": "tool", "tool_call_id": "first", "name": "lookup", "content": "FIRST RESULT"},
        {"role": "user", "content": "Summarize both"},
    ]
    original_messages, original_tools = deepcopy(messages), deepcopy(TOOLS)
    result = estimator.estimate(messages, TOOLS)
    encoded_messages, unsupported = token_estimation._prepare_messages(messages, TOOLS)
    assert not unsupported
    rendered = estimator._encoder.encode_messages(encoded_messages, thinking_mode="chat")
    assert 'parameter name="enabled" string="false">false<' in rendered
    assert 'parameter name="value" string="false">null<' in rendered
    assert '"ids": [1, "二"]' in rendered and '引号"与换行\n' in rendered
    assert rendered.index("FIRST RESULT") < rendered.index("SECOND RESULT")
    assert "Summarize both" in rendered
    assert result.raw_tokens > estimator.estimate(original_messages[:1], TOOLS).raw_tokens
    string_arguments = deepcopy(messages)
    string_arguments[1]["tool_calls"][0]["function"]["arguments"] = json.dumps(arguments, ensure_ascii=False)
    assert estimator.estimate(string_arguments, TOOLS) == result
    assert messages == original_messages and TOOLS == original_tools


def test_thinking_mode_is_explicit_and_keeps_the_requested_template(estimator):
    messages = [
        {"role": "user", "content": "Read T1"},
        {"role": "assistant", "content": "", "reasoning_content": "Need to inspect T1 first. " * 20,
         "tool_calls": [{"id": "one", "type": "function", "function": {"name": "lookup", "arguments": '{"ticket_id":"T1"}'}}]},
        {"role": "tool", "tool_call_id": "one", "content": "T1 is open"},
    ]
    chat = estimator.estimate(messages, TOOLS, thinking_mode="chat")
    thinking = estimator.estimate(messages, TOOLS, thinking_mode="thinking")
    assert chat.thinking_mode == "chat" and thinking.thinking_mode == "thinking"
    assert thinking.raw_tokens > chat.raw_tokens
    with pytest.raises(ValueError, match="thinking_mode"):
        estimator.estimate(messages, thinking_mode="enabled")


def test_large_prompt_uses_the_explicit_one_percent_margin(estimator):
    result = estimator.estimate([{"role": "user", "content": "The quick brown fox. " * 5000}])
    assert result.raw_tokens > 1600
    assert result.margin == (result.raw_tokens + 99) // 100
    assert result.tokens == result.raw_tokens + result.margin


def test_missing_optional_dependency_uses_full_encoded_utf8_fallback(monkeypatch, estimator):
    def unavailable(data):
        raise ModuleNotFoundError("tokenizers")

    monkeypatch.setattr(token_estimation, "_make_tokenizer", unavailable)
    fallback = DeepSeekV4TokenEstimator().estimate([{"role": "user", "content": "查询 T1 🌍"}], TOOLS)
    accurate = estimator.estimate([{"role": "user", "content": "查询 T1 🌍"}], TOOLS)
    assert fallback.method == "deepseek_v4_utf8_fallback"
    assert fallback.fallback_reason == "optional_tokenizers_dependency_unavailable"
    assert fallback.tokenizers_version is None
    assert fallback.raw_tokens == fallback.rendered_utf8_bytes
    assert fallback.tokens > accurate.tokens
    assert fallback.raw_tokens > len(json.dumps({"messages": [{"role": "user", "content": "查询 T1 🌍"}], "tools": TOOLS}, ensure_ascii=False).encode("utf-8"))


@pytest.mark.parametrize("filename", ["tokenizer.json", "encoding_dsv4.py", "LICENSE"])
def test_asset_corruption_fails_loud_instead_of_using_fallback(monkeypatch, tmp_path, filename):
    for name in ("tokenizer.json", "encoding_dsv4.py", "LICENSE"):
        (tmp_path / name).write_bytes((token_estimation.ASSET_DIRECTORY / name).read_bytes())
    target = tmp_path / filename
    target.write_bytes(target.read_bytes() + b"modified")
    monkeypatch.setattr(token_estimation, "ASSET_DIRECTORY", tmp_path)
    with pytest.raises(RuntimeError, match="SHA256"):
        DeepSeekV4TokenEstimator().estimate([{"role": "user", "content": "hello"}])


def test_instantiation_is_lazy_and_never_fetches_missing_assets(monkeypatch, tmp_path):
    import urllib.request

    def network_forbidden(*args, **kwargs):
        raise AssertionError("Token estimation must not use the network")

    monkeypatch.setattr(urllib.request, "urlopen", network_forbidden)
    monkeypatch.setattr(token_estimation, "ASSET_DIRECTORY", tmp_path)
    instance = DeepSeekV4TokenEstimator()
    with pytest.raises(RuntimeError, match="unavailable"):
        instance.estimate([{"role": "user", "content": "hello"}])


@pytest.mark.parametrize("model,known", [
    ("deepseek-v4-flash", True), ("deepseek-v4-pro", True),
    ("deepseek-chat", False), ("deepseek-reasoner", False),
    ("deepseek-v4-flash-unknown-future", False), ("another-v4-model", False),
])
def test_only_explicit_v4_models_use_this_template(model, known):
    assert is_deepseek_v4_model(model) is known


@pytest.mark.parametrize("model", ["deepseek-v4-flash", "deepseek-v4-pro"])
def test_native_deepseek_provider_uses_v4_estimate_and_preserves_request_behavior(monkeypatch, estimator, model):
    from agent.token_budget import TokenBudget, budget_scope, budgeted_chat
    openai = pytest.importorskip("openai")
    messages = [{"role": "user", "content": "查询 T1"}]
    expected = estimator.estimate(messages, TOOLS, thinking_mode="thinking")
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="done", reasoning_content=None, tool_calls=[]))],
            usage=SimpleNamespace(prompt_tokens=expected.raw_tokens, completion_tokens=2),
        )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: fake_client)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-not-a-real-key")
    llm = DeepSeekLLM(model=model, max_output_tokens=32)
    assert llm.estimate_input_tokens(messages, TOOLS) == expected.tokens
    budget = TokenBudget(expected.tokens + 32)
    with budget_scope(budget):
        result = budgeted_chat(llm, messages, TOOLS)
    assert result.content == "done" and len(requests) == 1
    assert requests[0]["model"] == model and requests[0]["max_tokens"] == 32
    assert requests[0]["messages"] == messages and requests[0]["tools"] == TOOLS
    assert "extra_body" not in requests[0] and "thinking" not in requests[0]
    assert budget.total_tokens == expected.raw_tokens + 2


def test_unknown_native_deepseek_model_preserves_generic_estimation(monkeypatch):
    from agent.token_budget import estimate_input_tokens
    openai = pytest.importorskip("openai")
    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: object())
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-not-a-real-key")
    llm = DeepSeekLLM(model="deepseek-chat")
    messages = [{"role": "user", "content": "你好"}]
    assert llm.estimate_input_tokens(messages, TOOLS) == estimate_input_tokens(messages, TOOLS)
    assert not hasattr(llm, "input_token_estimator")


@pytest.mark.parametrize("arguments", ['"malformed"', '[]', 'null', 'true', '42', '1.5'])
def test_nonobject_tool_arguments_use_lossless_explicit_byte_fallback(estimator, arguments):
    messages = [
        {"role": "user", "content": "Read T1"},
        {"role": "assistant", "content": "try", "tool_calls": [{
            "id": "bad", "type": "function", "function": {"name": "lookup", "arguments": arguments},
        }]},
        {"role": "tool", "tool_call_id": "bad", "name": "lookup", "content": "ERROR: arguments must be an object"},
    ]
    original = deepcopy(messages)
    result = estimator.estimate(messages, TOOLS)
    assert result.method == "deepseek_v4_utf8_fallback"
    assert result.fallback_reason == "unsupported_tool_arguments"
    assert result.raw_tokens == result.rendered_utf8_bytes
    assert result.tokens == result.raw_tokens + max(16, (result.raw_tokens + 99) // 100)
    prepared, unsupported = token_estimation._prepare_messages(messages, TOOLS)
    assert unsupported
    assert json.loads(prepared[2]["tool_calls"][0]["function"]["arguments"]) == {"arguments": arguments}
    assert prepared[2]["tool_calls"][0]["id"] == "bad"
    assert messages == original
    assert estimator.estimate([{"role": "user", "content": "Hello"}]).method == "deepseek_v4_official"


def test_invalid_json_keeps_upstream_handling_but_other_encoding_errors_are_not_hidden(estimator):
    messages = [{"role": "assistant", "content": "", "tool_calls": [{
        "id": "one", "type": "function", "function": {"name": "lookup", "arguments": "{not_json"},
    }]}]
    assert estimator.estimate(messages, TOOLS).method == "deepseek_v4_official"
    del messages[0]["tool_calls"][0]["function"]["arguments"]
    with pytest.raises(KeyError):
        estimator.estimate(messages, TOOLS)


@pytest.mark.parametrize("arguments", ['"malformed"', '[]', 'null', 'true', '42'])
def test_native_v4_can_reflect_and_retry_after_nonobject_tool_arguments(monkeypatch, arguments):
    from agent import ReActAgent, ToolRegistry, tool
    from agent.llm import parse_tool_arguments
    openai = pytest.importorskip("openai")
    calls, requests = [], []

    @tool
    def lookup(ticket_id: str) -> str:
        calls.append(ticket_id)
        return "T1 is open"

    def create(**kwargs):
        requests.append(deepcopy(kwargs))
        index = len(requests)
        tool_calls = []
        if index in (1, 3):
            tool_calls = [SimpleNamespace(id=str(index), function=SimpleNamespace(
                name="lookup", arguments=arguments if index == 1 else '{"ticket_id":"T1"}',
            ))]
        content = "" if tool_calls else ("Use an object with ticket_id." if index == 2 else "T1 is open")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content, reasoning_content=None, tool_calls=tool_calls))],
            usage=SimpleNamespace(prompt_tokens=20, completion_tokens=5),
        )

    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-not-a-real-key")
    llm = DeepSeekLLM(model="deepseek-v4-flash", max_output_tokens=32)
    result = ReActAgent(llm, ToolRegistry([lookup])).run("Read T1")
    assert result.success and result.answer == "T1 is open" and calls == ["T1"]
    assert len(requests) == 4 and result.trajectory[0]["tool_calls"][0]["ok"] is False
    assert result.trajectory[1]["observation"] == "reflection"
    replayed = next(message for message in requests[1]["messages"] if message.get("tool_calls"))
    assert replayed["tool_calls"][0]["function"]["arguments"] == json.dumps(parse_tool_arguments(arguments))
