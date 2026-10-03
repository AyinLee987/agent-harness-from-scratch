"""Steering must cross complete model replies and tool batches without replay."""

from __future__ import annotations

import asyncio
import copy
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from agent import FunctionTool, MockLLM, ToolRegistry
from agent.jobs.models import SuspendRun
from agent.llm import LLMResponse, ToolCall, Usage
from agent.state.context import ExecutionContext
from agent.state.memory import ShortTermMemory
from agent.state.steering import InMemorySteeringStore, Steering, SteeringClosedError, use_steering
from agent.trigger.events import ANSWER_SUPERSEDED, RUN_COMPLETED, THINK_COMPLETED, THINK_STARTED, TOOL_COMPLETED
from agent.trigger.react_loop import PENDING_TOOLS_STATE_KEY, ReActLoop, _selection_query


def _assert_paired(messages):
    pending = set()
    for message in messages:
        if message["role"] == "tool":
            assert message["tool_call_id"] in pending
            pending.remove(message["tool_call_id"])
        else:
            assert not pending, "instruction inserted into unfinished tool batch"
            pending = {call["id"] for call in message.get("tool_calls", [])}
    assert not pending


class _Replies(MockLLM):
    def __init__(self, replies):
        self.replies = replies
        self.prompts = []

    def chat(self, messages, tools=None):
        _assert_paired(messages)
        self.prompts.append(copy.deepcopy(messages))
        reply = self.replies[min(len(self.prompts) - 1, len(self.replies) - 1)]
        return copy.deepcopy(reply)


def _answer(text="answer"):
    return LLMResponse(content=text, usage=Usage(1, 1))


def _binding(store=None):
    store = store or InMemorySteeringStore()
    store.register("request")
    return Steering(store, "request")


def _run(loop, binding, asynchronous, *, on_event=lambda event: None, checkpoint=None):
    events = []

    def observe(event):
        events.append(event)
        on_event(event)

    async def consume():
        async for event in loop.aiter_run("original task", resume_from=checkpoint):
            observe(event)
            if event.kind == RUN_COMPLETED:
                return event.data["result"]
        raise AssertionError("missing final event")

    with use_steering(binding):
        if asynchronous:
            result = asyncio.run(consume())
        else:
            generator = loop.iter_run("original task", resume_from=checkpoint)
            while True:
                try:
                    observe(next(generator))
                except StopIteration as stopped:
                    result = stopped.value
                    break
    return result, events


@pytest.mark.parametrize("asynchronous", [False, True])
def test_addition_during_model_generation_preserves_inflight_prompt_and_usage(asynchronous):
    entered, release = threading.Event(), threading.Event()
    binding = _binding()

    class Blocking(_Replies):
        def chat(self, messages, tools=None):
            snapshot = copy.deepcopy(messages)
            if not self.prompts:
                entered.set()
                assert release.wait(5)
                assert messages == snapshot
            return super().chat(messages, tools)

    llm = Blocking([_answer("old complete draft"), _answer("revised answer")])
    loop = ReActLoop(llm, ToolRegistry())
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_run, loop, binding, asynchronous)
        try:
            assert entered.wait(5)
            receipt = binding.store.enqueue("request", "addition", "include costs")
            assert receipt["status"] == "queued"
            assert not future.done()
        finally:
            release.set()
        result, events = future.result(timeout=5)
    assert result.answer == "revised answer"
    assert result.tokens == 4 and result.steps == 2
    assert result.trajectory[0]["thought"] == "old complete draft"
    assert result.trajectory[0]["observation"] == "superseded_by_steer"
    assert [message["content"] for message in llm.prompts[1] if message["role"] == "user"] == ["original task", "include costs"]
    assert any(event.kind == ANSWER_SUPERSEDED for event in events)
    assert binding.store.snapshot("request")["items"][0]["status"] == "submitted"


@pytest.mark.parametrize("asynchronous", [False, True])
def test_addition_after_model_reply_prevents_unstarted_tools(asynchronous):
    effects = []

    def change() -> str:
        effects.append("changed")
        return "changed"

    llm = _Replies([LLMResponse(content="old plan", tool_calls=[ToolCall("one", "change", {})], usage=Usage(1, 1)),
                    _answer("new plan")])
    binding = _binding()

    def after_reply(event):
        if event.kind == THINK_COMPLETED and event.data["step"] == 0:
            binding.store.enqueue("request", "addition", "only explain")

    result, _ = _run(ReActLoop(llm, ToolRegistry([FunctionTool(change)])), binding, asynchronous, on_event=after_reply)
    assert result.answer == "new plan"
    assert effects == []
    assert result.trajectory[0]["proposed_tool_calls"][0]["name"] == "change"
    assert result.trajectory[0]["tool_calls"] == []
    assert all(not message.get("tool_calls") for message in llm.prompts[1])


@pytest.mark.parametrize("asynchronous", [False, True])
def test_addition_between_tools_waits_for_entire_batch(asynchronous):
    effects = []
    binding = _binding()

    def change(label: str) -> str:
        effects.append(label)
        if label == "second":
            assert binding.store.snapshot("request")["items"][0]["status"] == "queued"
        return label

    batch = [ToolCall(label, "change", {"label": label}) for label in ("first", "second")]
    llm = _Replies([LLMResponse(tool_calls=batch, usage=Usage(1, 1)), _answer()])

    def after_tool(event):
        if event.kind == TOOL_COMPLETED and event.data["id"] == "first":
            binding.store.enqueue("request", "addition", "then summarize")

    result, _ = _run(ReActLoop(llm, ToolRegistry([FunctionTool(change)])), binding, asynchronous, on_event=after_tool)
    assert result.success and effects == ["first", "second"]
    prompt = llm.prompts[1]
    assert [message["role"] for message in prompt][-4:] == ["assistant", "tool", "tool", "user"]
    assert [call["id"] for call in result.trajectory[0]["tool_calls"]] == ["first", "second"]


@pytest.mark.parametrize("asynchronous", [False, True])
def test_final_commit_loses_to_accepted_addition_or_rejects_late_addition(asynchronous):
    class RaceStore(InMemorySteeringStore):
        def try_finish(self, request_run_id, through):
            if not self.pending(request_run_id, 0):
                self.enqueue(request_run_id, "race", "finish with caveats")
            return super().try_finish(request_run_id, through)

    binding = _binding(RaceStore())
    llm = _Replies([_answer("old"), _answer("with caveats")])
    result, _ = _run(ReActLoop(llm, ToolRegistry()), binding, asynchronous)
    assert result.answer == "with caveats"
    assert len(llm.prompts) == 2
    with pytest.raises(SteeringClosedError):
        binding.store.enqueue("request", "late", "too late")
    assert binding.store.enqueue("request", "race", "finish with caveats")["status"] == "submitted"


@pytest.mark.parametrize("asynchronous", [False, True])
def test_pre_call_addition_rebuilds_prompt_once_without_spending_a_step(asynchronous):
    binding = _binding()
    llm = _Replies([_answer()])

    def before_call(event):
        if event.kind == THINK_STARTED:
            binding.store.enqueue("request", "same", "new constraint")

    result, _ = _run(ReActLoop(llm, ToolRegistry(), max_steps=1), binding, asynchronous, on_event=before_call)
    assert result.success and result.steps == 1 and result.tokens == 2
    assert [message["content"] for message in llm.prompts[0] if message["role"] == "user"] == ["original task", "new constraint"]
    assert len(binding.store.snapshot("request")["items"]) == 1


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("budget", ["steps", "tokens"])
def test_exhausted_budget_reports_accepted_additions_unprocessed(asynchronous, budget):
    binding = _binding()
    llm = _Replies([_answer("old")])

    def after_reply(event):
        if event.kind == THINK_COMPLETED:
            binding.store.enqueue("request", "addition", "more detail" if budget == "steps" else "x" * 4000)

    loop = ReActLoop(llm, ToolRegistry(), max_steps=1 if budget == "steps" else 4,
                     max_tokens=100_000 if budget == "steps" else 1000)
    result, _ = _run(loop, binding, asynchronous, on_event=after_reply)
    assert not result.success and result.stop_reason.startswith("budget:")
    assert len(llm.prompts) == 1 and result.tokens == 2
    item = binding.store.snapshot("request")["items"][0]
    assert item["status"] == "unprocessed" and item["reason"].startswith("budget:")


@pytest.mark.parametrize("asynchronous", [False, True])
def test_resume_keeps_steer_cursor_and_completed_tool_prefix(asynchronous):
    binding = _binding()
    binding.store.enqueue("request", "first", "keep the output concise")
    effects, waiting = [], [True]

    def change(label: str) -> str:
        effects.append(label)
        return label

    def wait_job() -> str:
        if waiting[0]:
            raise SuspendRun(["job"])
        return "ready"

    batch = [ToolCall("first", "change", {"label": "first"}), ToolCall("wait", "wait_job", {}),
             ToolCall("last", "change", {"label": "last"})]
    llm = _Replies([LLMResponse(tool_calls=batch, usage=Usage(1, 1)), _answer()])
    loop = ReActLoop(llm, ToolRegistry([FunctionTool(change), FunctionTool(wait_job)]))
    suspended, _ = _run(loop, binding, asynchronous)
    assert suspended.suspended and effects == ["first"]
    checkpoint = json.loads(json.dumps(suspended.checkpoint))
    assert checkpoint["steer_cursor"] == checkpoint["instruction_version"] == 1
    assert checkpoint["state"][PENDING_TOOLS_STATE_KEY]["next_call"] == 1
    binding.store.enqueue("request", "second", "also mention limits")
    again, _ = _run(loop, binding, asynchronous, checkpoint=checkpoint)
    assert again.suspended and effects == ["first"]
    assert again.checkpoint["steer_cursor"] == 1
    waiting[0] = False
    result, _ = _run(loop, binding, asynchronous, checkpoint=again.checkpoint)
    assert result.success and effects == ["first", "last"]
    assert result.steps == 2 and result.tokens == 4
    prompt = llm.prompts[-1]
    assert [message["content"] for message in prompt if message["role"] == "user"] == [
        "original task", "keep the output concise", "also mention limits",
    ]
    assert result.trajectory[1]["instruction_version"] == 2


def test_tool_selection_compression_and_window_keep_original_and_ordered_additions():
    ctx = ExecutionContext(original_task="original requirement")
    ctx.add_message("system", "system")
    ctx.add_message("user", "prior unrelated history")
    ctx.add_message("user", "original requirement", _protected_context=True)
    ctx.add_message("user", "added requirement", _protected_context=True, _steer_sequence=1)
    ctx.add_message("user", "runtime reflection", _reflection_prompt=True)
    ctx.add_message("assistant", "recent progress")
    query = _selection_query(ctx)
    assert "original requirement" in query and "added requirement" in query
    assert "unrelated" not in query and "runtime reflection" not in query

    class CaptureCompressor:
        def compress_messages(self, messages, query):
            self.query = query
            return messages, 0

    compressor = CaptureCompressor()
    llm = _Replies([_answer("summary")])
    loop = ReActLoop(llm, ToolRegistry(), compressor=compressor, compress_at_fraction=0,
                     short_term=ShortTermMemory(llm, window=1))
    managed, _ = loop._manage_context(ctx)
    assert compressor.query == ctx.effective_requirements()
    assert [message["content"] for message in managed if message.get("_protected_context")] == [
        "original requirement", "added requirement",
    ]


def test_native_stream_finishes_draft_before_steering_and_submits_before_next_tokens():
    binding = _binding()

    class Streaming(MockLLM):
        calls = 0

        async def astream(self, messages, tools=None):
            self.calls += 1
            _assert_paired(messages)
            if self.calls == 1:
                yield {"type": "text", "data": "old "}
                binding.store.enqueue("request", "addition", "revise")
                yield {"type": "text", "data": "draft"}
            else:
                assert binding.store.snapshot("request")["items"][0]["status"] == "submitted"
                yield {"type": "text", "data": "new answer"}
            yield {"type": "usage", "data": {"prompt_tokens": 1, "completion_tokens": 1}}
            yield {"type": "finish", "data": {"reason": "stop"}}

    result, events = _run(ReActLoop(Streaming(), ToolRegistry()), binding, True)
    assert result.answer == "new answer" and result.tokens == 4
    assert result.trajectory[0]["thought"] == "old draft"
    kinds = [event.kind for event in events]
    submitted = kinds.index("steer_submitted")
    assert events[submitted + 1].kind == "text" and events[submitted + 1].data["token"] == "new answer"


def test_submitted_stream_event_cannot_precede_transport_start():
    binding = _binding()
    binding.store.enqueue("request", "addition", "new constraint")

    class Streaming(MockLLM):
        entered = False

        async def astream(self, messages, tools=None):
            self.entered = True
            yield {"type": "text", "data": "answer"}

    llm = Streaming()

    async def consume():
        with use_steering(binding):
            events = ReActLoop(llm, ToolRegistry()).aiter_run("original task")
            try:
                async for event in events:
                    if event.kind == "steer_submitted":
                        assert llm.entered
                        return
                raise AssertionError("missing submission event")
            finally:
                await events.aclose()

    asyncio.run(consume())


@pytest.mark.parametrize("asynchronous", [False, True])
def test_model_reservation_failure_does_not_claim_supplements_were_submitted(asynchronous):
    binding = _binding()
    binding.store.enqueue("request", "addition", "new constraint")
    llm = _Replies([_answer()])
    llm.max_output_tokens = 2000
    result, events = _run(ReActLoop(llm, ToolRegistry(), max_tokens=1000), binding, asynchronous)
    assert result.stop_reason.startswith("budget:")
    assert llm.prompts == []
    assert all(event.kind != "steer_submitted" for event in events)
    assert binding.store.snapshot("request")["items"][0]["status"] == "unprocessed"


@pytest.mark.parametrize("asynchronous", [False, True])
def test_model_failure_closes_queue_and_reports_inflight_addition_unprocessed(asynchronous):
    binding = _binding()

    class Failing(MockLLM):
        def chat(self, messages, tools=None):
            binding.store.enqueue("request", "addition", "new constraint")
            raise ValueError("provider failed")

    with pytest.raises(ValueError, match="provider failed"):
        _run(ReActLoop(Failing(), ToolRegistry()), binding, asynchronous)
    snapshot = binding.store.snapshot("request")
    assert snapshot["status"] == "closed" and snapshot["items"][0]["status"] == "unprocessed"
    with pytest.raises(SteeringClosedError):
        binding.store.enqueue("request", "late", "new constraint")


@pytest.mark.parametrize("asynchronous", [False, True])
def test_addition_during_active_tool_preserves_the_call_and_its_result(asynchronous):
    entered, release = threading.Event(), threading.Event()
    effects = []
    binding = _binding()

    def change() -> str:
        entered.set()
        assert release.wait(5)
        effects.append("saved")
        return "saved"

    llm = _Replies([LLMResponse(tool_calls=[ToolCall("one", "change", {})], usage=Usage(1, 1)), _answer()])
    loop = ReActLoop(llm, ToolRegistry([FunctionTool(change)]))
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_run, loop, binding, asynchronous)
        try:
            assert entered.wait(5)
            binding.store.enqueue("request", "addition", "keep that result")
            assert not future.done()
        finally:
            release.set()
        result, _ = future.result(timeout=5)
    assert result.success and effects == ["saved"]
    assert result.trajectory[0]["tool_calls"][0]["observation"] == "saved"
    assert llm.prompts[1][-1] == {"role": "user", "content": "keep that result"}


@pytest.mark.parametrize("asynchronous", [False, True])
def test_direct_handoff_preserves_spent_budget_and_installs_leader_context(asynchronous):
    binding = _binding()
    direct = ReActLoop(_Replies([_answer("direct draft")]), ToolRegistry(), system_prompt="DIRECT", max_steps=1)
    direct.handoff_on_steer = True

    def after_reply(event):
        if event.kind == THINK_COMPLETED:
            binding.store.enqueue("request", "addition", "use tools")

    result, _ = _run(direct, binding, asynchronous, on_event=after_reply)
    assert result.stop_reason == "steer_handoff" and result.checkpoint
    assert binding.store.snapshot("request")["status"] == "running"
    result.checkpoint["max_steps"] = 3

    class Provider:
        def prepare(self, task):
            return [{"role": "system", "content": "LEADER EVIDENCE"}]

    llm = _Replies([_answer("leader answer")])
    leader = ReActLoop(llm, ToolRegistry(), system_prompt="LEADER", context_providers=[Provider()])
    finished, _ = _run(leader, binding, asynchronous, checkpoint=result.checkpoint)
    assert finished.answer == "leader answer" and finished.tokens == 4 and finished.steps == 2
    assert [message["content"] for message in llm.prompts[0]][:2] == ["LEADER", "LEADER EVIDENCE"]
    assert sum(message["content"] == "use tools" for message in llm.prompts[0]) == 1


def test_stream_validation_and_steering_submission_do_not_block_the_event_loop():
    observed = []

    def record(name):
        try:
            asyncio.get_running_loop()
            on_loop = True
        except RuntimeError:
            on_loop = False
        observed.append((name, on_loop, threading.current_thread() is threading.main_thread()))

    class Store(InMemorySteeringStore):
        def mark_submitted(self, request_run_id, through):
            record("mark")
            return super().mark_submitted(request_run_id, through)

    class Provider:
        def prepare(self, task):
            return []

        def validate_context(self, ctx, messages):
            record("validate")

    class Streaming(MockLLM):
        async def astream(self, messages, tools=None):
            assert binding.store.snapshot("request")["items"][0]["status"] == "submitted"
            yield {"type": "text", "data": "answer"}
            yield {"type": "usage", "data": {"prompt_tokens": 1, "completion_tokens": 1}}

    binding = _binding(Store())
    binding.store.enqueue("request", "addition", "new constraint")
    result, _ = _run(ReActLoop(Streaming(), ToolRegistry(), context_providers=[Provider()]), binding, True)
    assert result.success
    assert {name for name, _, _ in observed} == {"validate", "mark"}
    assert all(not on_loop and not on_main for _, on_loop, on_main in observed)


def test_cancellation_during_steering_write_releases_undispatched_reservation():
    from agent.execution_control import ExecutionControl
    from agent.token_budget import TokenBudget
    from agent.trigger.events import CallModel

    entered, allowed = threading.Event(), threading.Event()
    calls = []

    class Store(InMemorySteeringStore):
        def mark_submitted(self, request_run_id, through):
            entered.set()
            assert allowed.wait(5)
            return super().mark_submitted(request_run_id, through)

    class Streaming(MockLLM):
        async def astream(self, messages, tools=None):
            calls.append("provider")
            yield {"type": "text", "data": "unreachable"}

    binding = _binding(Store())
    binding.store.enqueue("request", "addition", "new constraint")
    ctx = ExecutionContext(steering=binding, steer_cursor=1, instruction_version=1)
    ctx.token_budget = TokenBudget(5000)
    ctx.state["__execution_control__"] = ExecutionControl(None, threading.Event())
    before = ctx.token_budget.snapshot()
    loop = ReActLoop(Streaming(), ToolRegistry())

    async def check():
        effect = CallModel(messages=[{"role": "user", "content": "task"}], tools=None, step_index=0)
        iterator = loop._aperform(effect, ctx, [])
        task = asyncio.create_task(iterator.__anext__())
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            assert ctx.token_budget.snapshot()["reserved_tokens"] > 0
            task.cancel()
            await asyncio.sleep(0.01)
            assert not task.done()
        finally:
            allowed.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        await iterator.aclose()
        assert ctx.token_budget.snapshot() == before
        assert calls == []
        assert ctx.state["__steer_submitted_cursor__"] == 1
        assert binding.store.snapshot("request")["items"][0]["status"] == "submitted"

    try:
        asyncio.run(check())
    finally:
        allowed.set()
