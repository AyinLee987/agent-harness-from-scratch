"""A resumed run must collect its interrupted tool batch before thinking again."""

from __future__ import annotations

import asyncio
import copy
import json
import threading
from typing import Any, Dict, List, Optional, Sequence

import pytest

from agent import FunctionTool, MockLLM, ToolRegistry
from agent.jobs import Job, JobRunner, create_job_tools
from agent.llm import LLMResponse, ToolCall, Usage
from agent.trigger.events import RUN_COMPLETED
from agent.trigger.react_loop import AgentResult, PENDING_TOOLS_STATE_KEY, ReActLoop


class _PollingJobRunner(JobRunner):
    """Use real jobs and observations without sleeping through inline waits."""

    def __init__(self) -> None:
        # These fixtures deliberately coordinate jobs with local Events.
        super().__init__(execution_mode="cooperative")

    def await_jobs(self, job_ids: Sequence[str], timeout_seconds: float) -> List[Job]:
        return super().await_jobs(job_ids, timeout_seconds=0.001)


class _StrictBatchLLM(MockLLM):
    def __init__(self, calls: List[ToolCall]) -> None:
        super().__init__()
        self.batch = calls
        self.prompts: List[List[Dict[str, Any]]] = []
        self.offered: List[Optional[List[Dict[str, Any]]]] = []

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> LLMResponse:
        pending = set()
        for message in messages:
            if message["role"] == "tool":
                assert message["tool_call_id"] in pending, "orphan or duplicate reply"
                pending.remove(message["tool_call_id"])
            else:
                assert not pending, "model called before all tool replies arrived"
                if message.get("tool_calls"):
                    pending = {call["id"] for call in message["tool_calls"]}
        assert not pending, "model called with unanswered tool calls"
        self.prompts.append(copy.deepcopy(messages))
        self.offered.append(tools)
        if len(self.prompts) == 1:
            return LLMResponse(tool_calls=self.batch, usage=Usage(1, 1))
        if tools is None:
            return LLMResponse(content="I will use the completed job evidence.", usage=Usage(1, 1))
        observations = [message for message in messages if message["role"] == "tool"]
        assert [item["tool_call_id"] for item in observations] == [call.id for call in self.batch]
        job_results = [
            job["result"]
            for item in observations if item.get("name") == "await_jobs"
            for job in json.loads(item["content"])
        ]
        return LLMResponse(content="; ".join(job_results), usage=Usage(1, 1))


def _run(
    loop: ReActLoop, asynchronous: bool, checkpoint: Optional[Dict[str, Any]] = None
) -> AgentResult:
    if not asynchronous:
        return loop.run("collect both job results", resume_from=checkpoint)

    async def collect() -> AgentResult:
        result = None
        async for event in loop.aiter_run("collect both job results", resume_from=checkpoint):
            if event.kind == RUN_COMPLETED:
                result = event.data["result"]
        assert result is not None, "no completion event"
        return result

    return asyncio.run(collect())


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("legacy", [False, True], ids=["cursor", "legacy"])
def test_resume_finishes_each_batch_once_before_calling_the_model(asynchronous, legacy):
    released = {label: threading.Event() for label in ("one", "two")}
    marks = []

    def work(label: str) -> str:
        assert released[label].wait(5), "test job was never released"
        return f"result:{label}"

    def mark(label: str) -> str:
        marks.append(label)
        return label

    with _PollingJobRunner() as runner:
        try:
            first = runner.submit(FunctionTool(work), {"label": "one"})
            second = runner.submit(FunctionTool(work), {"label": "two"})
            batch = [
                ToolCall("before", "mark", {"label": "before"}),
                ToolCall("wait-one", "await_jobs", {"job_ids": first.job_id}),
                ToolCall("middle", "mark", {"label": "middle"}),
                ToolCall("wait-two", "await_jobs", {"job_ids": second.job_id}),
                ToolCall("after", "mark", {"label": "after"}),
            ]
            llm = _StrictBatchLLM(batch)
            registry = ToolRegistry([FunctionTool(mark), *create_job_tools(runner)])
            loop = ReActLoop(llm, registry)
            suspended = _run(loop, asynchronous)
            assert suspended.suspended
            assert marks == ["before"]
            checkpoint = json.loads(json.dumps(suspended.checkpoint))
            if legacy:
                checkpoint["state"].pop(PENDING_TOOLS_STATE_KEY)
            snapshot = copy.deepcopy(checkpoint)

            for _ in range(2):
                waiting = _run(loop, asynchronous, checkpoint)
                assert waiting.suspended
                assert waiting.pending_job_ids == [first.job_id]
                assert waiting.steps == suspended.steps == 1
                assert waiting.tokens == suspended.tokens == 2
                assert len(llm.prompts) == 1
                assert marks == ["before"]
                assert checkpoint == snapshot
                checkpoint = json.loads(json.dumps(waiting.checkpoint))
                snapshot = copy.deepcopy(checkpoint)

            released["one"].set()
            assert JobRunner.await_jobs(runner, [first.job_id], 2)[0].result == "result:one"
            waiting = _run(loop, asynchronous, checkpoint)
            assert waiting.suspended
            assert waiting.pending_job_ids == [second.job_id]
            assert marks == ["before", "middle"]
            assert len(llm.prompts) == 1
            assert waiting.checkpoint["state"][PENDING_TOOLS_STATE_KEY]["next_call"] == 3

            released["two"].set()
            assert JobRunner.await_jobs(runner, [second.job_id], 2)[0].result == "result:two"
            result = _run(loop, asynchronous, waiting.checkpoint)
            assert result.success
            assert result.answer == "result:one; result:two"
            assert marks == ["before", "middle", "after"]
            assert len(llm.prompts) == 2
            assert result.steps == 2
            records = result.trajectory[0]["tool_calls"]
            assert [item["id"] for item in records] == [call.id for call in batch]
            assert all(item["observation"] is not None for item in records)
            assert sum(bool(message.get("tool_calls")) for message in llm.prompts[-1]) == 1
        finally:
            for event in released.values():
                event.set()


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_legacy_first_call_suspend_has_no_phantom_completed_tool(asynchronous):
    released = threading.Event()

    def work() -> str:
        assert released.wait(5)
        return "actual evidence"

    with _PollingJobRunner() as runner:
        try:
            job = runner.submit(FunctionTool(work), {})
            llm = _StrictBatchLLM([ToolCall("wait", "await_jobs", {"job_ids": job.job_id})])
            loop = ReActLoop(llm, ToolRegistry(create_job_tools(runner)))
            suspended = _run(loop, asynchronous)
            checkpoint = json.loads(json.dumps(suspended.checkpoint))
            checkpoint["state"].pop(PENDING_TOOLS_STATE_KEY)
            assert checkpoint["steps"][0]["tool_calls"] == []
            assert checkpoint["steps"][0]["action"]["name"] == "await_jobs"
            checkpoint["steps"][0].pop("tool_calls")
            released.set()
            assert JobRunner.await_jobs(runner, [job.job_id], 2)[0].result == "actual evidence"
            result = _run(loop, asynchronous, checkpoint)
            assert result.success
            assert result.answer == "actual evidence"
            assert len(result.trajectory[0]["tool_calls"]) == 1
            assert result.trajectory[0]["tool_calls"][0]["id"] == "wait"
        finally:
            released.set()


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_resume_preserves_failure_reflection_from_before_the_suspended_call(asynchronous):
    released = threading.Event()

    def work() -> str:
        assert released.wait(5)
        return "verified result"

    with _PollingJobRunner() as runner:
        try:
            job = runner.submit(FunctionTool(work), {})
            llm = _StrictBatchLLM([
                ToolCall("failed", "unavailable", {}),
                ToolCall("wait", "await_jobs", {"job_ids": job.job_id}),
            ])
            loop = ReActLoop(llm, ToolRegistry(create_job_tools(runner)))
            suspended = _run(loop, asynchronous)
            assert suspended.suspended
            released.set()
            assert JobRunner.await_jobs(runner, [job.job_id], 2)[0].result == "verified result"
            result = _run(loop, asynchronous, suspended.checkpoint)
            assert result.success
            assert result.answer == "verified result"
            assert len(llm.prompts) == 3
            assert llm.offered[1] is None
            assert result.trajectory[1]["observation"] == "reflection"
            assert not result.trajectory[0]["tool_calls"][0]["ok"]
        finally:
            released.set()


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_resume_finishes_existing_tool_step_even_when_no_model_steps_remain(asynchronous):
    released = threading.Event()

    def work() -> str:
        assert released.wait(5)
        return "last-step result"

    with _PollingJobRunner() as runner:
        try:
            job = runner.submit(FunctionTool(work), {})
            llm = _StrictBatchLLM([ToolCall("wait", "await_jobs", {"job_ids": job.job_id})])
            loop = ReActLoop(llm, ToolRegistry(create_job_tools(runner)), max_steps=1)
            suspended = _run(loop, asynchronous)
            assert suspended.suspended
            released.set()
            assert JobRunner.await_jobs(runner, [job.job_id], 2)[0].result == "last-step result"
            result = _run(loop, asynchronous, suspended.checkpoint)
            assert result.stop_reason.startswith("budget:")
            assert len(llm.prompts) == 1
            assert result.steps == 1
            assert "last-step result" in result.trajectory[0]["tool_calls"][0]["observation"]
        finally:
            released.set()


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_resume_uses_saved_token_budget_when_runtime_defaults_are_larger(asynchronous):
    released = threading.Event()
    evidence = "verified evidence " * 2_000

    def work() -> str:
        assert released.wait(5)
        return evidence

    with _PollingJobRunner() as runner:
        try:
            job = runner.submit(FunctionTool(work), {})
            llm = _StrictBatchLLM([ToolCall("wait", "await_jobs", {"job_ids": job.job_id})])
            registry = ToolRegistry(create_job_tools(runner))
            original = ReActLoop(llm, registry, max_tokens=2_000)
            suspended = _run(original, asynchronous)
            assert suspended.suspended
            assert suspended.checkpoint["max_tokens"] == 2_000

            released.set()
            assert JobRunner.await_jobs(runner, [job.job_id], 2)[0].result == evidence
            resumed = ReActLoop(llm, registry)  # Fresh server runtime defaults to 100k.
            result = _run(resumed, asynchronous, suspended.checkpoint)

            assert result.stop_reason.startswith("budget: max_tokens (2000)")
            assert len(llm.prompts) == 1
            assert result.tokens == suspended.tokens
            observation = result.trajectory[0]["tool_calls"][0]["observation"]
            assert json.loads(observation)[0]["result"] == evidence
        finally:
            released.set()
