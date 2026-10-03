"""A Leader can receive new requirements without interrupting its Workers."""

from __future__ import annotations

import threading
import time

from agent import AgentRegistry, AgentSpec, LLMResponse, MockLLM, MultiAgentOrchestrator, ReActAgent, ToolRegistry
from agent.state.steering import InMemorySteeringStore, Steering, get_steering, use_steering


class _WaitingWorkerLLM(MockLLM):
    def __init__(self, started, release):
        super().__init__()
        self.started = started
        self.release = release
        self.binding = "not started"

    def chat(self, messages, tools=None):
        self.binding = get_steering()
        self.started.set()
        assert self.release.wait(timeout=3)
        return LLMResponse(content="Worker completed its original assignment.")


def test_steering_wakes_wait_without_failing_or_cancelling_worker():
    store = InMemorySteeringStore()
    store.register("request")
    binding = Steering(store, "request")
    started = threading.Event()
    release = threading.Event()
    waiting = threading.Event()
    worker = _WaitingWorkerLLM(started, release)
    registry = AgentRegistry()
    registry.register(AgentSpec("worker", "A bounded worker."), lambda: ReActAgent(
        llm=worker, tools=ToolRegistry(),
    ))

    def add_requirement():
        assert waiting.wait(timeout=2)
        store.enqueue("request", "new", "Also consider the updated requirement.")

    sender = threading.Thread(target=add_requirement)
    sender.start()
    try:
        with MultiAgentOrchestrator(registry) as orchestrator, use_steering(binding):
            with orchestrator.leader_scope() as root_run_id:
                task = orchestrator.spawn_subagent("worker", "Original assignment")
                assert started.wait(timeout=2)
                assert task["instruction_version"] == 0
                waiting.set()
                start = time.monotonic()
                progress = orchestrator.wait_subagents([task["task_id"]], timeout_seconds=2)
                assert time.monotonic() - start < 1
                assert progress[0]["status"] == "running"
                assert progress[0]["success"] is None
                assert progress[0]["error_type"] is None
                assert progress[0]["wait_reason"] == "steering"
                assert progress[0]["instruction_version"] == 0
                assert progress[0]["cancel_requested_at"] is None
                assert worker.binding is None
                assert store.pending("request", 0)[0]["status"] == "queued"

                store.mark_submitted("request", 1)
                release.set()
                result = orchestrator.wait_subagents([task["task_id"]], timeout_seconds=2)[0]
                assert result["success"]
                assert result["instruction_version"] == 0
                assert orchestrator.tasks_for_run(root_run_id)[0].instruction_version == 0
                assert orchestrator.results_for_run(root_run_id)[0].instruction_version == 0
    finally:
        release.set()
        sender.join(timeout=2)


def test_worker_dispatch_version_only_counts_requirements_submitted_to_leader():
    store = InMemorySteeringStore()
    store.register("request")
    store.enqueue("request", "seen", "The Leader has seen this.")
    store.mark_submitted("request", 1)
    store.enqueue("request", "unseen", "Still waiting for a safe point.")
    registry = AgentRegistry()
    registry.register(AgentSpec("worker", "A quick worker."), lambda: ReActAgent(
        llm=MockLLM(), tools=ToolRegistry(),
    ))
    with MultiAgentOrchestrator(registry) as orchestrator, use_steering(Steering(store, "request")):
        with orchestrator.leader_scope() as root_run_id:
            task = orchestrator.spawn_subagent("worker", "Version one assignment")
            assert task["instruction_version"] == 1
            status = orchestrator.get_subagent_status(task["task_id"])
            assert status["instruction_version"] == 1
            store.mark_submitted("request", 2)
            result = orchestrator.wait_subagents([task["task_id"]], timeout_seconds=2)[0]
            assert result["instruction_version"] == 1
            assert result["success"]
            assert orchestrator.results_for_run(root_run_id)[0].to_dict()["instruction_version"] == 1
