"""Regression coverage for exclusive resume ownership across requests and stores."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi import HTTPException

import app.server as server
from agent.state.checkpoints import (
    InMemoryCheckpointStore,
    RunCheckpoint,
    SQLiteCheckpointStore,
)
from agent.trigger.gateway import QueueTimeout
from agent.multi_agent.models import MultiAgentRunResult
from agent.trigger.react_loop import SUSPENDED_STOP_REASON
from agent.multi_agent.orchestrator import ROOT_BUDGET_CHECKPOINT_KEY
from agent.token_budget import TokenBudget

LEDGER = TokenBudget(5000).snapshot()
CHECKPOINT = {"cursor": 1, ROOT_BUDGET_CHECKPOINT_KEY: LEDGER}


async def _no_admit(*_args, **_kwargs):
    return None


@pytest.fixture(params=["memory", "sqlite"])
def stores(request, tmp_path):
    if request.param == "memory":
        first = second = InMemoryCheckpointStore()
    else:
        db_path = str(tmp_path / "checkpoints.db")
        first = SQLiteCheckpointStore(db_path)
        second = SQLiteCheckpointStore(db_path)
    first.save(RunCheckpoint("run", "task", dict(CHECKPOINT), pending_job_ids=["job"]))
    try:
        yield first, second
    finally:
        if request.param == "sqlite":
            first.close()
            second.close()


def test_concurrent_claims_choose_exactly_one_owner(stores):
    first, second = stores
    barrier = threading.Barrier(12)

    def claim(index):
        barrier.wait(timeout=5)
        return (first if index % 2 else second).claim("run", f"owner-{index}")

    with ThreadPoolExecutor(max_workers=12) as executor:
        results = list(executor.map(claim, range(12)))

    owners = [result for result in results if result is not None]
    assert len(owners) == 1
    assert owners[0].revision == 1
    assert second.load("run").claim_owner == owners[0].claim_owner
    assert first.list_suspended() == []
    assert first.claim("unknown", "owner") is None


def test_empty_owners_cannot_claim_or_finish_unclaimed_checkpoints(stores):
    first, second = stores
    with pytest.raises(ValueError, match="owner_id"):
        first.claim("run", "")
    assert not second.release_claim("run", None, 0)
    assert not second.complete_claim("run", None, 0)
    assert first.load("run").claim_owner is None


def test_claims_fence_stale_owners_and_revisions(stores):
    first, second = stores
    old = first.claim("run", "owner")
    assert not second.release_claim("run", "other", old.revision)
    assert not second.complete_claim("run", "owner", old.revision + 1)
    assert second.release_claim("run", "owner", old.revision)

    current = second.claim("run", "owner")
    assert current.revision == old.revision + 1
    assert not first.release_claim("run", "owner", old.revision)
    assert not first.complete_claim("run", "owner", old.revision)
    assert second.complete_claim("run", "owner", current.revision)
    assert first.load("run") is None


def test_unconditional_writes_cannot_replace_or_delete_claimed_work(stores):
    first, second = stores
    stale = first.load("run")
    claimed = second.claim("run", "owner")
    stale.checkpoint["cursor"] = 999

    with pytest.raises(RuntimeError, match="claimed"):
        first.save(stale)
    assert not first.delete("run")
    assert second.load("run").checkpoint == CHECKPOINT
    assert second.release_claim("run", "owner", claimed.revision)
    first.save(stale)
    assert second.load("run").checkpoint["cursor"] == 999


def test_suspending_again_updates_snapshot_and_releases_atomically(stores):
    first, second = stores
    claimed = first.claim("run", "owner")
    original_created_at = claimed.created_at
    claimed.checkpoint["cursor"] = 2
    claimed.pending_job_ids = ["next-job"]
    claimed.created_at = 0

    assert second.release_claim("run", "owner", claimed.revision, checkpoint=claimed)
    snapshot = first.load("run")
    assert snapshot.claim_owner is None
    assert snapshot.checkpoint["cursor"] == 2
    assert snapshot.pending_job_ids == ["next-job"]
    assert snapshot.created_at == original_created_at
    claimed.checkpoint["cursor"] = 3
    assert first.list_suspended()[0].checkpoint["cursor"] == 2


def test_releasing_to_another_run_id_does_not_change_claim(stores):
    first, second = stores
    claimed = first.claim("run", "owner")
    replacement = RunCheckpoint("other", "task", {})
    with pytest.raises(ValueError, match="run_id"):
        second.release_claim("run", "owner", claimed.revision, replacement)
    assert first.load("run").claim_owner == "owner"


def test_sqlite_migrates_legacy_checkpoints_and_retains_claim_after_restart(tmp_path):
    db_path = str(tmp_path / "legacy.db")
    checkpoint = RunCheckpoint("legacy", "task", {"cursor": 7})
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            "CREATE TABLE run_checkpoints (run_id TEXT PRIMARY KEY, "
            "conversation_id TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL, "
            "checkpoint_json TEXT NOT NULL)"
        )
        connection.execute(
            "INSERT INTO run_checkpoints VALUES (?, ?, ?, ?, ?)",
            ("legacy", None, checkpoint.created_at, checkpoint.updated_at,
             json.dumps(checkpoint.to_record())),
        )

    first = SQLiteCheckpointStore(db_path)
    claimed = first.claim("legacy", "stopped-executor")
    first.close()
    second = SQLiteCheckpointStore(db_path)
    try:
        assert second.load("legacy").checkpoint == {"cursor": 7}
        assert second.claim("legacy", "new-executor") is None
        # This is an explicit recovery boundary after reconciling the old
        # execution, never an automatic timeout-based lease takeover.
        assert second.release_claim("legacy", "stopped-executor", claimed.revision)
        assert second.claim("legacy", "new-executor") is not None
    finally:
        second.close()


def _result(suspended=False):
    return MultiAgentRunResult(
        root_run_id="fixture-root",
        answer="" if suspended else "done",
        success=not suspended,
        steps=2,
        tokens=10,
        stop_reason=SUSPENDED_STOP_REASON if suspended else "finished",
        trajectory=[],
        subagents=[],
        checkpoint={"cursor": 2} if suspended else None,
        pending_job_ids=["next-job"] if suspended else [],
    )


class _BlockingOrchestrator:
    def __init__(self, result=None, error=None):
        self.started = threading.Event()
        self.finish = threading.Event()
        self.calls = 0
        self.result = result or _result()
        self.error = error

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def close(self):
        return []

    def usage_complete(self, root_run_id):
        assert root_run_id == self.result.root_run_id
        return True

    def token_budget_for_run(self, root_run_id):
        assert root_run_id == self.result.root_run_id
        return None

    def results_for_run(self, root_run_id):
        assert root_run_id == self.result.root_run_id
        return []

    def attach_root_budget(self, root_run_id, checkpoint):
        assert root_run_id == self.result.root_run_id
        return None if checkpoint is None else {**checkpoint, ROOT_BUDGET_CHECKPOINT_KEY: LEDGER}

    def result_payloads_for_run(self, root_run_id, *, include_trajectory=False):
        assert root_run_id == self.result.root_run_id
        return []

    def run_leader(self, leader, task, resume_from):
        self.calls += 1
        self.started.set()
        assert self.finish.wait(timeout=5), "test did not release the executor"
        if self.error is not None:
            raise self.error
        return self.result


def _install_runtime(monkeypatch, store, orchestrator):
    monkeypatch.setattr(server, "CHECKPOINT_STORE", store)
    monkeypatch.setattr(server, "_admit", _no_admit)
    # Accept whatever build options resume_run derives from the checkpoint;
    # a signature mismatch would fail before any claim assertion runs.
    monkeypatch.setattr(server, "_build_leader_runtime", lambda **_options: (orchestrator, object()))


def test_parallel_resume_executes_the_tail_only_once(stores, monkeypatch):
    first_store, second_store = stores
    orchestrator = _BlockingOrchestrator()
    _install_runtime(monkeypatch, first_store, orchestrator)

    async def scenario():
        first = asyncio.create_task(server.resume_run("run"))
        try:
            assert await asyncio.to_thread(orchestrator.started.wait, 3)
            monkeypatch.setattr(server, "CHECKPOINT_STORE", second_store)
            with pytest.raises(HTTPException) as excinfo:
                await server.resume_run("run")
            assert excinfo.value.status_code == 409
        finally:
            orchestrator.finish.set()
        assert (await first).answer == "done"

    asyncio.run(scenario())
    assert orchestrator.calls == 1
    assert second_store.load("run") is None


def test_cancelling_resume_does_not_release_a_running_executor(stores, monkeypatch):
    first_store, second_store = stores
    orchestrator = _BlockingOrchestrator()
    _install_runtime(monkeypatch, first_store, orchestrator)

    async def scenario():
        first = asyncio.create_task(server.resume_run("run"))
        try:
            assert await asyncio.to_thread(orchestrator.started.wait, 3)
            first.cancel()
            await asyncio.sleep(0.02)
            assert not first.done()
            assert second_store.load("run").claim_owner is not None
            monkeypatch.setattr(server, "CHECKPOINT_STORE", second_store)
            with pytest.raises(HTTPException) as excinfo:
                await server.resume_run("run")
            assert excinfo.value.status_code == 409
        finally:
            orchestrator.finish.set()
        with pytest.raises(asyncio.CancelledError):
            await first

    asyncio.run(scenario())  # Joins the real worker, including finalization.
    assert orchestrator.calls == 1
    assert second_store.load("run") is None


@pytest.mark.parametrize("phase", ["admission", "build"])
def test_resume_setup_failure_keeps_checkpoint_retryable(stores, monkeypatch, phase):
    store, observer = stores
    orchestrator = _BlockingOrchestrator()
    orchestrator.finish.set()
    _install_runtime(monkeypatch, store, orchestrator)

    def fail(**_options):
        raise ValueError("runtime configuration failed")

    async def fail_admission(*_args, **_kwargs):
        raise QueueTimeout("queue full")

    target = "_admit" if phase == "admission" else "_build_leader_runtime"
    with monkeypatch.context() as setup_patch:
        setup_patch.setattr(server, target, fail_admission if phase == "admission" else fail)
        with pytest.raises(HTTPException if phase == "admission" else ValueError):
            asyncio.run(server.resume_run("run"))

    assert observer.load("run").claim_owner is None
    assert observer.load("run").checkpoint == CHECKPOINT
    assert asyncio.run(server.resume_run("run")).answer == "done"


def test_execution_failure_cannot_blindly_replay_side_effects(stores, monkeypatch):
    store, observer = stores
    orchestrator = _BlockingOrchestrator(error=RuntimeError("side effect outcome unknown"))
    orchestrator.finish.set()
    _install_runtime(monkeypatch, store, orchestrator)

    with pytest.raises(RuntimeError, match="outcome unknown"):
        asyncio.run(server.resume_run("run"))
    assert observer.load("run").claim_owner is not None
    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(server.resume_run("run"))
    assert excinfo.value.status_code == 409
    assert orchestrator.calls == 1


def test_resume_can_suspend_again_then_complete(stores, monkeypatch):
    store, observer = stores
    orchestrator = _BlockingOrchestrator(result=_result(suspended=True))
    orchestrator.finish.set()
    _install_runtime(monkeypatch, store, orchestrator)

    response = asyncio.run(server.resume_run("run"))
    assert response.run_id == "run"
    assert response.stop_reason == SUSPENDED_STOP_REASON
    assert observer.load("run").checkpoint["cursor"] == 2
    assert observer.load("run").claim_owner is None

    orchestrator.result = _result()
    assert asyncio.run(server.resume_run("run")).answer == "done"
    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(server.resume_run("run"))
    assert excinfo.value.status_code == 404


def test_resume_continues_leader_citation_numbering(stores, monkeypatch):
    from agent.rag import CitationCounter

    store, observer = stores
    checkpoint = observer.load("run")
    checkpoint.checkpoint[server.CITATION_CHECKPOINT_KEY] = 3
    store.save(checkpoint)
    orchestrator = _BlockingOrchestrator(result=_result(suspended=True))
    orchestrator.finish.set()
    builds = []

    class _Leader:
        def __init__(self, start):
            self.citation_counter = CitationCounter(start)

    def build(**options):
        builds.append(options)
        return orchestrator, _Leader(options["citation_start"])

    def run_leader(leader, task, resume_from):
        # Evidence [E1]..[E2] is already in the transcript; a new retrieval
        # must continue at [E3] instead of reusing [E1].
        assert leader.citation_counter.take(2) == 3
        return orchestrator.result

    monkeypatch.setattr(server, "CHECKPOINT_STORE", store)
    monkeypatch.setattr(server, "_admit", _no_admit)
    monkeypatch.setattr(server, "_build_leader_runtime", build)
    monkeypatch.setattr(orchestrator, "run_leader", run_leader)

    asyncio.run(server.resume_run("run"))
    assert builds[0]["citation_start"] == 3
    assert observer.load("run").checkpoint[server.CITATION_CHECKPOINT_KEY] == 5


def test_built_leader_exposes_its_citation_counter():
    orchestrator, leader = server._build_leader_runtime(citation_start=4)
    try:
        assert leader.citation_counter.next_index == 4
    finally:
        orchestrator.close()


def test_checkpoint_budget_is_refreshed_after_worker_cleanup():
    from types import SimpleNamespace
    from agent import AgentRegistry, MultiAgentOrchestrator, ReActAgent, RunBudget, ToolRegistry
    from agent.llm import MockLLM, Usage
    from agent.multi_agent.orchestrator import ROOT_BUDGET_CHECKPOINT_KEY
    from agent.token_budget import TokenBudget, reserve_model_call

    in_flight = []

    class Leader(ReActAgent):
        def run(self, task, **kwargs):
            # Stands in for a Worker request still open when the Leader suspends.
            in_flight.append(reserve_model_call(MockLLM(), [], estimated_input_tokens=400,
                                                output_reserve_tokens=100))
            return SimpleNamespace(success=False, answer="", steps=1, tokens=0, trajectory=[],
                                   stop_reason=SUSPENDED_STOP_REASON, checkpoint={"cursor": 1})

    with MultiAgentOrchestrator(AgentRegistry(), RunBudget(max_total_tokens=5000)) as orchestrator:
        result = orchestrator.run_leader(Leader(llm=MockLLM(), tools=ToolRegistry()), "task")
        assert result.checkpoint[ROOT_BUDGET_CHECKPOINT_KEY]["reserved_tokens"] == 500
        in_flight[0].settle(Usage(600, 300))  # Cleanup learns the real usage.
        result, _ = server._worker_result_snapshot(orchestrator, result)

    ledger = result.checkpoint[ROOT_BUDGET_CHECKPOINT_KEY]
    assert (ledger["spent_tokens"], ledger["remaining_tokens"], ledger["reserved_tokens"]) == (900, 4100, 0)
    restored = TokenBudget.from_snapshot(ledger)
    assert restored.snapshot()["usage_complete"] and restored.remaining_tokens == 4100


@pytest.mark.parametrize("steps", [
    [],  # Tool-internal model calls (RAG decomposition, reranking) left no trace.
    [{"index": 0, "tool_calls": [{"name": "spawn_subagent"}]}],
])
def test_checkpoint_without_root_ledger_becomes_interrupted(stores, monkeypatch, steps):
    store, observer = stores
    legacy = observer.load("run")
    legacy.checkpoint = {"cursor": 1, "steps": steps, "tokens_used": 200}
    store.save(legacy)
    orchestrator = _BlockingOrchestrator()
    orchestrator.finish.set()
    _install_runtime(monkeypatch, store, orchestrator)

    listed = server._unfinished_payload(observer.load("run"))
    assert listed["status"] == "interrupted" and listed["restart_available"]
    assert not listed["resume_available"]
    assert listed["message"] == server.LEGACY_CHECKPOINT_MESSAGE

    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(server.resume_run("run"))
    assert excinfo.value.status_code == 409
    assert orchestrator.calls == 0
    stored = observer.load("run")
    assert stored.claim_owner is None and stored.status == "interrupted"
    assert stored.checkpoint == legacy.checkpoint
    assert store.delete("run")  # The Dismiss action the UI now offers.
