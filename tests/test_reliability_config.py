"""Keep deployment configuration and readiness aligned with runtime ownership."""

from __future__ import annotations

import asyncio

from app import server
from app.config import load_agent_config
from agent import InMemoryCheckpointStore, InMemoryJobStore, Job, JobStatus, RunCheckpoint
from agent.token_budget import TokenBudget


def test_job_execution_configuration_reaches_the_runtime(tmp_path, monkeypatch):
    path = tmp_path / "agent.yaml"
    path.write_text(
        "jobs:\n  enabled: true\n  execution_mode: process\n"
        "  max_parallel_jobs: 2\n  max_queued_jobs: 3\n"
        "  startup_timeout_seconds: 4.0\n  max_result_bytes: 2048\n",
        encoding="utf-8",
    )
    config = load_agent_config(path)
    monkeypatch.setattr(server, "CONFIG", config)
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "jobs.sqlite"))
    monkeypatch.setenv("CHECKPOINT_DB_PATH", str(tmp_path / "checkpoints.sqlite"))
    runner, checkpoints = server._start_jobs()
    try:
        assert runner.execution_mode == "process"
        assert runner.budget.max_parallel_jobs == 2
        assert runner.budget.max_queued_jobs == 3
        assert runner.budget.startup_timeout_seconds == 4
        assert runner.budget.max_result_bytes == 2048
    finally:
        runner.close()
        runner.store.close()
        checkpoints.close()


def test_claimed_checkpoint_is_not_advertised_as_ready(monkeypatch):
    checkpoints = InMemoryCheckpointStore()
    jobs = InMemoryJobStore()
    jobs.put(Job(job_id="done", tool_name="fixture", fingerprint="f", status=JobStatus.SUCCEEDED))
    ledger = {server.ROOT_BUDGET_CHECKPOINT_KEY: TokenBudget(100_000).snapshot()}
    checkpoints.save(RunCheckpoint("run", "task", ledger, pending_job_ids=["done"]))
    monkeypatch.setattr(server, "CHECKPOINT_STORE", checkpoints)
    monkeypatch.setattr(server, "JOB_RUNNER", jobs)
    claimed = checkpoints.claim("run", "owner")
    state = asyncio.run(server.suspended_run("run"))
    assert state["status"] == "claimed"
    assert not state["ready"]
    assert checkpoints.release_claim("run", "owner", claimed.revision)
    assert asyncio.run(server.suspended_run("run"))["ready"]


def test_missing_job_cannot_make_a_partial_result_set_ready(monkeypatch):
    checkpoints = InMemoryCheckpointStore()
    jobs = InMemoryJobStore()
    jobs.put(Job(job_id="done", tool_name="fixture", fingerprint="f", status=JobStatus.SUCCEEDED))
    checkpoints.save(RunCheckpoint("run", "task", {}, pending_job_ids=["done", "missing"]))
    monkeypatch.setattr(server, "CHECKPOINT_STORE", checkpoints)
    monkeypatch.setattr(server, "JOB_RUNNER", jobs)
    assert not asyncio.run(server.suspended_run("run"))["ready"]
