"""Regression tests that check execution lifetime, not just job status labels."""

from __future__ import annotations

import ctypes
import json
import multiprocessing
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from agent import (
    InMemoryJobStore, JobBudget, JobRunner, JobStatus, LongRunningTool,
    RecoverableToolError, SQLiteJobStore, tool,
)
from agent.jobs.models import Job
from agent.observability import bind_log_context


@tool
def _write_once(path: str) -> str:
    """Append one visible execution record."""
    with open(path, "a", encoding="utf-8") as output:
        output.write("executed\n")
    return "done"


@tool
def _blocked_tool(pid_path: str) -> str:
    """Ignore cancellation completely, making process termination necessary."""
    # Existence is the parent's readiness signal; publish only complete bytes.
    pending = Path(pid_path).with_suffix(".pending")
    pending.write_text(str(os.getpid()), encoding="utf-8")
    pending.replace(pid_path)
    time.sleep(30)
    return "should never complete"


@tool
def _spawn_blocked_descendant(pid_path: str) -> str:
    """Create a child process that must be contained with this invocation."""
    import subprocess
    import sys

    subprocess.Popen([
        sys.executable, "-c",
        "import os,sys,time; from pathlib import Path; "
        "target=Path(sys.argv[1]); pending=target.with_suffix('.pending'); "
        "pending.write_text(str(os.getpid())); pending.replace(target); time.sleep(30)",
        pid_path,
    ])
    time.sleep(30)
    return "should never complete"


def _wait_for(predicate, timeout: float = 8.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def _alive(pid: int) -> bool:
    if os.name == "nt":
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            assert kernel.GetExitCodeProcess(handle, ctypes.byref(code))
            return code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        # A terminated grandchild can briefly be a zombie before its new
        # parent reaps it; it no longer executes or holds the job slot.
        status = Path(f"/proc/{pid}/stat")
        return not (status.exists() and status.read_text().split()[2] == "Z")
    except ProcessLookupError:
        return False


@pytest.fixture(params=["memory", "sqlite"])
def job_store(request, tmp_path):
    store = (
        InMemoryJobStore() if request.param == "memory"
        else SQLiteJobStore(str(tmp_path / "jobs.sqlite"))
    )
    yield store
    if isinstance(store, SQLiteJobStore):
        store.close()


def test_atomic_submission_reuses_one_job_within_a_run(job_store, tmp_path):
    output = tmp_path / "calls.txt"
    barrier = threading.Barrier(12)
    with JobRunner(store=job_store) as runner:
        def submit_once(index):
            barrier.wait()
            return runner.submit(_write_once, {"path": str(output)}, run_id="run-a")

        with ThreadPoolExecutor(max_workers=12) as callers:
            jobs = list(callers.map(submit_once, range(12)))
        assert len({job.job_id for job in jobs}) == 1
        final = runner.await_jobs([jobs[0].job_id], timeout_seconds=8)[0]
        assert final.status is JobStatus.SUCCEEDED, final.error
    assert output.read_text().splitlines() == ["executed"]


def test_sqlite_submission_is_atomic_across_store_connections(tmp_path):
    path = str(tmp_path / "shared.sqlite")
    stores = [SQLiteJobStore(path) for _ in range(12)]
    barrier = threading.Barrier(len(stores))
    try:
        def claim(index):
            barrier.wait()
            return stores[index].get_or_create(
                Job(job_id=str(index), tool_name="write", fingerprint="same", run_id="r"),
                ttl_seconds=60,
            )

        with ThreadPoolExecutor(max_workers=len(stores)) as callers:
            claimed = list(callers.map(claim, range(len(stores))))
        assert sum(created for _, created in claimed) == 1
        assert len({job.job_id for job, _ in claimed}) == 1
        assert len(stores[0].list_unfinished()) == 1
    finally:
        for store in stores:
            store.close()


def test_deduplication_does_not_merge_independent_runs(job_store):
    first, created = job_store.get_or_create(
        Job(job_id="one", tool_name="t", fingerprint="f", run_id="one"), ttl_seconds=10
    )
    second, created_again = job_store.get_or_create(
        Job(job_id="two", tool_name="t", fingerprint="f", run_id="two"), ttl_seconds=10
    )
    assert created and created_again
    assert first.job_id != second.job_id


@pytest.mark.parametrize("status", [JobStatus.PENDING, JobStatus.RUNNING])
def test_an_active_job_does_not_expire_into_duplicate_work(job_store, status):
    job_store.put(Job(
        job_id="active", tool_name="t", fingerprint="f", run_id="r",
        status=status, created_at=time.time() - 100,
    ))
    found, created = job_store.get_or_create(
        Job(job_id="new", tool_name="t", fingerprint="f", run_id="r"), ttl_seconds=1
    )
    assert not created
    assert found.job_id == "active"


@pytest.mark.parametrize("status", [
    JobStatus.FAILED, JobStatus.CANCELLED, JobStatus.TIMED_OUT,
])
def test_unsuccessful_jobs_can_be_retried(job_store, status):
    job_store.put(Job(
        job_id="old", tool_name="t", fingerprint="f", run_id="r", status=status
    ))
    found, created = job_store.get_or_create(
        Job(job_id="retry", tool_name="t", fingerprint="f", run_id="r"), ttl_seconds=100
    )
    assert created
    assert found.job_id == "retry"


def test_wrapped_tools_use_the_active_run_as_the_deduplication_scope(tmp_path):
    with JobRunner() as runner:
        wrapped = LongRunningTool(_write_once, runner)
        with bind_log_context(run_id="first"):
            first = json.loads(wrapped.run(path=str(tmp_path / "out.txt")))
        with bind_log_context(run_id="second"):
            second = json.loads(wrapped.run(path=str(tmp_path / "out.txt")))
        assert first["job_id"] != second["job_id"]
        assert runner.get(first["job_id"]).run_id == "first"
        assert runner.get(second["job_id"]).run_id == "second"


def test_timed_out_noncooperative_tool_is_reaped_before_the_next_job(tmp_path):
    pid_path = tmp_path / "pid.txt"
    output = tmp_path / "next.txt"
    budget = JobBudget(max_parallel_jobs=1, max_duration_seconds=0.3)
    baseline = {process.pid for process in multiprocessing.active_children()}
    with JobRunner(budget=budget) as runner:
        blocked = runner.submit(_blocked_tool, {"pid_path": str(pid_path)})
        assert _wait_for(pid_path.exists)
        pid = int(pid_path.read_text())
        final = runner.await_jobs([blocked.job_id], timeout_seconds=8)[0]
        assert final.status is JobStatus.TIMED_OUT, final.error
        assert not _alive(pid)
        quick = runner.submit(_write_once, {"path": str(output)})
        final = runner.await_jobs([quick.job_id], timeout_seconds=8)[0]
        assert final.status is JobStatus.SUCCEEDED, final.error
        assert output.read_text().splitlines() == ["executed"]
        assert _wait_for(lambda: not runner._futures and not runner._cancel_events)
    assert {process.pid for process in multiprocessing.active_children()} <= baseline


def test_timeout_also_terminates_tool_descendants(tmp_path):
    pid_path = tmp_path / "descendant.txt"
    with JobRunner(budget=JobBudget(max_duration_seconds=0.8)) as runner:
        job = runner.submit(_spawn_blocked_descendant, {"pid_path": str(pid_path)})
        assert _wait_for(pid_path.exists)
        pid = int(pid_path.read_text())
        final = runner.await_jobs([job.job_id], timeout_seconds=8)[0]
        assert final.status is JobStatus.TIMED_OUT, final.error
        assert _wait_for(lambda: not _alive(pid), timeout=2)


def test_cancelling_an_uncooperative_tool_reaps_it_before_returning(tmp_path):
    pid_path = tmp_path / "pid.txt"
    with JobRunner() as runner:
        job = runner.submit(_blocked_tool, {"pid_path": str(pid_path)})
        assert _wait_for(pid_path.exists)
        pid = int(pid_path.read_text())
        final = runner.cancel(job.job_id)
        assert final.status is JobStatus.CANCELLED
        assert not _alive(pid)


def test_bounded_queue_counts_cancelled_waiters_until_they_are_dequeued(tmp_path):
    pid_path = tmp_path / "pid.txt"
    budget = JobBudget(max_parallel_jobs=1, max_queued_jobs=1)
    with JobRunner(budget=budget) as runner:
        blocked = runner.submit(_blocked_tool, {"pid_path": str(pid_path)})
        assert _wait_for(pid_path.exists)
        cancelled_path = tmp_path / "cancelled.txt"
        queued = runner.submit(_write_once, {"path": str(cancelled_path)})
        with pytest.raises(RecoverableToolError, match="queue is full"):
            runner.submit(_write_once, {"path": str(tmp_path / "excess.txt")})
        assert runner.cancel(queued.job_id).status is JobStatus.CANCELLED
        # Cancellation must not free admission while the executor still retains
        # the queued callable and its serialized payload.
        for attempt in range(20):
            with pytest.raises(RecoverableToolError, match="queue is full"):
                runner.submit(
                    _write_once, {"path": str(tmp_path / f"excess-{attempt}.txt")}
                )
        assert len(runner._futures) == 2
        assert runner._executor._work_queue.qsize() == 1
        runner.cancel(blocked.job_id)
        assert _wait_for(lambda: not runner._futures)
        next_path = tmp_path / "next.txt"
        next_job = runner.submit(_write_once, {"path": str(next_path)})
        final = runner.await_jobs([next_job.job_id], timeout_seconds=8)[0]
        assert final.status is JobStatus.SUCCEEDED, final.error
        assert not cancelled_path.exists()


def test_closing_the_runner_reaps_running_and_cancels_queued_work(tmp_path):
    pid_path = tmp_path / "pid.txt"
    runner = JobRunner(budget=JobBudget(max_parallel_jobs=1))
    try:
        running = runner.submit(_blocked_tool, {"pid_path": str(pid_path)})
        assert _wait_for(pid_path.exists)
        pid = int(pid_path.read_text())
        queued = runner.submit(_write_once, {"path": str(tmp_path / "queued.txt")})
    finally:
        runner.close()
    assert not _alive(pid)
    assert runner.get(running.job_id).status is JobStatus.CANCELLED
    assert runner.get(queued.job_id).status is JobStatus.CANCELLED
    assert not runner._futures
    assert not runner._cancel_events


def test_process_mode_rejects_unserializable_state_before_creating_a_job():
    lock = threading.Lock()

    @tool
    def stateful_tool() -> str:
        """Use a parent-owned client lock."""
        with lock:
            return "done"

    with JobRunner() as runner:
        with pytest.raises(RecoverableToolError, match="isolated process"):
            runner.submit(stateful_tool, {})
        assert runner.store.list_unfinished() == []

    with JobRunner(execution_mode="cooperative") as runner:
        job = runner.submit(stateful_tool, {})
        assert runner.await_jobs([job.job_id], timeout_seconds=3)[0].result == "done"


def test_remote_cancellation_keeps_deduplication_until_the_owner_reaps(tmp_path, monkeypatch):
    from agent.jobs.process import IsolatedToolExecution

    cleanup_entered = threading.Event()
    allow_cleanup = threading.Event()
    original_close = IsolatedToolExecution.close

    def delayed_close(invocation):
        cleanup_entered.set()
        assert allow_cleanup.wait(5)
        return original_close(invocation)

    monkeypatch.setattr(IsolatedToolExecution, "close", delayed_close)
    stores = [SQLiteJobStore(str(tmp_path / "shared.sqlite")) for _ in range(2)]
    owner = JobRunner(store=stores[0])
    remote = JobRunner(store=stores[1])
    pid_path = tmp_path / "remote-pid.txt"
    try:
        job = owner.submit(_blocked_tool, {"pid_path": str(pid_path)}, run_id="r")
        assert _wait_for(pid_path.exists)
        pid = int(pid_path.read_text())
        pending = remote.cancel(job.job_id)
        assert pending.cancel_requested_at is not None
        assert not pending.terminal
        assert cleanup_entered.wait(3)
        assert _alive(pid)
        duplicate = remote.submit(_blocked_tool, {"pid_path": str(pid_path)}, run_id="r")
        assert duplicate.job_id == job.job_id
        allow_cleanup.set()
        final = owner.await_jobs([job.job_id], timeout_seconds=8)[0]
        assert final.status is JobStatus.CANCELLED
        assert not _alive(pid)
    finally:
        allow_cleanup.set()
        owner.close()
        remote.close()
        for store in stores:
            store.close()


def test_a_stale_running_snapshot_cannot_erase_cancellation_intent(job_store):
    job_store.put(Job(job_id="j", tool_name="t", fingerprint="f"))
    stale = job_store.get("j")
    assert job_store.request_cancel("j", at=12.0)
    stale.status = JobStatus.RUNNING
    assert job_store.put_if_not_terminal(stale)
    assert job_store.heartbeat("j", at=20.0, progress="working")
    assert job_store.get("j").cancel_requested_at == 12.0


def test_an_orphan_cancel_reports_requested_instead_of_falsely_reporting_stopped(job_store):
    job_store.put(Job(job_id="orphan", tool_name="t", fingerprint="f", status=JobStatus.RUNNING))
    with JobRunner(store=job_store) as runner:
        job = runner.cancel("orphan")
        assert job.status is JobStatus.RUNNING
        assert job.cancel_requested_at is not None


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("field", [
    "max_duration_seconds", "stall_timeout_seconds",
    "dedupe_ttl_seconds", "startup_timeout_seconds",
])
def test_job_deadlines_reject_nonfinite_limits(field, value):
    with pytest.raises(ValueError, match="finite"):
        JobBudget(**{field: value})


def test_oversized_results_fail_without_transferring_unbounded_payloads():
    @tool
    def large_result() -> str:
        """Return more data than the parent accepts."""
        return "abcdef" * 1000

    with JobRunner(budget=JobBudget(max_result_bytes=100)) as runner:
        job = runner.submit(large_result, {})
        final = runner.await_jobs([job.job_id], timeout_seconds=8)[0]
        assert final.status is JobStatus.FAILED
        assert "max_result_bytes" in final.error
        assert final.result is None


def test_worker_deserialization_has_a_separate_bounded_startup_deadline():
    from agent import BaseTool

    class BlockedDeserialization(BaseTool):
        name = "blocked_deserialization"
        description = "Block before the tool becomes ready."

        def parameters_schema(self):
            return {"type": "object", "properties": {}}

        def run(self):
            return "should not execute"

        def __getstate__(self):
            return {"loaded": False}

        def __setstate__(self, state):
            time.sleep(30)

    baseline = {process.pid for process in multiprocessing.active_children()}
    budget = JobBudget(startup_timeout_seconds=0.3, max_duration_seconds=30)
    with JobRunner(budget=budget) as runner:
        job = runner.submit(BlockedDeserialization(), {})
        final = runner.await_jobs([job.job_id], timeout_seconds=8)[0]
        assert final.status is JobStatus.TIMED_OUT, final.error
        assert "startup" in final.error
    assert {process.pid for process in multiprocessing.active_children()} <= baseline


def test_remote_cancellation_reaches_explicitly_cooperative_tools(tmp_path):
    started = threading.Event()
    stopped = threading.Event()

    @tool
    def cooperative(job_context=None) -> str:
        """Check for cancellation at bounded checkpoints."""
        started.set()
        while not job_context.cancelled:
            time.sleep(0.01)
        stopped.set()
        job_context.raise_if_cancelled()
        return "never seen"

    stores = [SQLiteJobStore(str(tmp_path / "cooperative.sqlite")) for _ in range(2)]
    try:
        with JobRunner(store=stores[0], execution_mode="cooperative") as owner:
            with JobRunner(store=stores[1]) as remote:
                job = owner.submit(cooperative, {})
                assert started.wait(3)
                remote.cancel(job.job_id)
                assert stopped.wait(3)
                assert _wait_for(lambda: not owner._futures)
                assert owner.get(job.job_id).status is JobStatus.CANCELLED
    finally:
        for store in stores:
            store.close()
