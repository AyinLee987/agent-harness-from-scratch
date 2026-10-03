"""What every ``JobStore`` backend must guarantee.

The load-bearing properties are the lost-update ones: a runner holding a
stale snapshot must not erase a cancellation or a terminal verdict that
another handle (another server process) wrote in the meantime. BUGS.md #12
is the history behind ``put_if_not_terminal``.
"""

from __future__ import annotations

import time

from agent.jobs.models import Job, JobStatus
from contract_support import race

TTL = 3600.0


def _job(job_id: str = "j1", *, fingerprint: str = "fp", run_id: str = "run",
         status: JobStatus = JobStatus.RUNNING, created_at: float = 0.0) -> Job:
    return Job(job_id=job_id, tool_name="slow_tool", fingerprint=fingerprint, run_id=run_id,
               status=status, created_at=created_at or time.time())


# -- basic persistence --------------------------------------------------------

def test_put_then_get_round_trips_and_put_upserts(open_jobs):
    store = open_jobs()
    assert store.get("j1") is None
    store.put(_job(status=JobStatus.PENDING))
    store.put(_job(status=JobStatus.RUNNING))
    assert store.get("j1").status is JobStatus.RUNNING


def test_stored_jobs_are_isolated_from_caller_objects(open_jobs):
    store = open_jobs()
    job = _job()
    store.put(job)
    job.progress = "mutated after put"
    fetched = store.get("j1")
    fetched.progress = "mutated after get"
    assert store.get("j1").progress == ""


def test_delete_reports_whether_a_job_existed(open_jobs):
    store = open_jobs()
    store.put(_job())
    assert store.delete("j1") is True
    assert store.delete("j1") is False
    assert store.get("j1") is None


def test_list_unfinished_returns_only_pending_and_running(open_jobs):
    store = open_jobs()
    for index, status in enumerate(JobStatus):
        store.put(_job(f"j{index}", fingerprint=f"fp{index}", status=status))
    unfinished = {job.status for job in store.list_unfinished()}
    assert unfinished == {JobStatus.PENDING, JobStatus.RUNNING}


# -- idempotent submission ----------------------------------------------------

def test_get_or_create_reuses_active_work_within_the_same_run(open_jobs):
    store = open_jobs()
    first, created = store.get_or_create(_job("a"), ttl_seconds=TTL)
    again, created_again = store.get_or_create(_job("b"), ttl_seconds=TTL)
    other_run, created_other = store.get_or_create(_job("c", run_id="other"), ttl_seconds=TTL)
    assert (created, created_again, created_other) == (True, False, True)
    assert again.job_id == first.job_id == "a"
    assert other_run.job_id == "c"


def test_successful_results_are_reused_only_inside_the_ttl(open_jobs):
    store = open_jobs()
    store.put(_job("fresh", fingerprint="f1", status=JobStatus.SUCCEEDED))
    store.put(_job("stale", fingerprint="f2", status=JobStatus.SUCCEEDED, created_at=time.time() - 100))
    store.put(_job("failed", fingerprint="f3", status=JobStatus.FAILED))
    assert store.find_reusable("f1", ttl_seconds=10, run_id="run").job_id == "fresh"
    assert store.find_reusable("f2", ttl_seconds=10, run_id="run") is None
    assert store.find_reusable("f3", ttl_seconds=TTL, run_id="run") is None


def test_find_reusable_prefers_the_newest_candidate(open_jobs):
    store = open_jobs()
    now = time.time()
    store.put(_job("older", status=JobStatus.SUCCEEDED, created_at=now - 20))
    store.put(_job("newer", status=JobStatus.SUCCEEDED, created_at=now - 10))
    assert store.find_reusable("fp", ttl_seconds=TTL, run_id="run").job_id == "newer"


def test_concurrent_submissions_create_exactly_one_job(open_jobs):
    handles = [open_jobs() for _ in range(8)]
    results = race(8, lambda i: handles[i].get_or_create(_job(f"j{i}"), ttl_seconds=TTL))
    assert not [r for r in results if isinstance(r, BaseException)]
    assert sum(created for _job_, created in results) == 1
    assert len({job.job_id for job, _created in results}) == 1


# -- terminal verdicts and cancellation ---------------------------------------

def test_put_if_not_terminal_never_overwrites_a_terminal_job(open_jobs):
    store = open_jobs()
    assert store.put_if_not_terminal(_job(status=JobStatus.RUNNING)) is True
    store.put(_job(status=JobStatus.SUCCEEDED))
    assert store.put_if_not_terminal(_job(status=JobStatus.RUNNING)) is False
    assert store.get("j1").status is JobStatus.SUCCEEDED


def test_stale_snapshot_cannot_erase_a_cancellation_from_another_handle(open_jobs):
    runner, api = open_jobs(), open_jobs()
    runner.put(_job())
    snapshot = runner.get("j1")
    assert api.request_cancel("j1", at=123.0) is True
    snapshot.progress = "half way"
    assert runner.put_if_not_terminal(snapshot) is True
    stored = api.get("j1")
    assert stored.progress == "half way"
    assert stored.cancel_requested_at == 123.0


def test_request_cancel_records_the_first_request_only(open_jobs):
    store = open_jobs()
    store.put(_job())
    assert store.request_cancel("j1", at=1.0) is True
    assert store.request_cancel("j1", at=2.0) is True
    assert store.get("j1").cancel_requested_at == 1.0
    store.put(_job("done", fingerprint="other", status=JobStatus.CANCELLED))
    assert store.request_cancel("done", at=3.0) is False
    assert store.request_cancel("missing", at=3.0) is False


def test_heartbeat_updates_progress_fields_only_while_running(open_jobs):
    store = open_jobs()
    store.put(_job())
    assert store.heartbeat("j1", at=10.0, progress="x" * 600) is True
    assert store.heartbeat("j1", at=11.0) is True  # empty progress keeps the last one
    job = store.get("j1")
    assert (job.heartbeat_at, job.progress) == (11.0, "x" * 500)
    store.put(_job(status=JobStatus.FAILED))
    assert store.heartbeat("j1", at=12.0, progress="late") is False
    assert store.heartbeat("missing", at=12.0) is False


def test_heartbeat_from_one_handle_keeps_a_cancellation_from_another(open_jobs):
    runner, api = open_jobs(), open_jobs()
    runner.put(_job())
    api.request_cancel("j1", at=5.0)
    runner.heartbeat("j1", at=6.0, progress="still going")
    assert api.get("j1").cancel_requested_at == 5.0


def test_racing_heartbeats_never_drop_a_concurrent_cancellation(open_jobs):
    setup = open_jobs()
    setup.put(_job())
    handles = [open_jobs() for _ in range(10)]

    def act(i: int):
        if i == 0:
            return handles[i].request_cancel("j1", at=1.0)
        return handles[i].heartbeat("j1", at=float(i), progress=f"beat {i}")

    results = race(10, act)
    assert results == [True] * 10
    assert setup.get("j1").cancel_requested_at == 1.0


def test_racing_updates_never_resurrect_a_terminal_job(open_jobs):
    setup = open_jobs()
    setup.put(_job())
    handles = [open_jobs() for _ in range(10)]

    def act(i: int):
        if i == 0:
            return handles[i].put(_job(status=JobStatus.SUCCEEDED))
        return handles[i].put_if_not_terminal(_job(status=JobStatus.RUNNING))

    results = race(10, act)
    assert not [r for r in results if isinstance(r, BaseException)]
    assert setup.get("j1").status is JobStatus.SUCCEEDED
