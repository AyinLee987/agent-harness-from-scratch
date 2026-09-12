"""Keep slow tools outside the agent stack and bound their resource lifetime.

Process mode bounds startup, execution, parallelism and queue admission.
Cooperative mode is an explicit compatibility option for stateful tools;
its deadlines cannot forcibly stop Python threads.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import math
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import cloudpickle

from ..errors import ControlSignal, RecoverableToolError
from ..execution_control import get_execution_control
from ..observability import get_logger, log_event
from ..tools import BaseTool
from .models import Job, JobStatus
from .store import InMemoryJobStore, JobStore

logger = get_logger(__name__)


@dataclass(frozen=True)
class JobBudget:
    """Limits shared by every job one runner executes.

    max_duration_seconds measures tool execution after worker readiness.
    Spawn/import/deserialization time has its own startup_timeout_seconds.
    Process shutdown adds at most the termination grace and reap timeout.
    """

    max_parallel_jobs: int = 4
    max_duration_seconds: float = 3600.0
    stall_timeout_seconds: float = 300.0
    dedupe_ttl_seconds: float = 900.0
    max_queued_jobs: int = 64
    startup_timeout_seconds: float = 10.0
    max_result_bytes: int = 1_000_000

    def __post_init__(self) -> None:
        for name in ("max_duration_seconds", "stall_timeout_seconds",
                     "dedupe_ttl_seconds", "startup_timeout_seconds"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        for name in ("max_parallel_jobs", "max_queued_jobs", "max_result_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer.")
        if self.max_result_bytes < 1:
            raise ValueError("max_result_bytes must be positive.")
        if self.max_queued_jobs < 0:
            raise ValueError("max_queued_jobs cannot be negative.")
        if self.max_parallel_jobs < 1:
            raise ValueError("max_parallel_jobs must be at least 1.")


class JobContext:
    """What a long-running tool gets so it can report in and be stopped.

    A tool opts in simply by accepting a ``job_context`` keyword argument;
    :class:`JobRunner` inspects the signature and only passes one to tools
    that ask. Process mode also terminates tools that ignore the signal;
    cooperative mode requires tool code to honor it and bound its own I/O.
    """

    def __init__(self, job_id: str, cancel_event: threading.Event, on_heartbeat) -> None:
        self.job_id = job_id
        self._cancel_event = cancel_event
        self._on_heartbeat = on_heartbeat

    @property
    def cancelled(self) -> bool:
        """Check this at your own checkpoints and return/raise promptly."""

        return self._cancel_event.is_set()

    def heartbeat(self, progress: str = "") -> None:
        """Report that work is still happening, optionally with a note."""

        self._on_heartbeat(progress)

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise JobCancelled(self.job_id)


class JobCancelled(ControlSignal):
    """Raised inside a tool by :meth:`JobContext.raise_if_cancelled`.

    A :class:`~agent.errors.ControlSignal` rather than a plain exception so
    :class:`~agent.tools.FunctionTool` lets it through untouched. As an
    ordinary exception it was being classified as a ``FatalToolError`` on
    the way out, which both hid it from the runner's own ``except
    JobCancelled`` and logged a deliberate cancellation as ``job.failed``.
    """

    def __init__(self, job_id: str) -> None:
        super().__init__(f"Job {job_id} was cancelled.")


def fingerprint(tool_name: str, arguments: Dict[str, Any]) -> str:
    """Idempotency key for ``(tool, arguments)``.

    Key order is normalized so ``{"a": 1, "b": 2}`` and ``{"b": 2, "a": 1}``
    hash identically. Values are **not** normalized.

    This deliberately no longer matches ``_detect_loop``'s canonicalization
    in ``agent/trigger/react_loop.py``, which it was originally copied from.
    That function lowercases the whole argument blob, and for a *heuristic*
    that is fine: over-matching there costs at worst one early stop. Here
    the same lowercasing was a correctness bug, because this key decides
    whether to hand back an existing job's result: ``text="Alpha"`` and
    ``text="alpha"`` collided, so the second submission returned the first
    one's output. Case-sensitive URL paths, query strings and file contents
    were all affected. A heuristic's canonicalization does not transfer to
    an idempotency key -- see BUGS.md #11.
    """

    try:
        canon = json.dumps(arguments, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        canon = str(arguments)
    return hashlib.sha256(f"{tool_name}\0{canon}".encode("utf-8")).hexdigest()


class JobRunner:
    """Run isolated tools with a bounded queue and store-owned idempotency.

    The default process mode can stop noncooperative tools and their child
    processes. Tools capturing in-process clients or locks must explicitly
    opt into execution_mode="cooperative"; that mode cannot promise a hard
    deadline and must use bounded I/O and JobContext cancellation themselves.
    """

    def __init__(
        self,
        store: Optional[JobStore] = None,
        budget: Optional[JobBudget] = None,
        *,
        execution_mode: str = "process",
    ) -> None:
        if execution_mode not in {"process", "cooperative"}:
            raise ValueError("execution_mode must be 'process' or 'cooperative'.")
        self.store = store or InMemoryJobStore()
        self.budget = budget or JobBudget()
        self.execution_mode = execution_mode
        self._executor = ThreadPoolExecutor(
            max_workers=self.budget.max_parallel_jobs, thread_name_prefix="job"
        )
        self._condition = threading.Condition(threading.RLock())
        self._cancel_events: Dict[str, threading.Event] = {}
        self._futures: Dict[str, Future] = {}
        self._stop_requests: Dict[str, JobStatus] = {}
        self._closed = False

    def submit(
        self,
        tool: BaseTool,
        arguments: Dict[str, Any],
        *,
        run_id: str = "",
    ) -> Job:
        """Atomically reuse or enqueue work within its originating run.

        Pending/running jobs remain reusable regardless of TTL. Successful
        results use a TTL measured from their original submission. Failed, cancelled and timed-out jobs may be submitted again.
        No explicit run id means the standalone caller's empty scope.
        """

        key = fingerprint(tool.name, arguments)
        with self._condition:
            if self._closed:
                raise RecoverableToolError("Job runner is closed.")
            existing = self.store.find_reusable(
                key, ttl_seconds=self.budget.dedupe_ttl_seconds, run_id=run_id
            )
            if existing is not None:
                return existing
            if len(self._futures) >= (
                self.budget.max_parallel_jobs + self.budget.max_queued_jobs
            ):
                raise RecoverableToolError("Job queue is full. Wait for an existing job.")
            tool.validate_arguments(arguments)
            payload = None
            if self.execution_mode == "process":
                try:
                    payload = cloudpickle.dumps((tool, dict(arguments)))
                except Exception as exc:
                    raise RecoverableToolError(
                        "This tool cannot run in an isolated process. Construct its "
                        "clients inside the tool, or explicitly configure a "
                        "cooperative runner for tools with bounded I/O."
                    ) from exc
            proposed = Job(
                job_id=uuid.uuid4().hex[:12],
                tool_name=tool.name,
                fingerprint=key,
                run_id=run_id,
                arguments=dict(arguments),
            )
            job, created = self.store.get_or_create(
                proposed, ttl_seconds=self.budget.dedupe_ttl_seconds
            )
            if not created:
                return job
            self._cancel_events[job.job_id] = threading.Event()
            try:
                future = self._executor.submit(
                    self._execute, job.job_id, tool, dict(arguments), payload
                )
                self._futures[job.job_id] = future
                future.add_done_callback(
                    lambda completed, job_id=job.job_id: self._forget(job_id)
                )
            except BaseException:
                self._cancel_events.pop(job.job_id, None)
                self._finish(job.job_id, JobStatus.FAILED, error="Job scheduling failed.")
                raise
        log_event(
            logger, logging.INFO, "job.submit.accepted",
            job_id=job.job_id, tool_name=tool.name,
            argument_keys=sorted(arguments.keys()),
        )
        return job

    def get(self, job_id: str) -> Optional[Job]:
        return self.store.get(job_id)

    def await_jobs(
        self, job_ids: Sequence[str], timeout_seconds: float
    ) -> List[Job]:
        """Wait for terminal results, returning current state at the deadline."""

        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        deadline = time.monotonic() + timeout_seconds
        ids = [str(item) for item in job_ids]
        control = get_execution_control()
        while True:
            if control is not None:
                control.check()
            jobs = [self.store.get(item) for item in ids]
            found = [job for job in jobs if job is not None]
            if all(job.terminal for job in found) and len(found) == len(ids):
                return found
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return found
            with self._condition:
                self._condition.wait(timeout=min(remaining, 0.05, control.remaining())
                                     if control is not None else min(remaining, 0.1))

    def cancel(self, job_id: str) -> Optional[Job]:
        """Cancel queued work, or stop and reap an owned isolated invocation.

        Cooperative mode only requests cancellation; it cannot force Python
        code in another thread to stop. For another runner's job, persist
        cancellation intent; only its owner can report execution has stopped.
        An orphan stays requested until an explicit recovery policy handles it.
        """

        job = self.store.get(job_id)
        if job is None or job.terminal:
            return job
        self.store.request_cancel(job_id, at=time.time())
        with self._condition:
            event = self._cancel_events.get(job_id)
            future = self._futures.get(job_id)
            if event is not None:
                self._stop_requests[job_id] = JobStatus.CANCELLED
                event.set()
            # Future.cancel() leaves its WorkItem in ThreadPoolExecutor's queue
            # but runs our done callback immediately. Keep cancelled waiters
            # counted until a worker actually dequeues them, so repeated
            # submit/cancel cannot bypass max_queued_jobs and retain payloads.
            queued = (
                future is not None and not future.running() and not future.done()
            )
        if queued or (future is not None and self.execution_mode == "cooperative"):
            self._finish(job_id, JobStatus.CANCELLED, error="cancelled")
        elif future is not None:
            # The supervisor publishes cancellation only after process cleanup.
            future.result(timeout=self.budget.startup_timeout_seconds + 3.0)
        self._notify()
        return self.store.get(job_id)

    def close(self) -> None:
        with self._condition:
            if self._closed:
                return
            self._closed = True
            futures = list(self._futures.items())
            for job_id, event in self._cancel_events.items():
                self._stop_requests[job_id] = JobStatus.CANCELLED
                event.set()
        for job_id, future in futures:
            if future.cancel() or self.execution_mode == "cooperative":
                self._finish(job_id, JobStatus.CANCELLED, error="runner closed")
        self._executor.shutdown(
            wait=self.execution_mode == "process", cancel_futures=True
        )

    def __enter__(self) -> "JobRunner":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _forget(self, job_id: str) -> None:
        with self._condition:
            self._futures.pop(job_id, None)
            self._cancel_events.pop(job_id, None)
            self._stop_requests.pop(job_id, None)
            self._condition.notify_all()

    def _execute(
        self, job_id: str, tool: BaseTool, arguments: Dict[str, Any],
        payload: Optional[bytes] = None,
    ) -> None:
        job = self.store.get(job_id)
        if job is None or job.terminal:
            return
        if job.cancel_requested_at is not None:
            self._finish(job_id, JobStatus.CANCELLED, error="cancelled")
            return
        with self._condition:
            cancel_event = self._cancel_events.get(job_id) or threading.Event()
        job.status = JobStatus.RUNNING
        job.started_at = time.time()
        job.heartbeat_at = job.started_at
        if not self.store.put_if_not_terminal(job):
            self._notify()
            return
        self._notify()
        if self.execution_mode == "process":
            if payload is None:
                payload = cloudpickle.dumps((tool, arguments))
            self._execute_isolated(job_id, tool, payload, cancel_event)
        else:
            self._execute_cooperative(job_id, tool, arguments, cancel_event)

    def _execute_isolated(
        self, job_id: str, tool: BaseTool, payload: bytes,
        cancel_event: threading.Event,
    ) -> None:
        from .process import IsolatedToolExecution

        invocation = None
        status = JobStatus.FAILED
        result = None
        error = "Job process exited without a result."
        ready = False
        deadline = time.monotonic() + self.budget.startup_timeout_seconds
        heartbeat_at = time.monotonic()
        try:
            invocation = IsolatedToolExecution(payload, job_id, self.budget.max_result_bytes)
            while True:
                current = self.store.get(job_id)
                if (cancel_event.is_set() or current is None or current.terminal
                        or current.cancel_requested_at is not None):
                    status = self._stop_requests.get(job_id, JobStatus.CANCELLED)
                    error = "cancelled"
                    break
                now = time.monotonic()
                if now >= deadline:
                    status = JobStatus.TIMED_OUT
                    error = "timed out (max_duration)" if ready else "timed out (startup)"
                    break
                if ready and _accepts_job_context(tool) and (
                    now - heartbeat_at >= self.budget.stall_timeout_seconds
                ):
                    status = JobStatus.TIMED_OUT
                    error = "timed out (no_heartbeat)"
                    break
                if not invocation.connection.poll(min(0.05, deadline - now)):
                    if not invocation.process.is_alive():
                        break
                    continue
                kind, value = invocation.connection.recv()
                if kind == "ready":
                    ready = True
                    deadline = time.monotonic() + self.budget.max_duration_seconds
                    heartbeat_at = time.monotonic()
                elif kind == "heartbeat":
                    heartbeat_at = time.monotonic()
                    self._heartbeat(job_id, value)
                elif kind == "result":
                    status, result, error = JobStatus.SUCCEEDED, value, None
                    break
                elif kind == "cancelled":
                    status, error = JobStatus.CANCELLED, "cancelled"
                    break
                elif kind == "error":
                    error = value
                    break
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            if invocation is not None:
                invocation.close()
        # Publishing terminal state after close means a result also certifies
        # that this invocation no longer occupies a process or execution slot.
        self._finish(job_id, status, result=result, error=error)

    def _execute_cooperative(
        self, job_id: str, tool: BaseTool, arguments: Dict[str, Any],
        cancel_event: threading.Event,
    ) -> None:
        watchdog = _CooperativeWatchdog(self, job_id, _accepts_job_context(tool))
        watchdog.start()
        try:
            result = self._invoke(tool, arguments, job_id, cancel_event)
            self._finish(job_id, JobStatus.SUCCEEDED, result=str(result))
        except JobCancelled:
            self._finish(job_id, JobStatus.CANCELLED, error="cancelled")
        except Exception as exc:
            self._finish(job_id, JobStatus.FAILED, error=f"{type(exc).__name__}: {exc}")
        finally:
            watchdog.stop()
            watchdog.join(timeout=0.2)

    def _invoke(
        self, tool: BaseTool, arguments: Dict[str, Any], job_id: str,
        cancel_event: threading.Event,
    ) -> str:
        if _accepts_job_context(tool):
            context = JobContext(
                job_id, cancel_event, lambda progress: self._heartbeat(job_id, progress)
            )
            return tool.run(**arguments, job_context=context)
        return tool.run(**arguments)

    def _heartbeat(self, job_id: str, progress: str) -> None:
        self.store.heartbeat(job_id, at=time.time(), progress=progress)

    def _time_out(self, job_id: str, reason: str) -> None:
        with self._condition:
            event = self._cancel_events.get(job_id)
            if event is not None:
                self._stop_requests[job_id] = JobStatus.TIMED_OUT
                event.set()
        self._finish(job_id, JobStatus.TIMED_OUT, error=f"timed out ({reason})")

    def _finish(
        self, job_id: str, status: JobStatus, *,
        result: Optional[str] = None, error: Optional[str] = None,
    ) -> None:
        job = self.store.get(job_id)
        if job is None:
            return
        job.status = status
        job.finished_at = time.time()
        job.result = result
        job.error = error
        if not self.store.put_if_not_terminal(job):
            self._notify()
            return
        self._notify()
        log_event(
            logger,
            logging.INFO if status is JobStatus.SUCCEEDED else logging.WARNING,
            "job.completed", job_id=job_id, status=status.value,
            elapsed_seconds=round(job.elapsed_seconds(), 2),
        )

    def _notify(self) -> None:
        with self._condition:
            self._condition.notify_all()


def _accepts_job_context(tool: BaseTool) -> bool:
    """Whether ``tool.run`` takes a ``job_context`` keyword argument."""

    target = getattr(tool, "_func", None) or tool.run
    try:
        parameters = inspect.signature(target).parameters
    except (TypeError, ValueError):  # pragma: no cover - exotic callables
        return False
    return "job_context" in parameters


class _CooperativeWatchdog(threading.Thread):
    """Relay shared-store cancellation and deadlines to cooperative tools."""

    def __init__(self, runner: "JobRunner", job_id: str, heartbeats: bool) -> None:
        super().__init__(name=f"job-watch-{job_id}", daemon=True)
        self._runner = runner
        self._job_id = job_id
        self._heartbeats = heartbeats
        self._stop_event = threading.Event()

    def run(self) -> None:
        while not self._stop_event.wait(0.05):
            job = self._runner.store.get(self._job_id)
            if job is None or job.terminal:
                return
            if job.cancel_requested_at is not None:
                self._runner.cancel(self._job_id)
                return
            if time.time() - (job.started_at or job.created_at) >= (
                self._runner.budget.max_duration_seconds
            ):
                self._runner._time_out(self._job_id, "max_duration")
                return
            if self._heartbeats and job.heartbeat_at is not None and (
                time.time() - job.heartbeat_at >= self._runner.budget.stall_timeout_seconds
            ):
                self._runner._time_out(self._job_id, "no_heartbeat")
                return

    def stop(self) -> None:
        self._stop_event.set()
