"""Keep unfinished Worker resources owned after their HTTP request has ended.

The application retains each closed runtime until real cleanup completes.
One lazy daemon retries all retained runtimes; a hung Worker cannot create
one more cleanup thread per request. Worker admission still owns capacity.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from typing import Dict, List, Optional, Protocol

from agent.observability import get_logger, log_event

logger = get_logger(__name__)


class WorkerRuntime(Protocol):
    def close(self) -> List[str]: ...

    def retry_cleanup(self, timeout_seconds: float = 0.05) -> List[str]: ...


class ToolCleanup(Protocol):
    def has_pending_cleanup(self) -> bool: ...

    def cleanup_pending(self, reap_timeout_seconds: float = 0.1) -> bool: ...


class WorkerCleanupSupervisor:
    """Retain runtimes, not just occupied semaphore counts, until they stop."""

    def __init__(
        self, retry_interval_seconds: float = 0.25, reap_timeout_seconds: float = 0.05,
    ) -> None:
        for value in (retry_interval_seconds, reap_timeout_seconds):
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError("Cleanup timings must be finite and positive.")
        self.retry_interval_seconds = retry_interval_seconds
        self.reap_timeout_seconds = reap_timeout_seconds
        self._pending: Dict[int, WorkerRuntime] = {}
        self._condition = threading.Condition()
        self._thread: Optional[threading.Thread] = None

    @property
    def pending_count(self) -> int:
        with self._condition:
            return len(self._pending)

    def defer(self, runtime: WorkerRuntime) -> None:
        with self._condition:
            key = id(runtime)
            fresh = key not in self._pending
            self._pending[key] = runtime
            if self._thread is None:
                worker = threading.Thread(target=self._run, name="worker-cleanup", daemon=True)
                self._thread = worker
                try:
                    worker.start()
                except BaseException:
                    self._thread = None
                    raise
        if fresh:
            self._log("worker.cleanup.deferred")

    def wait_until_idle(self, timeout_seconds: float = 2.0) -> bool:
        """Wait for test/application shutdown without dropping unresolved owners."""

        if isinstance(timeout_seconds, bool) or not math.isfinite(timeout_seconds) or timeout_seconds < 0:
            raise ValueError("Idle wait timeout must be finite and non-negative.")
        deadline = time.monotonic() + timeout_seconds
        with self._condition:
            while self._pending or self._thread is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(timeout=remaining)
        return True

    def _run(self) -> None:
        while True:
            with self._condition:
                if not self._pending:
                    self._thread = None
                    self._condition.notify_all()
                    return
                pending = list(self._pending.items())
            for key, runtime in pending:
                try:
                    remaining = runtime.retry_cleanup(self.reap_timeout_seconds)
                except Exception:
                    # Keep the owner through repeated OS cleanup failures.
                    # The original close reported failure; retries stay quiet.
                    continue
                if remaining:
                    continue
                with self._condition:
                    if self._pending.get(key) is runtime:
                        del self._pending[key]
                self._log("worker.cleanup.completed")
            # Drop snapshot references before declaring the supervisor idle.
            del runtime
            pending.clear()
            with self._condition:
                if self._pending:
                    self._condition.wait(timeout=self.retry_interval_seconds)

    @staticmethod
    def _log(event: str) -> None:
        try:
            log_event(logger, logging.INFO, event)
        except Exception:
            # Logging cannot drop a resource owner or stop the cleanup loop.
            pass


_CLEANUP_SUPERVISOR = WorkerCleanupSupervisor()


def close_worker_runtime(
    runtime: WorkerRuntime, *, supervisor: Optional[WorkerCleanupSupervisor] = None,
    execution_policy: Optional[ToolCleanup] = None,
) -> List[str]:
    """Close now, retaining the runtime when a request cannot wait any longer."""

    owner = supervisor if supervisor is not None else _CLEANUP_SUPERVISOR
    try:
        try:
            remaining = runtime.close() or []
        except Exception:
            owner.defer(runtime)
            raise
        if remaining:
            owner.defer(runtime)
        return remaining
    finally:
        pending = getattr(execution_policy, "has_pending_cleanup", None)
        # Unlike Workers, Leader tools have no separate capacity semaphore.
        # Keep this request's admission until the OS confirms their termination.
        # A persistent OS cleanup failure therefore keeps the slot occupied.
        while callable(pending) and pending():
            try:
                execution_policy.cleanup_pending(0.05)
            except Exception:
                pass
            if pending():
                time.sleep(0.05)
