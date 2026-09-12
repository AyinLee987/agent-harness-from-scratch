"""A completed HTTP request must not abandon a Worker that still owns resources."""

from __future__ import annotations

import gc
import threading
import weakref

import pytest

from app.worker_cleanup import WorkerCleanupSupervisor, close_worker_runtime


def test_leader_cleanup_holds_admission_through_failed_os_reaping() -> None:
    ready = threading.Event()
    attempted = threading.Event()
    capacity = threading.BoundedSemaphore(1)

    class Runtime:
        def close(self):
            return []

    class Policy:
        stopped = False

        def has_pending_cleanup(self):
            return not self.stopped

        def cleanup_pending(self, reap_timeout_seconds=0.1):
            attempted.set()
            if not ready.is_set():
                raise OSError("Temporary OS cleanup failure.")
            self.stopped = True
            return True

    def execute():
        with capacity:
            close_worker_runtime(Runtime(), execution_policy=Policy())

    worker = threading.Thread(target=execute)
    worker.start()
    try:
        assert attempted.wait(2)
        assert worker.is_alive()
        assert not capacity.acquire(blocking=False)
    finally:
        ready.set()
        worker.join(2)
    assert not worker.is_alive()
    assert capacity.acquire(blocking=False)
    capacity.release()


class _Runtime:
    def __init__(self, ready: threading.Event, capacity: threading.BoundedSemaphore) -> None:
        self.ready = ready
        self.capacity = capacity
        assert capacity.acquire(blocking=False)
        self.entered = threading.Event()
        self.close_calls = 0
        self.retry_calls = 0
        self.stopped = False
        self.cleanup_threads = set()

    def close(self):
        self.close_calls += 1
        return [] if self.stopped else ["task"]

    def retry_cleanup(self, timeout_seconds=0.05):
        self.retry_calls += 1
        self.cleanup_threads.add(threading.get_ident())
        self.entered.set()
        if not self.ready.wait(min(timeout_seconds, 0.02)):
            return ["task"]
        if not self.stopped:
            self.capacity.release()
            self.stopped = True
        return []


def test_normal_close_does_not_start_a_cleanup_thread() -> None:
    supervisor = WorkerCleanupSupervisor()

    class FinishedRuntime:
        def close(self):
            return []

        def retry_cleanup(self, timeout_seconds=0.05):
            raise AssertionError("Normal close requires no retry.")

    assert close_worker_runtime(FinishedRuntime(), supervisor=supervisor) == []
    assert supervisor.pending_count == 0
    assert supervisor._thread is None
    assert supervisor.wait_until_idle(0)


def test_supervisor_retains_owner_after_request_drops_it_until_capacity_is_released() -> None:
    supervisor = WorkerCleanupSupervisor(0.02, 0.02)
    ready = threading.Event()
    capacity = threading.BoundedSemaphore(1)
    runtime = _Runtime(ready, capacity)
    reference = weakref.ref(runtime)
    try:
        assert close_worker_runtime(runtime, supervisor=supervisor) == ["task"]
        assert runtime.entered.wait(1)
        del runtime
        gc.collect()
        assert reference() is not None
        assert supervisor.pending_count == 1
        assert not capacity.acquire(blocking=False)
        ready.set()
        assert supervisor.wait_until_idle(2)
        gc.collect()
        assert reference() is None
        assert capacity.acquire(blocking=False)
        capacity.release()
    finally:
        ready.set()
        assert supervisor.wait_until_idle(2)


def test_many_runtime_owners_share_one_daemon_and_duplicate_defers_do_not_reap_twice() -> None:
    supervisor = WorkerCleanupSupervisor(0.02, 0.02)
    ready = threading.Event()
    capacity = threading.BoundedSemaphore(3)
    runtimes = [_Runtime(ready, capacity) for _ in range(3)]
    callers = []
    try:
        for runtime in runtimes:
            close_worker_runtime(runtime, supervisor=supervisor)
        worker = supervisor._thread
        assert worker is not None and worker.daemon
        for _ in range(10):
            caller = threading.Thread(target=supervisor.defer, args=(runtimes[0],))
            callers.append(caller)
            caller.start()
        for caller in callers:
            caller.join(1)
            assert not caller.is_alive()
        assert supervisor.pending_count == 3
        for runtime in runtimes:
            assert runtime.entered.wait(1)
        assert supervisor._thread is worker
        assert len(set().union(*(runtime.cleanup_threads for runtime in runtimes))) == 1
        ready.set()
        assert supervisor.wait_until_idle(2)
        worker.join(1)
        assert not worker.is_alive()
        assert supervisor._thread is None
        assert all(runtime.close_calls == 1 for runtime in runtimes)
        for _ in range(3):
            assert capacity.acquire(blocking=False)
        assert not capacity.acquire(blocking=False)
        for _ in range(3):
            capacity.release()
    finally:
        ready.set()
        assert supervisor.wait_until_idle(2)


def test_repeated_cleanup_errors_keep_owner_and_do_not_repeat_close_or_spam_logs(caplog) -> None:
    supervisor = WorkerCleanupSupervisor(0.01, 0.01)
    ready = threading.Event()
    failed_three_times = threading.Event()
    capacity = threading.BoundedSemaphore(1)

    class FailingRuntime(_Runtime):
        def retry_cleanup(self, timeout_seconds=0.05):
            if not self.ready.is_set():
                self.retry_calls += 1
                if self.retry_calls >= 3:
                    failed_three_times.set()
                raise OSError("The process handle cannot be reaped yet.")
            return super().retry_cleanup(timeout_seconds)

    runtime = FailingRuntime(ready, capacity)
    try:
        with caplog.at_level("INFO", logger="agent.app.worker_cleanup"):
            close_worker_runtime(runtime, supervisor=supervisor)
            assert failed_three_times.wait(1)
            assert supervisor.pending_count == 1
            assert runtime.close_calls == 1
            assert not capacity.acquire(blocking=False)
            ready.set()
            assert supervisor.wait_until_idle(2)
        messages = [record.message for record in caplog.records if record.name == "agent.app.worker_cleanup"]
        assert messages.count("worker.cleanup.deferred") == 1
        assert messages.count("worker.cleanup.completed") == 1
    finally:
        ready.set()
        assert supervisor.wait_until_idle(2)


def test_close_exception_propagates_but_runtime_is_retained_for_cleanup() -> None:
    supervisor = WorkerCleanupSupervisor(0.01, 0.01)
    ready = threading.Event()
    capacity = threading.BoundedSemaphore(1)

    class BrokenClose(_Runtime):
        def close(self):
            self.close_calls += 1
            raise RuntimeError("initial close failed")

    runtime = BrokenClose(ready, capacity)
    try:
        with pytest.raises(RuntimeError, match="initial close failed"):
            close_worker_runtime(runtime, supervisor=supervisor)
        assert supervisor.pending_count == 1
        assert not capacity.acquire(blocking=False)
        ready.set()
        assert supervisor.wait_until_idle(2)
        assert runtime.close_calls == 1
        assert runtime.stopped
    finally:
        ready.set()
        assert supervisor.wait_until_idle(2)


def test_supervisor_exits_when_idle_and_restarts_only_for_new_unfinished_work() -> None:
    supervisor = WorkerCleanupSupervisor(0.01, 0.01)
    capacity = threading.BoundedSemaphore(1)
    first_ready = threading.Event()
    first = _Runtime(first_ready, capacity)
    close_worker_runtime(first, supervisor=supervisor)
    first_thread = supervisor._thread
    first_ready.set()
    assert supervisor.wait_until_idle(2)
    first_thread.join(1)
    assert not first_thread.is_alive()

    second_ready = threading.Event()
    second = _Runtime(second_ready, capacity)
    try:
        close_worker_runtime(second, supervisor=supervisor)
        assert supervisor._thread is not first_thread
        second_ready.set()
        assert supervisor.wait_until_idle(2)
    finally:
        second_ready.set()
        assert supervisor.wait_until_idle(2)
