"""Separate admitted runs from short I/O work and expose their thread usage."""

from __future__ import annotations

import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, TypeVar

from .metrics import METRICS, MetricsRegistry

_T = TypeVar("_T")


class RunExecutor(ThreadPoolExecutor):
    def __init__(self, max_workers: int, *, name: str,
                 registry: MetricsRegistry = METRICS) -> None:
        if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
            raise ValueError("max_workers must be an integer >= 1")
        super().__init__(max_workers=max_workers, thread_name_prefix=name)
        self.name = name
        self._registry = registry
        self._stats_lock = threading.Lock()
        self._active = 0
        self._queued = 0
        registry.gauge_callback(
            f"agent_executor_{name}_active_threads", "Currently executing threads",
            lambda: self.active,
        )
        registry.gauge_callback(
            f"agent_executor_{name}_queued_tasks", "Tasks waiting for a thread",
            lambda: self.queued,
        )

    def submit(self, fn: Callable[..., _T], /, *args: Any, **kwargs: Any) -> Future[_T]:
        started = False
        with self._stats_lock:
            self._queued += 1

        def call() -> _T:
            nonlocal started
            with self._stats_lock:
                started = True
                self._queued -= 1
                self._active += 1
            try:
                return fn(*args, **kwargs)
            finally:
                with self._stats_lock:
                    self._active -= 1

        try:
            future = super().submit(call)
        except BaseException:
            with self._stats_lock:
                self._queued -= 1
            raise

        def completed(done: Future[_T]) -> None:
            with self._stats_lock:
                if done.cancelled() and not started:
                    self._queued -= 1

        future.add_done_callback(completed)
        return future

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        self._registry.unregister_callback(f"agent_executor_{self.name}_active_threads")
        self._registry.unregister_callback(f"agent_executor_{self.name}_queued_tasks")
        super().shutdown(wait=wait, cancel_futures=cancel_futures)

    @property
    def active(self) -> int:
        with self._stats_lock:
            return self._active

    @property
    def queued(self) -> int:
        with self._stats_lock:
            return self._queued

    @property
    def max_workers(self) -> int:
        return self._max_workers
