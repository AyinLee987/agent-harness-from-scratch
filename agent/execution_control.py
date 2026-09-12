"""Carry one run's deadline and cancellation request through synchronous I/O.

The context variable carries a reference, never a second copy of run state.
Adapters crossing a persistent thread boundary must pass that reference
explicitly. Checking a deadline does not forcibly interrupt arbitrary code.
"""

from __future__ import annotations

import math
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Iterator, Optional

from .errors import ControlSignal


class DeadlineExceeded(ControlSignal):
    """The run exhausted its execution time and must stop starting work."""


class ExecutionCancelled(ControlSignal):
    """The owner requested that this execution stop and release its resources."""


@dataclass(frozen=True)
class ExecutionControl:
    deadline: Optional[float]
    cancel_event: threading.Event
    parent: Optional[ExecutionControl] = None

    def __post_init__(self) -> None:
        if self.deadline is not None and not math.isfinite(self.deadline):
            raise ValueError("Execution deadline must be finite.")

    def check(self) -> None:
        if self.parent is not None:
            self.parent.check()
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise DeadlineExceeded("Worker execution deadline exceeded.")
        if self.cancel_event.is_set():
            raise ExecutionCancelled("Worker execution was cancelled.")

    def remaining(self) -> float:
        self.check()
        # A request may carry cancellation without imposing a new time limit.
        # Local adapters still clamp this to their own finite I/O timeout.
        remaining = self.deadline - time.monotonic() if self.deadline is not None else math.inf
        if self.parent is not None:
            remaining = min(remaining, self.parent.remaining())
        if remaining <= 0:
            raise DeadlineExceeded("Worker execution deadline exceeded.")
        return remaining

    def timeout(self, local_limit: float) -> float:
        if not math.isfinite(local_limit) or local_limit <= 0:
            raise ValueError("Local timeout must be finite and positive.")
        return min(local_limit, self.remaining())

    def wait(self, seconds: float) -> None:
        """Wait through a backoff while observing cancellation from any owner."""
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Wait duration must be finite and non-negative.")
        until = time.monotonic() + seconds
        while True:
            self.check()
            remaining = until - time.monotonic()
            if remaining <= 0:
                return
            interval = min(remaining, self.remaining())
            if self.parent is not None:
                interval = min(0.05, interval)
            self.cancel_event.wait(interval)


_execution_control: ContextVar[Optional[ExecutionControl]] = ContextVar(
    "execution_control", default=None
)


def get_execution_control() -> Optional[ExecutionControl]:
    return _execution_control.get()


def check_execution_control() -> None:
    control = get_execution_control()
    if control is not None:
        control.check()


@contextmanager
def execution_lock(lock: Any) -> Iterator[None]:
    """Wait for a shared local lock without hiding run cancellation."""
    control = get_execution_control()
    if control is None:
        with lock:
            yield
        return
    while not lock.acquire(timeout=min(0.05, control.remaining())):
        control.check()
    try:
        control.check()
        yield
    finally:
        lock.release()


@contextmanager
def use_execution_control(
    control: Optional[ExecutionControl],
) -> Iterator[Optional[ExecutionControl]]:
    token = _execution_control.set(control)
    try:
        yield control
    finally:
        _execution_control.reset(token)
