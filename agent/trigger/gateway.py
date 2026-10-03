"""Gateway — unified entry point with rate limiting, concurrency control, and queuing.

Provides a single choke point for all agent invocations so that
rate-limiting, concurrency caps, timeouts, and request queuing are
enforced in one place rather than scattered across entry points.

Usage::

    gateway = AgentGateway(rate_limit=100, max_concurrency=10)
    result = gateway.run(agent, "What is 23 times 17?")
    # or async:
    result = await gateway.arun(agent, "What is 23 times 17?")

Design:
    * Pure Python, zero external dependencies (consistent with the project).
    * Pluggable backends: the default in-memory implementation can be swapped
      for Redis / distributed backends behind the same interfaces.
    * Every request gets a ``trace_id`` for end-to-end observability.
"""

from __future__ import annotations

import asyncio
import math
import time
import threading
import uuid
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, Iterator, Optional, Tuple

from ..execution_control import ExecutionCancelled, ExecutionControl, get_execution_control
from ..metrics import METRICS


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class Admission:
    """One request's accepted place in the gateway.

    Yielded by :meth:`AgentGateway.admit` so a caller that does *not* return
    an :class:`~agent.AgentResult` -- the server's Leader run returns a
    ``MultiAgentRunResult``, which carries subagent results
    :class:`GatewayResult` has no field for -- can still be admission-
    controlled without having its result squeezed through a shape that
    would drop half of it.
    """

    trace_id: str
    queued_ms: float


@dataclass
class GatewayResult:
    """Normalized result from the gateway, wrapping the agent's output."""

    answer: str
    success: bool
    steps: int
    tokens: int
    stop_reason: str
    trajectory: list
    trace_id: str = ""
    queued_ms: float = 0.0
    elapsed_ms: float = 0.0


class AdmissionTicket:
    """Transfer ownership of an acquired slot without coupling it to a thread."""

    def __init__(self, trace_id: str, queued_ms: float, release: Callable[[], None]) -> None:
        self.trace_id = trace_id
        self.queued_ms = queued_ms
        self._release = release
        self._lock = threading.Lock()
        self._released = False

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
        self._release()

    @property
    def released(self) -> bool:
        with self._lock:
            return self._released

    def __enter__(self) -> AdmissionTicket:
        return self

    def __exit__(self, *exc: Any) -> bool:
        self.release()
        return False


class GatewayError(Exception):
    """Raised when a request is rejected by the gateway."""


class UserLimitExceeded(GatewayError):
    """One account has exhausted its queued-and-admitted or rate allowance."""

    def __init__(self, reason: str, retry_after: float) -> None:
        self.reason = reason
        self.retry_after = retry_after
        super().__init__(f"User {reason} limit exceeded; retry after {retry_after:.1f}s")


class _UserLease:
    def __init__(self, gateway: AgentGateway, subject: str) -> None:
        self._gateway = gateway
        self._subject = subject
        self._released = False

    def release(self) -> None:
        with self._gateway._user_lock:
            if self._released:
                return
            self._released = True
            remaining = self._gateway._user_inflight[self._subject] - 1
            if remaining:
                self._gateway._user_inflight[self._subject] = remaining
            else:
                del self._gateway._user_inflight[self._subject]


class RateLimitExceeded(GatewayError):
    """Too many requests — retry after the ``retry_after`` window."""

    def __init__(self, retry_after: float = 1.0) -> None:
        self.retry_after = retry_after
        super().__init__(f"Rate limit exceeded; retry after {retry_after:.1f}s")


class ConcurrencyLimitExceeded(GatewayError):
    """All execution slots are busy."""


class QueueTimeout(GatewayError):
    """Request sat in the queue too long."""


class QueueFull(GatewayError):
    """The wait queue is at its configured limit; nothing started."""


def _record_admission(started: float, outcome: str) -> None:
    try:
        METRICS.histogram(
            "agent_gateway_admission_wait_seconds", "Time spent seeking admission", ("outcome",),
        ).labels(outcome=outcome).observe(time.monotonic() - started)
        METRICS.counter(
            "agent_gateway_admissions_total", "Admission outcomes", ("outcome",),
        ).labels(outcome=outcome).inc()
    except Exception:
        # Observability must never change slot ownership or admission outcomes.
        pass


def _record_rejection(started: float, exc: BaseException) -> None:
    if isinstance(exc, UserLimitExceeded):
        _record_admission(started, "user_rate_limited" if exc.reason == "rate" else "user_concurrency")
    elif isinstance(exc, RateLimitExceeded):
        _record_admission(started, "rate_limited")
    elif isinstance(exc, QueueFull):
        _record_admission(started, "queue_full")
    elif isinstance(exc, QueueTimeout):
        _record_admission(started, "timeout")
    elif isinstance(exc, (asyncio.CancelledError, ExecutionCancelled)):
        _record_admission(started, "cancelled")


# ---------------------------------------------------------------------------
# Rate limiter — sliding window
# ---------------------------------------------------------------------------
class RateLimiter:
    """Sliding-window rate limiter.

    Args:
        max_requests: Maximum requests allowed in ``window_seconds``.
        window_seconds: Size of the sliding window in seconds.
    """

    def __init__(self, max_requests: int = 100, window_seconds: float = 1.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: Deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> bool:
        """Try to acquire a rate-limit slot.  Returns ``True`` if allowed."""
        with self._lock:
            now = time.monotonic()
            # Prune expired hits.
            cutoff = now - self.window_seconds
            while self._hits and self._hits[0] <= cutoff:
                self._hits.popleft()
            if len(self._hits) >= self.max_requests:
                return False
            self._hits.append(now)
            return True

    @property
    def current_rate(self) -> float:
        """Approximate current request rate."""
        with self._lock:
            cutoff = time.monotonic() - self.window_seconds
            return sum(1 for h in self._hits if h > cutoff)


# ---------------------------------------------------------------------------
# Concurrency guard — semaphore
# ---------------------------------------------------------------------------
class ConcurrencyGuard:
    """Simple semaphore-based concurrency limiter.

    Args:
        max_concurrency: Maximum number of concurrent executions.
    """

    def __init__(self, max_concurrency: int = 10) -> None:
        self._semaphore = threading.BoundedSemaphore(max_concurrency)
        self._waiters: Deque[Tuple[asyncio.AbstractEventLoop, asyncio.Event]] = deque()
        self._lock = threading.Lock()

    def acquire(self, blocking: bool = False, timeout: Optional[float] = None) -> bool:
        """Try to acquire a concurrency slot."""
        return self._semaphore.acquire(blocking=blocking, timeout=timeout)

    def release(self) -> None:
        """Release a concurrency slot."""
        self._semaphore.release()
        with self._lock:
            while self._waiters:
                loop, event = self._waiters.popleft()
                try:
                    loop.call_soon_threadsafe(event.set)
                    break
                except RuntimeError:
                    # A closed loop cannot use a wake hint; try the next waiter.
                    continue

    async def acquire_async(self, *, deadline: float,
                            control: Optional[ExecutionControl]) -> bool:
        if control is not None:
            control.check()
        if self.acquire(blocking=False):
            return True
        loop = asyncio.get_running_loop()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            if control is not None:
                control.check()
            if self.acquire(blocking=False):
                return True
            event = asyncio.Event()
            waiter = (loop, event)
            with self._lock:
                self._waiters.append(waiter)
            try:
                await asyncio.wait_for(event.wait(), timeout=min(0.05, remaining))
            except asyncio.TimeoutError:
                pass
            finally:
                with self._lock:
                    for index, entry in enumerate(self._waiters):
                        if entry is waiter:
                            del self._waiters[index]
                            break

    @property
    def waiting(self) -> int:
        with self._lock:
            return len(self._waiters)

    @property
    def available(self) -> int:
        return self._semaphore._value  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Request queue
# ---------------------------------------------------------------------------
@dataclass(eq=False)
class _QueuedRequest:
    """``eq=False`` so ``list.remove`` matches on identity: two requests that
    happened to be enqueued in the same clock tick must not be confused."""

    trace_id: str
    enqueued_at: float


class RequestQueue:
    """Tracks requests currently waiting for a concurrency slot.

    Each :meth:`enqueue` must be paired with a :meth:`release` of *that*
    handle, whichever way the wait ends. Popping "the oldest" instead is
    what the first version did, and it was wrong twice over: an admitted
    request was never removed at all (so :attr:`size` only ever grew, and
    the list leaked one entry per request for the process's lifetime), and
    the one path that did remove an entry removed a different request's.
    Neither surfaced until the gateway was actually wired into the server.

    Args:
        queue_timeout: Maximum seconds a request can wait before being rejected.
        max_size: Maximum waiting requests, or None for no queue limit.
    """

    def __init__(self, queue_timeout: float = 30.0, max_size: Optional[int] = None) -> None:
        if max_size is not None and (
            isinstance(max_size, bool) or not isinstance(max_size, int) or max_size < 1
        ):
            raise ValueError("max_size must be None or an integer >= 1")
        self.queue_timeout = queue_timeout
        self.max_size = max_size
        self._queue: list[_QueuedRequest] = []
        self._lock = threading.Lock()

    def enqueue(self, trace_id: str) -> _QueuedRequest:
        """Add a request to the queue.  Returns the queued item."""
        req = _QueuedRequest(trace_id=trace_id, enqueued_at=time.monotonic())
        with self._lock:
            if self.max_size is not None and len(self._queue) >= self.max_size:
                raise QueueFull("Request wait queue is full")
            self._queue.append(req)
        return req

    def release(self, req: _QueuedRequest) -> None:
        """Remove ``req`` -- the exact handle :meth:`enqueue` returned."""
        with self._lock:
            try:
                self._queue.remove(req)
            except ValueError:
                # Already pruned by prune_expired(); nothing left to do.
                pass

    def prune_expired(self) -> list[str]:
        """Remove and return trace_ids that have exceeded the timeout."""
        now = time.monotonic()
        expired: list[str] = []
        with self._lock:
            kept: list[_QueuedRequest] = []
            for req in self._queue:
                if now - req.enqueued_at > self.queue_timeout:
                    expired.append(req.trace_id)
                else:
                    kept.append(req)
            self._queue = kept
        return expired

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._queue)


# ---------------------------------------------------------------------------
# Agent Gateway
# ---------------------------------------------------------------------------
class AgentGateway:
    """Unified entry point for agent invocations.

    Enforces rate limiting → concurrency control → queuing, then
    dispatches to the agent's ``run()`` method.

    Args:
        rate_limit: Max requests per second (sliding window).
        max_concurrency: Max simultaneous agent executions.
        queue_timeout: Max seconds a request waits in queue.
        max_queue: Maximum waiting requests, or None for no queue limit.
        trace_id_factory: Optional callable to generate trace ids.

    Example::

        from agent import MockLLM, ReActAgent, ToolRegistry, tool
        from agent.trigger import AgentGateway

        @tool
        def echo(text: str) -> str: return text

        agent = ReActAgent(llm=MockLLM(), tools=ToolRegistry([echo]))
        gateway = AgentGateway(rate_limit=100, max_concurrency=10)

        result = gateway.run(agent, "Hello!")
        print(result.answer)
    """

    def __init__(
        self,
        rate_limit: int = 100,
        max_concurrency: int = 10,
        queue_timeout: float = 30.0,
        rate_window_seconds: float = 1.0,
        trace_id_factory: Optional[Callable[[], str]] = None,
        max_queue: Optional[int] = None,
        per_user_max_inflight: Optional[int] = None,
        per_user_rate_limit: Optional[int] = None,
        per_user_rate_window_seconds: float = 60.0,
        max_tracked_users: int = 10000,
    ) -> None:
        for name, value in (("per_user_max_inflight", per_user_max_inflight),
                            ("per_user_rate_limit", per_user_rate_limit),
                            ("max_tracked_users", max_tracked_users)):
            if value is None and name != "max_tracked_users":
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an integer >= 1.")
        if not math.isfinite(per_user_rate_window_seconds) or per_user_rate_window_seconds <= 0:
            raise ValueError("per_user_rate_window_seconds must be finite and positive.")
        self._rate_limiter = RateLimiter(
            max_requests=rate_limit, window_seconds=rate_window_seconds
        )
        self._concurrency_guard = ConcurrencyGuard(max_concurrency)
        self._queue = RequestQueue(queue_timeout=queue_timeout, max_size=max_queue)
        self._trace_id_factory = trace_id_factory or (lambda: uuid.uuid4().hex[:12])
        self.per_user_max_inflight = per_user_max_inflight
        self.per_user_rate_limit = per_user_rate_limit
        self.per_user_rate_window_seconds = per_user_rate_window_seconds
        self.max_tracked_users = max_tracked_users
        self._user_lock = threading.Lock()
        self._user_inflight: Dict[str, int] = {}
        self._user_hits: Dict[str, Deque[float]] = {}

    def _take_user_lease(self, subject: str) -> Optional[_UserLease]:
        with self._user_lock:
            now = time.monotonic()
            cutoff = now - self.per_user_rate_window_seconds
            hits = self._user_hits.get(subject)
            if hits is None and len(self._user_hits) >= self.max_tracked_users:
                for user, previous in list(self._user_hits.items()):
                    while previous and previous[0] <= cutoff:
                        previous.popleft()
                    if not previous and not self._user_inflight.get(user, 0):
                        del self._user_hits[user]
            saturated = hits is None and len(self._user_hits) >= self.max_tracked_users
            if not saturated:
                if hits is None:
                    hits = deque()
                while hits and hits[0] <= cutoff:
                    hits.popleft()
                if self.per_user_rate_limit is not None and len(hits) >= self.per_user_rate_limit:
                    raise UserLimitExceeded("rate", hits[0] + self.per_user_rate_window_seconds - now)
                inflight = self._user_inflight.get(subject, 0)
                if self.per_user_max_inflight is not None and inflight >= self.per_user_max_inflight:
                    raise UserLimitExceeded("concurrency", 1.0)
                lease = _UserLease(self, subject)
                # An unlimited rate needs no hit history. Its table entry still
                # tracks live leases, without unbounded hits from a busy account.
                if self.per_user_rate_limit is not None:
                    hits.append(now)
                self._user_hits[subject] = hits
                self._user_inflight[subject] = inflight + 1
                return lease
        try:
            METRICS.counter("agent_gateway_user_table_saturated_total", "Per-user tracking table saturation").inc()
        except Exception:
            pass
        return None

    def snapshot_users(self) -> Dict[str, int]:
        with self._user_lock:
            return {"tracked": len(self._user_hits), "inflight": sum(self._user_inflight.values())}

    # -- properties ---------------------------------------------------------
    @property
    def rate_limiter(self) -> RateLimiter:
        return self._rate_limiter

    @property
    def concurrency_guard(self) -> ConcurrencyGuard:
        return self._concurrency_guard

    @property
    def queue(self) -> RequestQueue:
        return self._queue

    # -- admission ----------------------------------------------------------
    @contextmanager
    def admit(self, trace_id: Optional[str] = None, *, subject: Optional[str] = None) -> Iterator[Admission]:
        """Hold a slot for a synchronous caller's block.

        Only this form blocks a worker while queued. The server uses
        :meth:`admit_async` so queued requests occupy no worker thread.
        A full queue consumes the rate-limit token but starts no work.
        """
        started = time.monotonic()
        acquired = False
        lease = None
        try:
            trace_id = trace_id or self._trace_id_factory()
            control = get_execution_control()
            if control is not None:
                control.check()
            if subject is not None:
                lease = self._take_user_lease(subject)
            if not self._rate_limiter.acquire():
                raise RateLimitExceeded(retry_after=self._rate_limiter.window_seconds)
            queued = self._queue.enqueue(trace_id)
            try:
                if control is None:
                    acquired = self._concurrency_guard.acquire(
                        blocking=True, timeout=self._queue.queue_timeout,
                    )
                else:
                    until = queued.enqueued_at + self._queue.queue_timeout
                    while True:
                        control.check()
                        acquired = self._concurrency_guard.acquire(blocking=False)
                        if acquired:
                            break
                        remaining = until - time.monotonic()
                        if remaining <= 0:
                            break
                        acquired = self._concurrency_guard.acquire(
                            blocking=True, timeout=min(0.05, remaining, control.remaining()),
                        )
                        if acquired:
                            break
                if not acquired:
                    raise QueueTimeout(f"Request {trace_id} timed out in queue")
            finally:
                self._queue.release(queued)
            if control is not None:
                control.check()
            admission = Admission(trace_id, (time.monotonic() - queued.enqueued_at) * 1000)
            _record_admission(started, "admitted")
        except BaseException as exc:
            try:
                if acquired:
                    self._concurrency_guard.release()
            finally:
                if lease is not None:
                    lease.release()
            _record_rejection(started, exc)
            raise
        try:
            yield admission
        finally:
            try:
                self._concurrency_guard.release()
            finally:
                if lease is not None:
                    lease.release()

    async def admit_async(self, trace_id: Optional[str] = None, *, subject: Optional[str] = None) -> AdmissionTicket:
        """Wait without occupying a thread, then transfer ownership in a ticket.

        Rate limiting precedes queue capacity, so QueueFull consumes a token.
        """
        started = time.monotonic()
        lease = None
        try:
            trace_id = trace_id or self._trace_id_factory()
            control = get_execution_control()
            if control is not None:
                control.check()
            if subject is not None:
                lease = self._take_user_lease(subject)
            if not self._rate_limiter.acquire():
                raise RateLimitExceeded(retry_after=self._rate_limiter.window_seconds)
            queued = self._queue.enqueue(trace_id)
            acquired = False
            try:
                try:
                    acquired = await self._concurrency_guard.acquire_async(
                        deadline=queued.enqueued_at + self._queue.queue_timeout,
                        control=control,
                    )
                finally:
                    self._queue.release(queued)
                if not acquired:
                    raise QueueTimeout(f"Request {trace_id} timed out in queue")
                if control is not None:
                    control.check()

                def release() -> None:
                    try:
                        self._concurrency_guard.release()
                    finally:
                        if lease is not None:
                            lease.release()

                ticket = AdmissionTicket(
                    trace_id, (time.monotonic() - queued.enqueued_at) * 1000,
                    release=release,
                )
                _record_admission(started, "admitted")
                return ticket
            except BaseException:
                if acquired:
                    self._concurrency_guard.release()
                raise
        except BaseException as exc:
            if lease is not None:
                lease.release()
            _record_rejection(started, exc)
            raise

    # -- synchronous entry --------------------------------------------------
    def run(self, agent: Any, task: str, *, max_steps: int | None = None) -> GatewayResult:
        """Run a task through the gateway synchronously.

        Args:
            agent: A :class:`~agent.ReActAgent` instance (or any object with
                a ``run(task) -> AgentResult`` method).
            task: The task string to pass to the agent.
            max_steps: Optional per-request step override.

        Returns:
            A :class:`GatewayResult` wrapping the agent's output.

        Raises:
            RateLimitExceeded: If the rate limit is hit.
            QueueTimeout: If the request times out in the queue.
        """
        t0 = time.monotonic()
        with self.admit() as admission:
            if max_steps is not None and hasattr(agent, "max_steps"):
                saved = agent.max_steps
                agent.max_steps = max_steps
                try:
                    result = agent.run(task)
                finally:
                    agent.max_steps = saved
            else:
                result = agent.run(task)

            return GatewayResult(
                answer=result.answer,
                success=result.success,
                steps=result.steps,
                tokens=result.tokens,
                stop_reason=result.stop_reason,
                trajectory=result.trajectory,
                trace_id=admission.trace_id,
                queued_ms=admission.queued_ms,
                elapsed_ms=(time.monotonic() - t0) * 1000,
            )

    # -- context manager ----------------------------------------------------
    def __enter__(self) -> "AgentGateway":
        return self

    def __exit__(self, *_: Any) -> None:
        pass
