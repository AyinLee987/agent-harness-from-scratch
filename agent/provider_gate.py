"""Protect a provider account across runs in one process.

Token buckets allow bursts of one minute's capacity, not rolling-minute
ceilings. Divide account quotas across tiers and processes sharing them.
Phase 3 can replace this process-local implementation behind the same methods.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, Optional, Tuple

from .execution_control import get_execution_control
from .metrics import METRICS, MetricsRegistry
from .observability import get_logger, log_event
from .retry import TransientLLMError

logger = get_logger(__name__)


@dataclass(frozen=True)
class ProviderLimits:
    rpm: Optional[int] = None
    tpm: Optional[int] = None
    max_inflight: Optional[int] = None
    max_wait_seconds: float = 30.0
    breaker_failures: int = 5
    breaker_open_seconds: float = 30.0
    max_retry_after_seconds: float = 60.0
    default_output_tokens: int = 1024

    def __post_init__(self) -> None:
        for name in ("rpm", "tpm", "max_inflight", "default_output_tokens", "breaker_failures"):
            value = getattr(self, name)
            if value is None and name in ("rpm", "tpm", "max_inflight"):
                continue
            minimum = 0 if name == "breaker_failures" else 1
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}.")
        for name in ("max_wait_seconds", "breaker_open_seconds", "max_retry_after_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")


class BreakerState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"


class PermitOutcome(str, Enum):
    SUCCESS = "success"
    PROVIDER_FAILURE = "provider_failure"
    THROTTLED = "throttled"
    REJECTED = "rejected"
    CANCELLED = "cancelled"


class ProviderThrottled(TransientLLMError):
    def __init__(self, reason: str, retry_after: float) -> None:
        self.reason = reason
        self.retry_after = retry_after
        self.dispatched = False
        super().__init__(f"Provider capacity unavailable ({reason}); retry after {retry_after:.3f}s.")


class ProviderUnavailable(TransientLLMError):
    def __init__(self, retry_after: float) -> None:
        self.retry_after = retry_after
        self.dispatched = False
        super().__init__(f"Provider circuit is open; retry after {retry_after:.3f}s.")


def rough_tokens(messages: Any, tools: Any = None, output_tokens: int = 0) -> int:
    estimate = len(json.dumps(messages, ensure_ascii=False, default=str)) // 3
    if tools is not None:
        estimate += len(json.dumps(tools, ensure_ascii=False, default=str)) // 3
    return max(1, estimate + output_tokens)


class Permit:
    """Settle a single admission once, including work cancelled before dispatch."""

    def __init__(self, gate: ProviderGate, estimate: int) -> None:
        self._gate = gate
        self.estimate = estimate
        self._lock = threading.Lock()
        self._done = False
        self.dispatched = False

    def mark_dispatched(self) -> None:
        with self._lock:
            if not self._done:
                self.dispatched = True

    def complete(self, outcome: PermitOutcome, *, usage_tokens: Optional[int] = None) -> None:
        transition = None
        with self._lock:
            duplicate = self._done
            if not duplicate:
                with self._gate._lock:
                    gate = self._gate
                    gate._refill(gate._clock())
                    if not self.dispatched:
                        adjustment = self.estimate
                    else:
                        adjustment = self.estimate - usage_tokens if usage_tokens is not None else 0
                    if gate.limits.tpm is not None:
                        gate._tokens = min(gate.limits.tpm, gate._tokens + adjustment)
                    if self.dispatched:
                        transition = gate._on_outcome(outcome)
                    gate._inflight -= 1
                    self._done = True
        if duplicate:
            log_event(logger, logging.DEBUG, "provider.permit.completed_twice")
        if transition is not None:
            self._gate._record_transition(transition)


class ProviderGate:
    def __init__(self, name: str, limits: ProviderLimits, *,
                 clock: Callable[[], float] = time.monotonic,
                 registry: MetricsRegistry = METRICS) -> None:
        self.name = name
        self.limits = limits
        self._clock = clock
        self._registry = registry
        self._lock = threading.Lock()
        self._updated = clock()
        self._requests = float(limits.rpm or 0)
        self._tokens = float(limits.tpm or 0)
        self._inflight = 0
        self._cooldown_until = 0.0
        self.state = BreakerState.CLOSED
        self.failures = 0
        self.opened_until = 0.0
        try:
            registry.gauge_callback(f"agent_provider_{name}_inflight", "Provider requests in flight",
                                    lambda: self.snapshot()["inflight"])
            registry.gauge_callback(f"agent_provider_{name}_breaker_open", "Provider breaker open",
                                    lambda: int(self.snapshot()["state"] == BreakerState.OPEN.value))
        except Exception:
            pass

    def _refill(self, now: float) -> None:
        elapsed = max(0.0, now - self._updated)
        self._updated = max(now, self._updated)
        if self.limits.rpm is not None:
            self._requests = min(self.limits.rpm, self._requests + elapsed * self.limits.rpm / 60)
        if self.limits.tpm is not None:
            self._tokens = min(self.limits.tpm, self._tokens + elapsed * self.limits.tpm / 60)

    def _try_admit(self, estimate: int, now: float,
                   deadline: Optional[float]) -> Tuple[Optional[Permit], float, str]:
        transition = None
        try:
            with self._lock:
                if deadline is not None and now >= deadline:
                    raise ProviderThrottled("cooldown" if now < self._cooldown_until else "rpm", 0)
                if self.state is BreakerState.OPEN:
                    if now < self.opened_until:
                        raise ProviderUnavailable(self.opened_until - now)
                    self.state = BreakerState.CLOSED
                    self.failures = 0
                    transition = self.state
                self._refill(now)
                if now < self._cooldown_until:
                    return None, self._cooldown_until - now, "cooldown"
                if self.limits.rpm is not None and self._requests < 1:
                    return None, (1 - self._requests) * 60 / self.limits.rpm, "rpm"
                if self.limits.tpm is not None and self._tokens < min(estimate, self.limits.tpm):
                    return None, (min(estimate, self.limits.tpm) - self._tokens) * 60 / self.limits.tpm, "tpm"
                if self.limits.max_inflight is not None and self._inflight >= self.limits.max_inflight:
                    return None, 0.05, "inflight"
                permit = Permit(self, estimate)
                if self.limits.rpm is not None:
                    self._requests -= 1
                if self.limits.tpm is not None:
                    self._tokens -= estimate
                self._inflight += 1
                return permit, 0.0, ""
        finally:
            if transition is not None:
                self._record_transition(transition)

    def acquire(self, estimate: int, *, deadline: Optional[float] = None) -> Permit:
        started = self._clock()
        give_up_at = min(started + self.limits.max_wait_seconds, deadline if deadline is not None else math.inf)
        control = get_execution_control()
        try:
            while True:
                if control is not None:
                    control.check()
                now = self._clock()
                permit, wait, reason = self._try_admit(estimate, now, give_up_at)
                if permit is not None:
                    return permit
                if now + wait > give_up_at:
                    raise ProviderThrottled(reason, wait)
                interval = min(wait, 0.25, give_up_at - now)
                if control is not None:
                    control.wait(interval)
                else:
                    time.sleep(interval)
        except ProviderThrottled as exc:
            self._record_throttle(exc.reason)
            raise
        finally:
            self._record_wait(started)

    async def acquire_async(self, estimate: int, *, deadline: Optional[float] = None) -> Permit:
        started = self._clock()
        give_up_at = min(started + self.limits.max_wait_seconds, deadline if deadline is not None else math.inf)
        control = get_execution_control()
        try:
            while True:
                if control is not None:
                    control.check()
                now = self._clock()
                permit, wait, reason = self._try_admit(estimate, now, give_up_at)
                if permit is not None:
                    return permit
                if now + wait > give_up_at:
                    raise ProviderThrottled(reason, wait)
                await asyncio.sleep(min(wait, 0.25, give_up_at - now))
        except ProviderThrottled as exc:
            self._record_throttle(exc.reason)
            raise
        finally:
            self._record_wait(started)

    def note_retry_after(self, seconds: float) -> None:
        if not math.isfinite(seconds) or seconds <= 0:
            return
        with self._lock:
            self._cooldown_until = max(self._cooldown_until,
                                       self._clock() + min(seconds, self.limits.max_retry_after_seconds))

    def _on_outcome(self, outcome: PermitOutcome) -> Optional[BreakerState]:
        if not self.limits.breaker_failures:
            return None
        if outcome is PermitOutcome.SUCCESS:
            self.failures = 0
        elif outcome is PermitOutcome.PROVIDER_FAILURE:
            self.failures += 1
            if self.failures >= self.limits.breaker_failures and self.state is BreakerState.CLOSED:
                self.state = BreakerState.OPEN
                self.opened_until = self._clock() + self.limits.breaker_open_seconds
                return self.state
        return None

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            now = self._clock()
            self._refill(now)
            return {"name": self.name, "state": self.state.value, "failures": self.failures,
                    "inflight": self._inflight,
                    "cooldown_remaining": round(max(0.0, self._cooldown_until - now), 3),
                    "open_remaining": round(max(0.0, self.opened_until - now), 3),
                    "requests_available": round(self._requests, 3) if self.limits.rpm is not None else None,
                    "tokens_available": round(self._tokens, 3) if self.limits.tpm is not None else None}

    def _record_transition(self, state: BreakerState) -> None:
        try:
            self._registry.counter("agent_provider_breaker_transitions_total", "Provider breaker transitions",
                                   ("tier", "to")).labels(tier=self.name, to=state.value).inc()
        except Exception:
            pass

    def _record_throttle(self, reason: str) -> None:
        try:
            self._registry.counter("agent_provider_throttled_total", "Provider admission rejections",
                                   ("tier", "reason")).labels(tier=self.name, reason=reason).inc()
        except Exception:
            pass

    def _record_wait(self, started: float) -> None:
        try:
            self._registry.histogram("agent_provider_wait_seconds", "Provider admission wait", ("tier",)
                                     ).labels(tier=self.name).observe(max(0.0, self._clock() - started))
        except Exception:
            pass
