"""Keep an explicit tool deadline from becoming an abandoned Python thread.

The compatibility policy runs in process. A hard deadline requires a separate
OS process and an explicit declaration that the tool's state is process safe;
copying an arbitrary closure would silently discard its in-memory writes.
"""

from __future__ import annotations

import logging
import math
import threading
import time
import uuid
from typing import Any, Callable, Dict, Optional, Protocol, Sequence

import cloudpickle

from .errors import ControlSignal, FatalToolError
from .execution_control import DeadlineExceeded, ExecutionCancelled, get_execution_control, use_execution_control
from .jobs.process import IsolatedToolExecution
from .jobs.runner import JobCancelled
from .observability import get_logger, log_event
from .state.context import ExecutionContext
from .tools import ToolRegistry

logger = get_logger(__name__)

TOOL_CANCELLATION_EVENT_KEY = "__tool_cancellation_event__"
TOOL_DEADLINE_KEY = "__tool_deadline__"
TOOL_EXECUTION_EVENTS_KEY = "__tool_execution_events__"


class ToolExecution(Protocol):
    """Execute one validated invocation within the configured resource policy."""

    def execute(
        self, registry: ToolRegistry, ctx: ExecutionContext,
        name: str, arguments: Dict[str, Any],
    ) -> str: ...


class InProcessToolExecution:
    """Preserve local tool state when no hard execution deadline is requested."""

    def execute(
        self, registry: ToolRegistry, ctx: ExecutionContext,
        name: str, arguments: Dict[str, Any],
    ) -> str:
        return registry.dispatch(name, arguments)


class BoundedToolExecution:
    """Keep shared adapters local and isolate only explicitly process-safe tools.

    A bounded adapter must enforce its own I/O deadline and cancellation.
    This declaration never makes arbitrary Python code safe to kill.
    """

    def __init__(
        self, timeout_seconds: float, process_safe_tools: Sequence[str] = (),
        bounded_tools: Sequence[str] = (), *, strict: bool = True,
        max_result_bytes: int = 1_000_000,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.process = ProcessToolExecution(
            timeout_seconds, process_safe_tools,
            max_result_bytes=max_result_bytes, on_event=on_event,
        )
        if isinstance(bounded_tools, str) or not all(
            isinstance(name, str) and name for name in bounded_tools
        ):
            raise ValueError("bounded_tools must contain non-empty tool names.")
        self.bounded_tools = frozenset(bounded_tools)
        if self.bounded_tools & self.process.process_safe_tools:
            raise ValueError("A tool cannot have both process-safe and bounded-adapter execution.")
        self.strict = strict

    def validate_registry(self, registry: ToolRegistry) -> None:
        unknown = set(registry.names()) - self.bounded_tools - self.process.process_safe_tools
        if self.strict and unknown:
            raise ValueError("Tools have no bounded execution policy: " + ", ".join(sorted(unknown)))

    def has_pending_cleanup(self) -> bool:
        return self.process.has_pending_cleanup()

    def cleanup_pending(self, reap_timeout_seconds: float = 0.1) -> bool:
        return self.process.cleanup_pending(reap_timeout_seconds)

    def execute(
        self, registry: ToolRegistry, ctx: ExecutionContext,
        name: str, arguments: Dict[str, Any],
    ) -> str:
        control = ctx.state.get("__execution_control__") or get_execution_control()
        with use_execution_control(control):
            if control is not None:
                control.check()
            if name in self.process.process_safe_tools:
                result = self.process.execute(registry, ctx, name, arguments)
            elif name in self.bounded_tools or not self.strict:
                result = registry.dispatch(name, arguments)
            else:
                raise FatalToolError(
                    f"Tool '{name}' has no bounded execution policy; it was not executed."
                )
            if control is not None:
                control.check()
            return result


class ProcessToolExecution:
    """Stop noncooperative tools and descendants before returning to the caller.

    ``process_safe_tools`` is an application declaration, not a serialization
    heuristic: named tools must be pure or persist effects in external storage.
    Parent-memory writes are not merged back. Observers run only in the parent,
    so a trace recorder or its locks never enters the serialized payload.

    Timeout includes process startup. A small part of it is reserved for hard
    termination; an OS scheduling delay can still extend process reaping.
    """

    def __init__(
        self,
        timeout_seconds: float,
        process_safe_tools: Sequence[str],
        *,
        max_result_bytes: int = 1_000_000,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        if isinstance(timeout_seconds, bool) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive.")
        if isinstance(process_safe_tools, str) or not all(
            isinstance(name, str) and name for name in process_safe_tools
        ):
            raise ValueError("process_safe_tools must contain non-empty tool names.")
        if isinstance(max_result_bytes, bool) or not isinstance(max_result_bytes, int) or max_result_bytes < 1:
            raise ValueError("max_result_bytes must be a positive integer.")
        self.timeout_seconds = float(timeout_seconds)
        self.process_safe_tools = frozenset(process_safe_tools)
        self.max_result_bytes = max_result_bytes
        self.on_event = on_event
        self._pending_cleanup: Dict[str, IsolatedToolExecution] = {}
        self._cleanup_lock = threading.Lock()
        self._reap_lock = threading.Lock()

    def has_pending_cleanup(self) -> bool:
        with self._cleanup_lock:
            return bool(self._pending_cleanup)

    def cleanup_pending(self, reap_timeout_seconds: float = 0.1) -> bool:
        """Retry owned process cleanup; failure must continue occupying capacity."""

        if not self._reap_lock.acquire(blocking=False):
            return False
        deadline = time.monotonic() + max(0.0, reap_timeout_seconds)
        try:
            with self._cleanup_lock:
                pending = list(self._pending_cleanup.items())
            for invocation_id, invocation in pending:
                try:
                    invocation.close(grace_seconds=0, reap_timeout_seconds=max(0, deadline - time.monotonic()))
                except Exception:
                    continue
                with self._cleanup_lock:
                    self._pending_cleanup.pop(invocation_id, None)
            return not self.has_pending_cleanup()
        finally:
            self._reap_lock.release()

    def _emit(self, ctx: ExecutionContext, event: Dict[str, Any]) -> None:
        # Observability is best effort; failure must not bypass termination.
        try:
            ctx.state.setdefault(TOOL_EXECUTION_EVENTS_KEY, []).append(dict(event))
            if self.on_event is not None:
                self.on_event(dict(event))
        except Exception:
            pass
        try:
            log_event(logger, logging.INFO, event["event"], **{
                key: value for key, value in event.items() if key != "event"
            })
        except Exception:
            pass

    def execute(
        self, registry: ToolRegistry, ctx: ExecutionContext,
        name: str, arguments: Dict[str, Any],
    ) -> str:
        started = time.monotonic()
        deadline = started + self.timeout_seconds
        control = ctx.state.get("__execution_control__") or get_execution_control()
        if control is not None:
            deadline = min(deadline, started + control.remaining())
        run_deadline = ctx.state.get(TOOL_DEADLINE_KEY)
        if run_deadline is not None:
            if isinstance(run_deadline, bool) or not isinstance(run_deadline, (int, float)) or not math.isfinite(run_deadline):
                raise FatalToolError("Tool deadline must be a finite monotonic timestamp.")
            deadline = min(deadline, run_deadline)
        cancellation = ctx.state.get(TOOL_CANCELLATION_EVENT_KEY)

        def cancelled() -> bool:
            if control is not None:
                try:
                    control.check()
                except ExecutionCancelled:
                    return True
            return cancellation is not None and cancellation.is_set()

        if cancelled():
            raise JobCancelled(ctx.run_id)
        if time.monotonic() >= deadline:
            ctx.state["__tool_timed_out__"] = True
            raise FatalToolError(f"Tool '{name}' deadline expired before execution.")
        if name not in self.process_safe_tools:
            raise FatalToolError(
                f"Tool '{name}' has a hard deadline but is not declared process safe. "
                "Register it in process_safe_tools only if its effects do not depend on parent memory."
            )
        tool = registry.get(name)
        if tool is None:
            raise KeyError(name)
        tool.validate_arguments(arguments)
        try:
            payload = cloudpickle.dumps((tool, dict(arguments)))
        except Exception as exc:
            raise FatalToolError(
                f"Tool '{name}' cannot be serialized for isolated execution ({type(exc).__name__}); "
                "it was not executed."
            ) from exc

        invocation: Optional[IsolatedToolExecution] = None
        invocation_id = uuid.uuid4().hex[:8]
        pid: Optional[int] = None
        outcome = "failed"
        ready = False
        # Reserve time to kill and reap, rather than starting cleanup at the
        # advertised deadline and routinely overshooting it by a grace period.
        reap_reserve = min(0.1, max(0.0, deadline - started) / 10)
        stop_at = deadline - reap_reserve

        def emit(event: str, **data: Any) -> None:
            self._emit(ctx, {
                "event": event, "tool_name": name, "invocation_id": invocation_id,
                "pid": pid, "elapsed_seconds": round(time.monotonic() - started, 6),
                **data,
            })

        try:
            if cancelled():
                outcome = "cancelled"
                raise JobCancelled(ctx.run_id)
            if time.monotonic() >= stop_at:
                outcome = "timed_out"
                ctx.state["__tool_timed_out__"] = True
                raise FatalToolError(f"Tool '{name}' deadline expired during setup.")
            invocation = IsolatedToolExecution(
                payload, invocation_id, self.max_result_bytes, preserve_exceptions=True,
            )
            pid = invocation.process.pid
            emit("tool.process.spawned")
            while True:
                if cancelled():
                    outcome = "cancelled"
                    raise JobCancelled(ctx.run_id)
                remaining = stop_at - time.monotonic()
                if remaining <= 0:
                    outcome = "timed_out"
                    ctx.state["__tool_timed_out__"] = True
                    raise FatalToolError(
                        f"Tool '{name}' exceeded its deadline ({self.timeout_seconds:g}s); "
                        "the isolated process was terminated."
                    )
                if not invocation.connection.poll(min(0.02, remaining)):
                    if not invocation.process.is_alive():
                        raise FatalToolError(f"Tool '{name}' process exited without a result.")
                    continue
                try:
                    kind, value = invocation.connection.recv()
                except EOFError as exc:
                    raise FatalToolError(f"Tool '{name}' process closed without a result.") from exc
                if kind == "ready":
                    ready = True
                    emit("tool.process.started")
                elif kind == "heartbeat":
                    emit("tool.process.heartbeat", progress=value)
                elif kind == "result":
                    outcome = "completed"
                    return value
                elif kind == "exception":
                    error_class, error_args, error_state = cloudpickle.loads(value)
                    if not issubclass(error_class, Exception):
                        raise FatalToolError(f"Tool '{name}' process raised {error_class.__name__}.")
                    error = BaseException.__new__(error_class)
                    BaseException.__init__(error, *error_args)
                    error.__dict__.update(error_state)
                    if isinstance(error, ControlSignal):
                        outcome = "cancelled" if isinstance(error, JobCancelled) else "signalled"
                    raise error
                else:
                    raise FatalToolError(f"Tool '{name}' process failed: {value}")
        except DeadlineExceeded:
            outcome = "timed_out"
            ctx.state["__tool_timed_out__"] = True
            raise
        finally:
            if invocation is not None:
                try:
                    invocation.close(
                        grace_seconds=0,
                        reap_timeout_seconds=max(0.02, deadline - time.monotonic()),
                    )
                except Exception as exc:
                    with self._cleanup_lock:
                        self._pending_cleanup[invocation_id] = invocation
                    emit("tool.process.cleanup_failed", outcome=outcome)
                    raise FatalToolError(f"Tool '{name}' process cleanup failed.") from exc
                emit("tool.process.completed", outcome=outcome, ready=ready, reaped=True)
