"""Turn loss of an HTTP caller into cancellation of its owned agent execution.

One receive pump preserves request-body backpressure while also observing a
disconnect during quiet model or tool calls, including ASGI 2.4 responses.
Detached Jobs keep their separate lifetime and explicit cancellation API.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Optional

from anyio import CancelScope
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from agent.execution_control import ExecutionCancelled, ExecutionControl, use_execution_control
from agent.observability import get_logger, log_event

logger = get_logger(__name__)


async def _drain(task: asyncio.Task) -> None:
    """Keep cleanup owned through repeated asyncio and AnyIO cancellation."""
    with CancelScope(shield=True):
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
    if not task.cancelled():
        task.exception()


class RequestCancellationMiddleware:
    """Bind cancellation to foreground agent requests, not durable background work."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = scope.get("path", "")
        method = scope.get("method", "")
        parts = path.strip("/").split("/")
        reflects_feedback = (
            method == "POST" and len(parts) == 5
            and parts[:3] == ["api", "experience", "feedback"] and parts[4] == "reflect"
        )
        owned = (
            (method == "POST" and path == "/api/run")
            or (method in {"GET", "POST"} and path == "/api/stream")
            or (method == "POST" and len(parts) == 4
                and parts[:2] == ["api", "runs"] and parts[3] == "resume")
            or reflects_feedback
        )
        if scope["type"] != "http" or not owned:
            await self.app(scope, receive, send)
            return

        control = ExecutionControl(None, threading.Event())
        messages: asyncio.Queue[Message] = asyncio.Queue(maxsize=1)
        disconnected = False
        response_complete = False
        receive_error: Optional[BaseException] = None
        worker: Optional[asyncio.Task] = None

        def cancel(reason: str) -> None:
            if control.cancel_event.is_set():
                return
            # Signal synchronous workers before their asyncio awaiters drain.
            control.cancel_event.set()
            try:
                log_event(logger, logging.INFO, "http.execution.cancelled", reason=reason)
            except Exception:
                pass
            if worker is not None and not worker.done():
                worker.cancel()

        async def read_messages() -> None:
            nonlocal disconnected, receive_error
            try:
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        if not response_complete:
                            disconnected = True
                            cancel("client_disconnected")
                        return
                    # Forward multipart stream bodies with backpressure, but discard
                    # unused GET/resume/reflection chunks so they cannot hide disconnects.
                    reads_body = path == "/api/run" or (method == "POST" and path == "/api/stream")
                    if reads_body or message["type"] != "http.request":
                        await messages.put(message)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                receive_error = exc
                cancel("receive_failed")

        async def owned_receive() -> Message:
            if disconnected:
                return {"type": "http.disconnect"}
            return await messages.get()

        async def owned_send(message: Message) -> None:
            nonlocal disconnected, response_complete
            try:
                await send(message)
            except OSError:
                disconnected = True
                cancel("send_failed")
                raise
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                response_complete = True

        with use_execution_control(control):
            worker = asyncio.create_task(self.app(scope, owned_receive, owned_send))
            reader = asyncio.create_task(read_messages())
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError:
                externally_cancelled = bool(asyncio.current_task().cancelling())
                cancel("request_task_cancelled")
                await _drain(worker)
                if receive_error is not None:
                    raise receive_error
                if externally_cancelled or not disconnected:
                    raise
            except ExecutionCancelled:
                if not disconnected:
                    raise
            finally:
                reader.cancel()
                await _drain(reader)
