"""Keep stream resources alive until the response finishes, including early failures."""

from __future__ import annotations

import asyncio
import threading
from contextlib import ExitStack
from typing import Any, AsyncIterator, Awaitable, Callable, Optional

from starlette.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from agent.async_utils import run_in_thread
from agent.trigger.gateway import AdmissionTicket


class StreamLifetime:
    """Own admission and cleanup across route setup and deferred ASGI iteration."""

    def __init__(self) -> None:
        self._stack = ExitStack()
        self._lock = threading.Lock()
        self._closed = False
        self._close_task: Optional[asyncio.Task] = None

    def _acquire(self, factory: Callable[[], Any]) -> None:
        context = factory()
        context.__enter__()
        with self._lock:
            if not self._closed:
                self._stack.push(context)
                return
        # Cancelling to_thread does not stop a queued semaphore acquisition.
        # A late acquisition must release itself even if its awaiter is gone.
        context.__exit__(None, None, None)

    async def acquire(self, factory: Callable[[], Any]) -> None:
        try:
            await run_in_thread(self._acquire, factory)
        except BaseException:
            # No runtime has been constructed yet; only semaphore cleanup.
            self.close()
            raise

    async def acquire_ticket(
        self, admit: Callable[[], Awaitable[Optional[AdmissionTicket]]],
    ) -> None:
        try:
            ticket = await admit()
        except BaseException:
            await self.aclose()
            raise
        if ticket is None:
            return
        # No await separates receipt from ownership: cancellation cannot lose a slot.
        with self._lock:
            if not self._closed:
                self._stack.push(ticket)
                return
        ticket.release()

    def add_cleanup(self, callback: Callable[[], Any]) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("Stream lifetime is already closed.")
            self._stack.callback(callback)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            stack = self._stack.pop_all()
        # ExitStack runs admission cleanup even when runtime cleanup raises.
        stack.close()

    async def aclose(self) -> None:
        if self._close_task is None:
            self._close_task = asyncio.create_task(asyncio.to_thread(self.close))
        # The cleanup worker must survive cancellation of the response task.
        await asyncio.shield(self._close_task)


class _OwnedIterator:
    def __init__(self, content: AsyncIterator[Any], lifetime: StreamLifetime) -> None:
        self._content = content
        self._lifetime = lifetime

    def __aiter__(self) -> "_OwnedIterator":
        return self

    async def __anext__(self) -> Any:
        try:
            return await self._content.__anext__()
        except BaseException:
            await self._lifetime.aclose()
            raise

    async def aclose(self) -> None:
        try:
            await self._content.aclose()
        finally:
            # An async generator closed before its first iteration never
            # enters its own finally; the owner still has to release the slot.
            await self._lifetime.aclose()


class OwnedStreamingResponse(StreamingResponse):
    """Release resources even if ASGI fails before starting the body iterator."""

    def __init__(self, content: AsyncIterator[Any], lifetime: StreamLifetime, **kwargs: Any) -> None:
        self._lifetime = lifetime
        super().__init__(_OwnedIterator(content, lifetime), **kwargs)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self.body_iterator.aclose()
