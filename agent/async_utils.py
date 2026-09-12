"""Keep a blocking call owned until its worker really exits after cancellation."""

from __future__ import annotations

import asyncio
from typing import Any, Callable

from anyio import CancelScope

from .execution_control import get_execution_control


async def run_in_thread(function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Offload work without detaching it from the caller's resource lifetime.

    Cancelling an asyncio waiter cannot stop its underlying Python thread.
    Drain that thread before unwinding admission or runtime cleanup, then
    propagate cancellation. This bounds concurrent work honestly; a tool
    needing a hard deadline must still run through the isolated JobRunner.
    """
    worker = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        control = get_execution_control()
        if control is not None:
            control.cancel_event.set()
        # Starlette disconnects cancel an AnyIO scope, which otherwise
        # cancels each new await immediately. Shield that scope while also
        # tolerating repeated explicit asyncio.Task.cancel() requests.
        with CancelScope(shield=True):
            while not worker.done():
                try:
                    await asyncio.shield(worker)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
        if not worker.cancelled():
            worker.exception()
        raise
