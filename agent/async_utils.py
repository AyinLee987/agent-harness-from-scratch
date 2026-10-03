"""Keep a blocking call owned until its worker really exits after cancellation."""

from __future__ import annotations

import asyncio
import contextvars
from concurrent.futures import Executor
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional

from anyio import CancelScope

from .execution_control import get_execution_control

_executor: contextvars.ContextVar[Optional[Executor]] = contextvars.ContextVar(
    "run_executor", default=None,
)


@contextmanager
def use_executor(executor: Optional[Executor]) -> Iterator[None]:
    """Let run effects inherit a pool without passing it through every call."""
    token = _executor.set(executor)
    try:
        yield
    finally:
        _executor.reset(token)


def current_executor() -> Optional[Executor]:
    return _executor.get()


async def run_in_thread(function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Offload work without detaching it from the caller's resource lifetime.

    Cancelling an asyncio waiter cannot stop its underlying Python thread.
    Drain that thread before unwinding admission or runtime cleanup, then
    propagate cancellation. This bounds concurrent work honestly; a tool
    needing a hard deadline must still run through the isolated JobRunner.
    Executor selection travels in context so tools and context management
    inherit the run pool without a parameter on every effect call.
    """
    executor = current_executor()
    if executor is None:
        worker = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    else:
        context = contextvars.copy_context()

        def call() -> Any:
            # Nested event loops must not submit back into their occupied run pool.
            _executor.set(None)
            return function(*args, **kwargs)

        worker = asyncio.ensure_future(
            asyncio.get_running_loop().run_in_executor(executor, context.run, call)
        )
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
