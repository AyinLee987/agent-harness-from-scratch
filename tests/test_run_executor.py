"""Keep executor accounting and cancellation tied to real worker lifetimes."""

from __future__ import annotations

import asyncio
import threading
from contextvars import ContextVar

import pytest

from agent.async_utils import current_executor, run_in_thread, use_executor
from agent.metrics import MetricsRegistry
from agent.run_executor import RunExecutor


def test_executor_accounts_for_running_queued_cancelled_and_failed_work():
    registry = MetricsRegistry()
    started = threading.Event()
    allowed = threading.Event()
    pool = RunExecutor(1, name="run", registry=registry)

    def block():
        started.set()
        assert allowed.wait(3)

    try:
        first = pool.submit(block)
        assert started.wait(2)
        second = pool.submit(lambda: None)
        assert pool.active == 1
        assert pool.queued == 1
        assert "agent_executor_run_active_threads 1.0" in registry.render()
        assert second.cancel()
        assert pool.queued == 0
        allowed.set()
        first.result(timeout=2)

        def fail():
            raise ValueError("fixture failure")

        with pytest.raises(ValueError, match="fixture failure"):
            pool.submit(fail).result(timeout=2)
        assert pool.active == pool.queued == 0
        assert pool.max_workers == 1
    finally:
        allowed.set()
        pool.shutdown()
    pool.shutdown()
    with pytest.raises(RuntimeError):
        pool.submit(lambda: None)
    assert pool.active == pool.queued == 0
    assert "agent_executor_run_active_threads" not in registry.render()


def test_shutdown_cancels_pending_work_without_leaking_queue_count():
    started = threading.Event()
    allowed = threading.Event()
    pool = RunExecutor(1, name="run", registry=MetricsRegistry())

    def block():
        started.set()
        assert allowed.wait(3)

    try:
        first = pool.submit(block)
        assert started.wait(2)
        pending = pool.submit(lambda: None)
        pool.shutdown(wait=False, cancel_futures=True)
        assert pending.cancelled()
        assert pool.queued == 0
        allowed.set()
        first.result(timeout=2)
    finally:
        allowed.set()
        pool.shutdown()
    assert pool.active == 0


def test_executor_can_be_the_event_loop_default():
    async def check():
        pool = RunExecutor(1, name="io", registry=MetricsRegistry())
        asyncio.get_running_loop().set_default_executor(pool)
        assert (await asyncio.to_thread(lambda: threading.current_thread().name)).startswith("io")

    asyncio.run(check())


def test_selected_executor_copies_context_and_does_not_deadlock_nested_submission():
    value = ContextVar("executor_test", default="missing")
    with RunExecutor(1, name="run", registry=MetricsRegistry()) as pool:
        async def check():
            value.set("request")

            def outer():
                assert threading.current_thread().name.startswith("run")
                assert value.get() == "request"
                assert current_executor() is None

                async def nested():
                    return await run_in_thread(lambda: (value.get(), threading.current_thread().name))

                return asyncio.run(asyncio.wait_for(nested(), 2))

            with use_executor(pool):
                result, name = await run_in_thread(outer)
                assert current_executor() is pool
            assert current_executor() is None
            assert result == "request"
            assert not name.startswith("run")

        asyncio.run(check())


def test_selected_executor_drains_worker_after_repeated_cancellation():
    started = threading.Event()
    allowed = threading.Event()
    finished = threading.Event()
    with RunExecutor(1, name="run", registry=MetricsRegistry()) as pool:
        def block():
            started.set()
            assert allowed.wait(3)
            finished.set()

        async def check():
            with use_executor(pool):
                task = asyncio.create_task(run_in_thread(block))
            assert await asyncio.to_thread(started.wait, 2)
            for _ in range(2):
                task.cancel()
                await asyncio.sleep(0.01)
                assert not task.done()
                assert pool.active == 1
            allowed.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert finished.is_set()
            assert pool.active == pool.queued == 0

        try:
            asyncio.run(check())
        finally:
            allowed.set()


@pytest.mark.parametrize("workers", [0, -1, True, 1.5])
def test_executor_rejects_invalid_worker_counts(workers):
    with pytest.raises(ValueError, match="max_workers"):
        RunExecutor(workers, name="run", registry=MetricsRegistry())


def test_run_pool_preserves_auth_steering_and_execution_control_context():
    from types import SimpleNamespace

    from agent.auth import current_user
    from agent.execution_control import ExecutionControl, get_execution_control, use_execution_control
    from agent.state.steering import InMemorySteeringStore, Steering, get_steering, use_steering

    user = SimpleNamespace(user_id="fixture-user")
    control = ExecutionControl(None, threading.Event())
    steering = Steering(InMemorySteeringStore(), "fixture-run")

    def inspect():
        assert current_user.get() is user
        assert get_execution_control() is control
        assert get_steering() is steering
        assert current_executor() is None

    with RunExecutor(1, name="run", registry=MetricsRegistry()) as pool:
        async def check():
            token = current_user.set(user)
            try:
                with use_steering(steering), use_execution_control(control), use_executor(pool):
                    await run_in_thread(inspect)
            finally:
                current_user.reset(token)

        asyncio.run(check())
