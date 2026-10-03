"""Distinguish an event-loop stall from slow work running in another thread."""

from __future__ import annotations

import asyncio
import time

import pytest

from agent.loop_monitor import EventLoopLagMonitor
from agent.metrics import MetricsRegistry


@pytest.mark.parametrize("interval", [0, -1, float("nan"), float("inf")])
def test_monitor_requires_a_finite_positive_interval(interval):
    with pytest.raises(ValueError):
        EventLoopLagMonitor(interval)


def test_monitor_start_and_stop_are_idempotent_and_record_a_blocked_loop():
    async def run():
        registry = MetricsRegistry()
        monitor = EventLoopLagMonitor(0.01, registry)
        await monitor.stop()
        await monitor.start()
        task = monitor._task
        await monitor.start()
        assert monitor._task is task
        await asyncio.sleep(0)
        time.sleep(0.2)
        await asyncio.sleep(0.001)
        assert registry.sample("agent_event_loop_lag_last_seconds") >= 0.15
        assert registry.sample("agent_event_loop_lag_seconds") >= 1
        await monitor.stop()
        await monitor.stop()
        assert task.done()
        await monitor.start()
        assert monitor._task is not task
        await monitor.stop()

    asyncio.run(run())
