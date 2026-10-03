"""Measure event-loop stalls independently of request and provider latency."""

from __future__ import annotations

import asyncio
import math
from typing import Optional

from .metrics import METRICS, MetricsRegistry


class EventLoopLagMonitor:
    def __init__(self, interval_seconds: float = 0.5, registry: MetricsRegistry = METRICS) -> None:
        if not math.isfinite(interval_seconds) or interval_seconds <= 0:
            raise ValueError("interval_seconds must be finite and positive")
        self.interval_seconds = interval_seconds
        self._task: Optional[asyncio.Task] = None
        self._histogram = registry.histogram(
            "agent_event_loop_lag_seconds", "Delay beyond the scheduled event-loop wakeup.",
            buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
        )
        self._last = registry.gauge("agent_event_loop_lag_last_seconds", "Most recent event-loop delay.")

    async def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            before = loop.time()
            await asyncio.sleep(self.interval_seconds)
            lag = max(0.0, loop.time() - before - self.interval_seconds)
            self._histogram.observe(lag)
            self._last.set(lag)
