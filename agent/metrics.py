"""Expose single-process metrics without a prometheus_client dependency.

The deliberately small registry supports only Prometheus text format 0.0.4.
"""

from __future__ import annotations

import math
import re
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, Optional, Sequence, Tuple

DEFAULT_BUCKETS: Tuple[float, ...] = (
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0,
    10.0, 30.0, 60.0, 120.0, 300.0,
)
MAX_SERIES_PER_METRIC = 1000


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _labels(names: Sequence[str], values: Sequence[str]) -> str:
    if not names:
        return ""
    return "{" + ",".join(f'{name}="{_escape(value)}"' for name, value in zip(names, values)) + "}"


class _CounterChild:
    def __init__(self, registry: MetricsRegistry, detached: bool = False) -> None:
        self._registry = registry
        self._detached = detached
        self._value = 0.0

    def inc(self, amount: float = 1.0) -> None:
        if amount < 0:
            raise ValueError("Counter increments must be nonnegative")
        with self._registry._lock:
            if not self._detached:
                self._value += amount


class _GaugeChild(_CounterChild):
    def set(self, value: float) -> None:
        with self._registry._lock:
            if not self._detached:
                self._value = float(value)

    def inc(self, amount: float = 1.0) -> None:
        with self._registry._lock:
            if not self._detached:
                self._value += amount

    def dec(self, amount: float = 1.0) -> None:
        self.inc(-amount)


class _HistogramChild:
    def __init__(self, registry: MetricsRegistry, buckets: Sequence[float], detached: bool = False) -> None:
        self._registry = registry
        self._detached = detached
        self._buckets = buckets
        self._counts = [0] * len(buckets)
        self._count = 0
        self._sum = 0.0

    def observe(self, value: float) -> None:
        with self._registry._lock:
            if self._detached:
                return
            self._count += 1
            self._sum += value
            for index, bound in enumerate(self._buckets):
                if value <= bound:
                    self._counts[index] += 1


class Counter:
    def __init__(self, name: str, help: str, labelnames: Sequence[str], registry: MetricsRegistry) -> None:
        self.name = name
        self.help = help
        self.labelnames = tuple(labelnames)
        self._registry = registry
        self._children: Dict[Tuple[str, ...], Any] = {}

    def _new_child(self, detached: bool = False) -> _CounterChild:
        return _CounterChild(self._registry, detached)

    def labels(self, **labels: str) -> _CounterChild:
        if set(labels) != set(self.labelnames):
            raise ValueError(f"Expected labels {self.labelnames}")
        key = tuple(str(labels[name]) for name in self.labelnames)
        with self._registry._lock:
            if key in self._children:
                return self._children[key]
            if len(self._children) >= MAX_SERIES_PER_METRIC:
                self._registry._dropped += 1
                return self._new_child(detached=True)
            child = self._new_child()
            self._children[key] = child
            return child

    def inc(self, amount: float = 1.0) -> None:
        self.labels().inc(amount)


class Gauge(Counter):
    def _new_child(self, detached: bool = False) -> _GaugeChild:
        return _GaugeChild(self._registry, detached)

    def labels(self, **labels: str) -> _GaugeChild:
        return super().labels(**labels)

    def set(self, value: float) -> None:
        self.labels().set(value)

    def dec(self, amount: float = 1.0) -> None:
        self.labels().dec(amount)


class Histogram(Counter):
    def __init__(self, name: str, help: str, labelnames: Sequence[str], registry: MetricsRegistry,
                 buckets: Sequence[float] = DEFAULT_BUCKETS) -> None:
        bounds = tuple(float(value) for value in buckets)
        if (not bounds or any(not math.isfinite(value) for value in bounds)
                or any(left >= right for left, right in zip(bounds, bounds[1:]))):
            raise ValueError("Histogram buckets must be finite, strictly increasing and non-empty")
        super().__init__(name, help, labelnames, registry)
        self.buckets = bounds

    def _new_child(self, detached: bool = False) -> _HistogramChild:
        return _HistogramChild(self._registry, self.buckets, detached)

    def labels(self, **labels: str) -> _HistogramChild:
        return super().labels(**labels)

    def observe(self, value: float) -> None:
        self.labels().observe(value)

    @contextmanager
    def time(self, **labels: str) -> Iterator[None]:
        child = self.labels(**labels)
        started = time.perf_counter()
        try:
            yield
        finally:
            child.observe(time.perf_counter() - started)


class MetricsRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._metrics: Dict[str, object] = {}
        self._callbacks: Dict[str, Tuple[str, Callable[[], float]]] = {}
        self._dropped = 0

    def _register(self, metric: Any) -> Any:
        self._validate_name(metric.name)
        with self._lock:
            existing = self._metrics.get(metric.name)
            if existing is not None:
                if type(existing) is not type(metric) or existing.labelnames != metric.labelnames:
                    raise ValueError(f"Conflicting metric registration: {metric.name}")
                return existing
            if metric.name in self._callbacks:
                raise ValueError(f"Metric already registered as callback: {metric.name}")
            self._metrics[metric.name] = metric
            return metric

    @staticmethod
    def _validate_name(name: str) -> None:
        if re.fullmatch(r"[a-zA-Z_:][a-zA-Z0-9_:]*", name) is None:
            raise ValueError(f"Invalid metric name: {name}")

    def counter(self, name: str, help: str, labelnames: Sequence[str] = ()) -> Counter:
        return self._register(Counter(name, help, labelnames, self))

    def gauge(self, name: str, help: str, labelnames: Sequence[str] = ()) -> Gauge:
        return self._register(Gauge(name, help, labelnames, self))

    def histogram(self, name: str, help: str, labelnames: Sequence[str] = (),
                  buckets: Sequence[float] = DEFAULT_BUCKETS) -> Histogram:
        return self._register(Histogram(name, help, labelnames, self, buckets))

    def gauge_callback(self, name: str, help: str, fn: Callable[[], float]) -> None:
        self._validate_name(name)
        with self._lock:
            if name in self._metrics:
                raise ValueError(f"Metric already registered: {name}")
            self._callbacks[name] = (help, fn)

    def unregister_callback(self, name: str) -> None:
        with self._lock:
            self._callbacks.pop(name, None)

    def sample(self, name: str, **labels: str) -> Optional[float]:
        with self._lock:
            metric = self._metrics.get(name)
            if metric is None or set(labels) != set(metric.labelnames):
                return None
            child = metric._children.get(tuple(str(labels[key]) for key in metric.labelnames))
            if child is None:
                return None
            return float(child._count if isinstance(metric, Histogram) else child._value)

    def render(self) -> str:
        lines = []
        with self._lock:
            for name, metric in self._metrics.items():
                kind = "histogram" if isinstance(metric, Histogram) else "gauge" if isinstance(metric, Gauge) else "counter"
                lines.extend((f"# HELP {name} {_escape(metric.help)}", f"# TYPE {name} {kind}"))
                for values, child in metric._children.items():
                    suffix = _labels(metric.labelnames, values)
                    if isinstance(metric, Histogram):
                        for bound, count in zip(metric.buckets, child._counts):
                            bucket_labels = _labels((*metric.labelnames, "le"), (*values, str(bound)))
                            lines.append(f"{name}_bucket{bucket_labels} {count}")
                        bucket_labels = _labels((*metric.labelnames, "le"), (*values, "+Inf"))
                        lines.extend((f"{name}_bucket{bucket_labels} {child._count}",
                                      f"{name}_sum{suffix} {child._sum}",
                                      f"{name}_count{suffix} {child._count}"))
                    else:
                        lines.append(f"{name}{suffix} {child._value}")
            callbacks = list(self._callbacks.items())
            dropped = self._dropped
        # Callbacks may acquire component locks or re-enter this registry.
        for name, (help, callback) in callbacks:
            try:
                value = float(callback())
                if math.isfinite(value):
                    lines.extend((f"# HELP {name} {_escape(help)}", f"# TYPE {name} gauge", f"{name} {value}"))
            except Exception:
                continue
        lines.append(f"agent_metrics_dropped_series_total {dropped}")
        return "\n".join(lines) + "\n"


METRICS = MetricsRegistry()
