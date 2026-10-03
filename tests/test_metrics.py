"""Keep metrics bounded and safe to render while application threads update them."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from agent import metrics
from agent.metrics import MetricsRegistry


def test_counter_and_gauge_values_and_label_coercion():
    registry = MetricsRegistry()
    counter = registry.counter("requests", "Requests", ("status",))
    counter.labels(status=200).inc(2)
    assert registry.sample("requests", status="200") == 2
    assert registry.sample("requests", status="404") is None
    with pytest.raises(ValueError):
        counter.labels(status="200").inc(-1)
    with pytest.raises(ValueError):
        counter.inc()
    with pytest.raises(ValueError):
        counter.labels(other="200")
    with pytest.raises(ValueError):
        counter.labels(status="200", extra="x")
    gauge = registry.gauge("active", "Active")
    gauge.set(4)
    gauge.inc(2)
    gauge.dec(3)
    assert registry.sample("active") == 3
    gauge.inc(-5)
    assert registry.sample("active") == -2


def test_histogram_render_has_cumulative_buckets_sum_count_and_escaped_labels():
    registry = MetricsRegistry()
    histogram = registry.histogram("latency", "Elapsed seconds", ("route",), buckets=(0.5, 1))
    for value in (0.25, 0.75, 2):
        histogram.labels(route='a\\b"c\nd').observe(value)
    assert registry.sample("latency", route='a\\b"c\nd') == 3
    assert registry.render() == (
        '# HELP latency Elapsed seconds\n# TYPE latency histogram\n'
        'latency_bucket{route="a\\\\b\\"c\\nd",le="0.5"} 1\n'
        'latency_bucket{route="a\\\\b\\"c\\nd",le="1.0"} 2\n'
        'latency_bucket{route="a\\\\b\\"c\\nd",le="+Inf"} 3\n'
        'latency_sum{route="a\\\\b\\"c\\nd"} 3.0\n'
        'latency_count{route="a\\\\b\\"c\\nd"} 3\n'
        'agent_metrics_dropped_series_total 0\n'
    )


@pytest.mark.parametrize("buckets", [(), (1, 1), (2, 1), (float("inf"),), (float("nan"),)])
def test_histogram_rejects_invalid_buckets(buckets):
    with pytest.raises(ValueError):
        MetricsRegistry().histogram("latency", "Latency", buckets=buckets)


def test_timer_records_elapsed_time_even_when_body_raises(monkeypatch):
    clock = iter((1.0, 1.25))
    monkeypatch.setattr(metrics.time, "perf_counter", lambda: next(clock))
    registry = MetricsRegistry()
    histogram = registry.histogram("latency", "Latency")
    with pytest.raises(RuntimeError):
        with histogram.time():
            raise RuntimeError("body failed")
    assert registry.sample("latency") == 1
    assert "latency_sum 0.25\n" in registry.render()


def test_duplicate_registration_preserves_existing_samples():
    registry = MetricsRegistry()
    original = registry.counter("requests", "Requests", ("status",))
    original.labels(status="200").inc()
    assert registry.counter("requests", "New help", ("status",)) is original
    assert registry.sample("requests", status="200") == 1
    with pytest.raises(ValueError):
        registry.gauge("requests", "Wrong type", ("status",))
    with pytest.raises(ValueError):
        registry.counter("requests", "Wrong labels")
    with pytest.raises(ValueError):
        registry.counter("bad-name", "Bad name")


def test_callback_runs_outside_registry_lock_and_bad_callbacks_are_skipped():
    registry = MetricsRegistry()
    counter = registry.counter("requests", "Requests")
    counter.inc(3)
    registry.gauge_callback("snapshot", "Snapshot", lambda: registry.sample("requests"))
    registry.gauge_callback("broken", "Broken", lambda: 1 / 0)
    registry.gauge_callback("infinite", "Infinite", lambda: float("inf"))
    registry.gauge_callback("nan", "NaN", lambda: float("nan"))
    rendered = registry.render()
    assert "snapshot 3.0\n" in rendered
    assert "broken" not in rendered
    assert "infinite" not in rendered
    assert "nan" not in rendered
    registry.gauge_callback("snapshot", "Replacement", lambda: 8)
    assert "snapshot 8.0\n" in registry.render()
    registry.unregister_callback("snapshot")
    registry.unregister_callback("snapshot")
    assert "snapshot" not in registry.render()


def test_series_cap_drops_only_new_children(monkeypatch):
    monkeypatch.setattr(metrics, "MAX_SERIES_PER_METRIC", 2)
    registry = MetricsRegistry()
    counter = registry.counter("requests", "Requests", ("status",))
    counter.labels(status="200").inc()
    counter.labels(status="404").inc()
    counter.labels(status="500").inc(100)
    counter.labels(status="200").inc()
    assert registry.sample("requests", status="500") is None
    assert registry.sample("requests", status="200") == 2
    assert registry.render().endswith("agent_metrics_dropped_series_total 1\n")


def test_concurrent_updates_do_not_lose_increments():
    registry = MetricsRegistry()
    counter = registry.counter("requests", "Requests")

    def update():
        for _ in range(1000):
            counter.inc()

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(lambda _: update(), range(4)))
    assert registry.sample("requests") == 4000
