"""Keep load reports and SSE timing interpretable without launching a server."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time

import httpx
import pytest

from scripts import loadtest


def test_percentiles_interpolate_without_mutating_samples():
    values = [4, 1, 3, 2]
    assert loadtest.percentile([], 99) is None
    assert loadtest.percentile([3], 99) == 3
    assert loadtest.percentile(values, 0) == 1
    assert loadtest.percentile(values, 50) == 2.5
    assert loadtest.percentile(values, 90) == pytest.approx(3.7)
    assert loadtest.percentile(values, 100) == 4
    assert values == [4, 1, 3, 2]
    for invalid in (-1, 101, float("nan")):
        with pytest.raises(ValueError):
            loadtest.percentile(values, invalid)


def test_summary_uses_wall_time_and_keeps_missing_tokens_out_of_percentiles():
    records = [
        dict(scenario="stream", status="200", started=0, finished=2, latency=2, ttfb=0.1, first_token=0.5),
        dict(scenario="stream", status="503", started=1, finished=2, latency=1, ttfb=0.2, first_token=None),
        dict(scenario="reads", status="ReadTimeout", started=2, finished=4, latency=2),
    ]
    result = loadtest.summarize(records)
    assert result["stream"]["count"] == 2
    assert result["stream"]["errors_by_status"] == {"503": 1}
    assert result["stream"]["rps"] == 0.5
    assert result["stream"]["p50"] == 1.5
    assert result["stream"]["ttfb"]["count"] == 2
    assert result["stream"]["first_token"]["count"] == 1
    assert result["stream"]["first_token"]["p99"] == 0.5
    assert result["reads"]["errors_by_status"] == {"ReadTimeout": 1}
    assert result["run"]["p99"] is None
    assert result["run"]["count"] == result["run"]["rps"] == 0
    assert loadtest.summarize(records, elapsed_seconds=10)["stream"]["rps"] == 0.2
    assert loadtest.summarize([])["stream"]["first_token"]["count"] == 0


def test_prometheus_parser_handles_escaped_labels_buckets_and_timestamps():
    result = loadtest.parse_prometheus(r'''
# HELP sample A comment
# TYPE sample counter
sample{z="with space and \"quote\"",a="back\\slash\nline"} 2.5 123
agent_gateway_admissions_total{outcome="admitted"} 4
lag_bucket{le="+Inf"} 12
lag_sum 1.25e-3
invalid nope
''')
    assert result[r'sample{a="back\\slash\nline",z="with space and \"quote\""}'] == 2.5
    assert result['agent_gateway_admissions_total{outcome="admitted"}'] == 4
    assert result['lag_bucket{le="+Inf"}'] == 12
    assert result["lag_sum"] == 0.00125
    assert len(result) == 4


def test_stream_timing_handles_split_event_fields_and_stops_at_done():
    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            for part in (b": keepalive\n\n", b"eve", b"nt: token\r\ndata: hello\r\n\r\n", b"event: done\ndata: {}\n\n"):
                await asyncio.sleep(0)
                yield part
            raise AssertionError("Must stop at done")

    async def check():
        def handle(request):
            assert request.url.path == "/api/stream"
            assert request.url.params["task"] == "hello & goodbye"
            return httpx.Response(200, stream=Body())

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle), base_url="http://fixture") as client:
            row = dict(started=time.perf_counter(), ttfb=None, first_token=None)
            await loadtest._request(client, "stream", "hello & goodbye", random.Random(1), row)
        assert row["status"] == "200"
        assert 0 <= row["ttfb"] <= row["first_token"]

    asyncio.run(check())


def test_load_report_reuses_login_cookie_and_diffs_metrics_without_secrets(monkeypatch):
    requests = []
    scrapes = []
    real_client = httpx.AsyncClient

    def handle(request):
        requests.append(request.url.path)
        assert request.headers["x-requested-with"] == "AgentPlayground"
        if request.url.path == "/api/auth/login":
            assert json.loads(request.content) == {"username": "fixture", "password": "private-password"}
            return httpx.Response(200, headers={"set-cookie": "agent_session=fixture-cookie; Path=/"})
        if request.url.path == "/metrics":
            assert request.headers["authorization"] == "Bearer private-token"
            scrapes.append(True)
            return httpx.Response(200, text=f'agent_gateway_admissions_total{{outcome="admitted"}} {len(scrapes)}\n')
        if request.url.path == "/api/run":
            assert "agent_session=fixture-cookie" in request.headers["cookie"]
            return httpx.Response(503, json={"detail": "queue full"})
        return httpx.Response(200, json={})

    monkeypatch.setattr(loadtest.httpx, "AsyncClient", lambda **kwargs: real_client(transport=httpx.MockTransport(handle), **kwargs))
    args = argparse.Namespace(base_url="http://fixture", scenario="run", concurrency=1, duration=0.02,
                              ramp=0, task="hello", username="fixture", password="private-password", metrics_token="private-token")
    report = asyncio.run(loadtest.run_load(args))
    assert requests.count("/api/auth/login") == 1
    assert requests.count("/metrics") == 2
    assert report["scenarios"]["run"]["count"] > 0
    assert report["scenarios"]["run"]["errors_by_status"]["503"] == report["scenarios"]["run"]["count"]
    assert report["metrics"]["diff"] == {'agent_gateway_admissions_total{outcome="admitted"}': 1}
    assert "private-password" not in json.dumps(report)
    assert "private-token" not in json.dumps(report)


def test_cli_reports_request_failures_with_success_exit_code(monkeypatch, tmp_path):
    async def run(args):
        return dict(scenarios=loadtest.summarize([
            dict(scenario="run", status="503", started=0, finished=1, latency=1),
        ]))

    monkeypatch.setattr(loadtest, "run_load", run)
    output = tmp_path / "report.json"
    assert loadtest.main(["--output", str(output)]) == 0
    assert json.loads(output.read_text(encoding="utf-8"))["scenarios"]["run"]["errors_by_status"] == {"503": 1}


def test_cli_rejects_invalid_usage_and_unreachable_start(monkeypatch):
    for arguments in (["--duration", "0"], ["--duration", "nan"], ["--concurrency", "0"],
                      ["--username", "fixture"], ["--ramp", "100"], ["--base-url", "ftp://fixture"]):
        with pytest.raises(SystemExit) as caught:
            loadtest.main(arguments)
        assert caught.value.code == 2

    async def unreachable(args):
        raise ConnectionError("Server unreachable at start")

    monkeypatch.setattr(loadtest, "run_load", unreachable)
    assert loadtest.main([]) == 1
