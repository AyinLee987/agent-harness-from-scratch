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


@pytest.mark.parametrize("status,body,outcome", [
    (200, '{"stop_reason":"finished","success":true}', "success"),
    (200, '{"stop_reason":"llm_unavailable","success":false}', "app_failure"),
    (200, '{"stop_reason":"max_steps"}', "app_failure"),
    (200, '{"success":true}', "app_failure"),
    (200, "[]", "app_failure"), (200, "broken JSON", "app_failure"),
    (202, '{"stop_reason":"finished"}', "app_failure"),
    (429, '{"stop_reason":"finished"}', "rejected"),
    (503, "unavailable", "rejected"), (500, "error", "http_error"),
])
def test_run_outcomes_require_http_200_and_a_finished_run(status, body, outcome):
    async def check():
        transport = httpx.MockTransport(lambda request: httpx.Response(status, text=body))
        async with httpx.AsyncClient(transport=transport, base_url="http://fixture") as client:
            row = {}
            await loadtest._request(client, "run", "hello", random.Random(1), row)
        assert row["status"] == str(status)
        assert row["outcome"] == outcome

    asyncio.run(check())


@pytest.mark.parametrize("terminal,outcome", [
    (b'event: done\r\ndata: {"stop_reason":\r\ndata: "finished", "success":true}\r\n\r\n', "success"),
    (b'event: done\ndata: {"stop_reason":"llm_unavailable","success":false}\n\n', "app_failure"),
    (b'event: done\ndata: {"stop_reason":"suspended"}\n\n', "app_failure"),
    (b'event: done\ndata: {}\n\n', "app_failure"),
    (b'event: done\ndata: not-json\n\n', "app_failure"),
    (b'event: error\ndata: {"message":"failed"}\n\n', "app_failure"),
    (b'event: done\ndata: {"stop_reason":"finished"}', "app_failure"),
    (b'', "app_failure"),
])
def test_stream_outcomes_wait_for_complete_terminal_data_across_chunks(terminal, outcome):
    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'event: token\ndata: hello\n\n'
            for index in range(0, len(terminal), 3):
                yield terminal[index:index + 3]
            if terminal.startswith(b"event: done") and terminal.endswith(b"\n\n"):
                raise AssertionError("Must stop after parsing done data")

    async def check():
        transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=Body()))
        async with httpx.AsyncClient(transport=transport, base_url="http://fixture") as client:
            row = dict(started=time.perf_counter(), ttfb=None, first_token=None)
            await loadtest._request(client, "stream", "hello", random.Random(1), row)
        assert row["status"] == "200"
        assert row["outcome"] == outcome
        assert row["first_token"] is not None

    asyncio.run(check())


@pytest.mark.parametrize("scenario", ["reads", "stream", "run"])
@pytest.mark.parametrize("status", [429, 503])
def test_rejected_responses_capture_retry_after_for_every_scenario(scenario, status):
    async def check():
        transport = httpx.MockTransport(lambda request: httpx.Response(
            status, text="unavailable", headers={"Retry-After": "1.5"},
        ))
        async with httpx.AsyncClient(transport=transport, base_url="http://fixture") as client:
            row = dict(started=time.perf_counter(), ttfb=None, first_token=None)
            await loadtest._request(client, scenario, "hello", random.Random(1), row)
        assert row["outcome"] == "rejected"
        assert row["retry_after"] == 1.5

    asyncio.run(check())


@pytest.mark.parametrize("header,expected", [(None, None), ("garbage", None), ("-1", None),
                                            ("nan", None), ("inf", None), ("0", 0), ("2.5", 2.5)])
def test_retry_after_parser_rejects_invalid_waits(header, expected):
    assert loadtest._retry_after(header) == expected


def test_retry_after_accepts_http_dates_and_clamps_past_dates(monkeypatch):
    monkeypatch.setattr(loadtest.time, "time", lambda: 1445412470)
    assert loadtest._retry_after("Wed, 21 Oct 2015 07:28:00 GMT") == 10
    assert loadtest._retry_after("Wed, 21 Oct 2015 07:27:00 GMT") == 0


@pytest.mark.parametrize("body", [b"data: " + b"x" * (4 * 1024 * 1024) + b"\n",
                                  b"event: done\n" + (b"data: " + b"x" * 1024 + b"\n") * 4096],
                         # Short ids: pytest puts the test id in PYTEST_CURRENT_TEST, and
                         # Windows rejects environment values over 32767 characters.
                         ids=["one-oversized-line", "multiline-terminal-event"])
def test_stream_parser_bounds_lines_and_multiline_terminal_events(body):
    async def check():
        transport = httpx.MockTransport(lambda request: httpx.Response(200, content=body))
        async with httpx.AsyncClient(transport=transport, base_url="http://fixture") as client:
            row = dict(started=time.perf_counter(), ttfb=None, first_token=None)
            with pytest.raises(ValueError, match="exceeds 4 MiB"):
                await loadtest._request(client, "stream", "hello", random.Random(1), row)

    asyncio.run(check())


@pytest.mark.parametrize("status,outcome", [(200, "success"), (204, "success"), (401, "http_error")])
def test_read_outcomes_do_not_require_run_completion_json(status, outcome):
    async def check():
        transport = httpx.MockTransport(lambda request: httpx.Response(status, json={}))
        async with httpx.AsyncClient(transport=transport, base_url="http://fixture") as client:
            row = {}
            await loadtest._request(client, "reads", "hello", random.Random(1), row)
        assert row["outcome"] == outcome

    asyncio.run(check())


@pytest.mark.parametrize("honor,header,expected", [(True, "2", [2]), (True, "90", [30]),
                                                   (True, "bad", []), (False, "2", [])])
def test_virtual_user_waits_after_rejection_outside_request_latency(monkeypatch, honor, header, expected):
    now = [0.0]
    waits = []
    real_client = httpx.AsyncClient

    def handle(request):
        if request.url.path == "/api/run":
            now[0] += 1
            return httpx.Response(503, headers={"Retry-After": header})
        return httpx.Response(200, json={})

    async def sleep(seconds):
        waits.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(loadtest.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(loadtest.asyncio, "sleep", sleep)
    monkeypatch.setattr(loadtest.httpx, "AsyncClient", lambda **kwargs: real_client(
        transport=httpx.MockTransport(handle), **kwargs,
    ))
    args = argparse.Namespace(base_url="http://fixture", scenario="run", concurrency=1, duration=1,
                              ramp=0, task="hello", username=None, password=None, metrics_token=None)
    if not honor:
        args.honor_retry_after = False
    report = asyncio.run(loadtest.run_load(args))
    assert waits == expected
    assert report["config"]["honor_retry_after"] is honor
    assert report["scenarios"]["run"]["count"] == 1
    assert report["scenarios"]["run"]["p99"] == 1
    assert report["scenarios"]["run"]["outcomes"]["rejected"] == 1
    assert report["elapsed_seconds"] == 1 + sum(expected)


def test_summary_separates_application_failures_from_http_errors_and_success_throughput():
    records = [dict(scenario="run", status=status, outcome=outcome, started=0, finished=1, latency=1)
               for status, outcome in [("200", "success"), ("200", "app_failure"), ("429", "rejected"),
                                       ("500", "http_error"), ("ReadTimeout", "exception")]]
    summary = loadtest.summarize(records, elapsed_seconds=10)["run"]
    assert summary["outcomes"] == dict.fromkeys(loadtest._OUTCOMES, 1)
    assert summary["count"] == 5
    assert summary["rps"] == 0.5
    assert summary["success_rps"] == 0.1
    assert summary["errors_by_status"] == {"429": 1, "500": 1, "ReadTimeout": 1}
    assert loadtest.summarize([])["run"]["success_rps"] == 0


def test_transport_exceptions_are_application_outcomes_too(monkeypatch):
    now = [0.0]
    real_client = httpx.AsyncClient

    def handle(request):
        if request.url.path == "/api/run":
            now[0] += 1
            raise httpx.ReadTimeout("fixture")
        return httpx.Response(200, json={})

    monkeypatch.setattr(loadtest.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(loadtest.httpx, "AsyncClient", lambda **kwargs: real_client(
        transport=httpx.MockTransport(handle), **kwargs,
    ))
    args = argparse.Namespace(base_url="http://fixture", scenario="run", concurrency=1, duration=1,
                              ramp=0, task="hello", username=None, password=None, metrics_token=None)
    summary = asyncio.run(loadtest.run_load(args))["scenarios"]["run"]
    assert summary["outcomes"]["exception"] == 1
    assert summary["errors_by_status"] == {"ReadTimeout": 1}
    assert summary["success_rps"] == 0


def test_provider_metric_deltas_are_included_in_reports(monkeypatch):
    scrapes = []
    now = [0.0]
    real_client = httpx.AsyncClient

    def handle(request):
        if request.url.path == "/metrics":
            scrapes.append(True)
            return httpx.Response(200, text=(
                f'agent_provider_throttled_total{{tier="react",reason="rpm"}} {len(scrapes)}\n'
                f'agent_provider_breaker_transitions_total{{tier="react",to="open"}} {2 * len(scrapes)}\n'
            ))
        if request.url.path == "/api/run":
            now[0] += 1
        return httpx.Response(200, json={"stop_reason": "finished"})

    monkeypatch.setattr(loadtest.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(loadtest.httpx, "AsyncClient", lambda **kwargs: real_client(
        transport=httpx.MockTransport(handle), **kwargs,
    ))
    args = argparse.Namespace(base_url="http://fixture", scenario="run", concurrency=1, duration=1,
                              ramp=0, task="hello", username=None, password=None, metrics_token=None)
    report = asyncio.run(loadtest.run_load(args))
    assert report["metrics"]["diff"] == {
        'agent_provider_throttled_total{reason="rpm",tier="react"}': 1,
        'agent_provider_breaker_transitions_total{tier="react",to="open"}': 2,
    }
    assert report["scenarios"]["run"]["outcomes"]["success"] == 1


@pytest.mark.parametrize("arguments,honor", [([], True), (["--no-honor-retry-after"], False)])
def test_cli_retry_after_is_enabled_unless_explicitly_disabled(monkeypatch, tmp_path, arguments, honor):
    async def run(args):
        assert args.honor_retry_after is honor
        return dict(scenarios=loadtest.summarize([]))

    monkeypatch.setattr(loadtest, "run_load", run)
    assert loadtest.main(["--output", str(tmp_path / "report.json"), *arguments]) == 0
