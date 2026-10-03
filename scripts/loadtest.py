"""Measure admission pressure and read responsiveness against an already running server."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import re
import sys
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import httpx


_SCENARIOS = ("run", "stream", "reads")
_READS = ("/api/health", "/api/tools", "/api/runs")
_OUTCOMES = ("success", "app_failure", "rejected", "http_error", "exception")
_METRICS = {
    "agent_gateway_admissions_total", "agent_event_loop_lag_seconds_count",
    "agent_event_loop_lag_seconds_sum", "agent_storage_busy_total",
    "agent_provider_throttled_total", "agent_provider_breaker_transitions_total",
}
_SAMPLE = re.compile(
    r'^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(?P<labels>(?:[^"{}]|"(?:\\.|[^"\\])*")*)\})?'
    r'\s+(?P<value>\S+)(?:\s+\S+)?\s*$'
)
_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*("(?:\\.|[^"\\])*")')


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    """Interpolate a percentile in [0, 100]; an empty sample has no percentile."""
    if not math.isfinite(q) or not 0 <= q <= 100:
        raise ValueError("Percentile must be between 0 and 100.")
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100.0
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _distribution(values: Sequence[float]) -> Dict[str, Optional[float]]:
    result = {f"p{q}": percentile(values, q) for q in (50, 90, 95, 99)}
    result["max"] = max(values) if values else None
    return result


def summarize(records: Iterable[Dict[str, Any]], *, elapsed_seconds: Optional[float] = None) -> Dict[str, Any]:
    """Summarize seconds, counting HTTP errors and exception names separately.

    RPS uses the full observation window, including ramp and final request drain.
    Without an explicit window, use the first start through the last completion.
    """
    rows = list(records)
    if elapsed_seconds is None:
        elapsed_seconds = (max(row["finished"] for row in rows) - min(row["started"] for row in rows)) if rows else 0
    result = {}
    for scenario in _SCENARIOS:
        selected = [row for row in rows if row["scenario"] == scenario]
        errors: Dict[str, int] = {}
        outcomes = dict.fromkeys(_OUTCOMES, 0)
        for row in selected:
            status = str(row["status"])
            if not (status.isdigit() and 200 <= int(status) < 300):
                errors[status] = errors.get(status, 0) + 1
            outcomes[row.get("outcome", _http_outcome(status, scenario))] += 1
        summary = dict(count=len(selected), errors_by_status=errors,
                       rps=len(selected) / elapsed_seconds if elapsed_seconds > 0 else 0,
                       outcomes=outcomes,
                       success_rps=outcomes["success"] / elapsed_seconds if elapsed_seconds > 0 else 0,
                       **_distribution([row["latency"] for row in selected]))
        if scenario == "stream":
            for timing in ("ttfb", "first_token"):
                values = [row[timing] for row in selected if row.get(timing) is not None]
                summary[timing] = dict(count=len(values), **_distribution(values))
        result[scenario] = summary
    return result


def parse_prometheus(text: str) -> Dict[str, float]:
    """Read numeric samples, keeping escaped labels and canonicalizing their order."""
    samples = {}
    for line in text.splitlines():
        match = _SAMPLE.fullmatch(line.strip())
        if match is None:
            continue
        try:
            value = float(match["value"])
        except ValueError:
            continue
        labels = _LABEL.findall(match["labels"] or "")
        key = match["name"]
        if labels:
            key += "{" + ",".join(f"{name}={value}" for name, value in sorted(labels)) + "}"
        samples[key] = value
    return samples


async def _scrape(client: httpx.AsyncClient, token: Optional[str]) -> Optional[Dict[str, float]]:
    try:
        response = await client.get("/metrics", headers={"Authorization": f"Bearer {token}"} if token else {}, timeout=5)
        if response.status_code != 200:
            return None
        return {key: value for key, value in parse_prometheus(response.text).items()
                if key.split("{", 1)[0] in _METRICS and math.isfinite(value)}
    except httpx.HTTPError:
        return None


def _http_outcome(status: str, scenario: str) -> str:
    if not status.isdigit():
        return "exception"
    if status in ("429", "503"):
        return "rejected"
    if not 200 <= int(status) < 300:
        return "http_error"
    return "success" if scenario == "reads" else "app_failure"


def _application_outcome(body: str) -> str:
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeError):
        return "app_failure"
    return ("success" if isinstance(payload, dict) and payload.get("stop_reason") == "finished"
            else "app_failure")


def _retry_after(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            seconds = parsedate_to_datetime(value).timestamp() - time.time()
            seconds = max(0.0, seconds)
        except (TypeError, ValueError, OverflowError):
            return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def _record_response(response: httpx.Response, scenario: str, row: Dict[str, Any]) -> None:
    row["status"] = str(response.status_code)
    row["outcome"] = _http_outcome(row["status"], scenario)
    if response.status_code in (429, 503):
        row["retry_after"] = _retry_after(response.headers.get("retry-after"))


async def _request(client: httpx.AsyncClient, scenario: str, task: str,
                   rng: random.Random, row: Dict[str, Any]) -> None:
    if scenario == "run":
        response = await client.post("/api/run", json={"task": task})
        _record_response(response, scenario, row)
        if response.status_code == 200:
            row["outcome"] = _application_outcome(response.text)
    elif scenario == "reads":
        response = await client.get(rng.choice(_READS))
        _record_response(response, scenario, row)
    else:
        async with client.stream("GET", "/api/stream", params={"task": task}) as response:
            _record_response(response, scenario, row)
            # Raw arrival time includes SSE metadata and keepalives. A token is
            # counted only once its event field arrives, even across TCP chunks.
            pending = b""
            event = b""
            data: List[bytes] = []
            data_size = 0
            async for part in response.aiter_bytes():
                if not part:
                    continue
                if row["ttfb"] is None:
                    row["ttfb"] = time.perf_counter() - row["started"]
                if response.status_code != 200:
                    continue
                pending += part
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    line = line.rstrip(b"\r")
                    if len(line) > 4 * 1024 * 1024:
                        raise ValueError("SSE line exceeds 4 MiB")
                    if not line:
                        if event == b"done":
                            row["outcome"] = _application_outcome(b"\n".join(data).decode("utf-8", errors="replace"))
                            return
                        event, data, data_size = b"", [], 0
                    if line.startswith(b"event:"):
                        event = line[6:].strip()
                        if event == b"token" and row["first_token"] is None:
                            row["first_token"] = time.perf_counter() - row["started"]
                    elif line.startswith(b"data:"):
                        value = line[5:]
                        if value.startswith(b" "):
                            value = value[1:]
                        data.append(value)
                        data_size += len(value) + 1
                        if data_size > 4 * 1024 * 1024:
                            raise ValueError("SSE event exceeds 4 MiB")
                if len(pending) > 4 * 1024 * 1024:
                    raise ValueError("SSE line exceeds 4 MiB")


async def run_load(args: argparse.Namespace) -> Dict[str, Any]:
    async with httpx.AsyncClient(
        base_url=args.base_url.rstrip("/"), headers={"X-Requested-With": "AgentPlayground"},
        timeout=60, limits=httpx.Limits(max_connections=max(4, args.concurrency), max_keepalive_connections=args.concurrency),
    ) as client:
        try:
            await client.get("/api/health", timeout=10)
        except httpx.HTTPError as exc:
            raise ConnectionError(f"Server unreachable at start ({type(exc).__name__}).") from exc
        if args.username:
            try:
                login = await client.post("/api/auth/login", json={"username": args.username, "password": args.password})
                if login.status_code != 200:
                    print(f"Login returned {login.status_code}; subsequent failures will be measured.", file=sys.stderr)
            except httpx.HTTPError as exc:
                print(f"Login failed ({type(exc).__name__}); subsequent failures will be measured.", file=sys.stderr)
        before = await _scrape(client, args.metrics_token)
        records: List[Dict[str, Any]] = []
        started = time.perf_counter()
        deadline = started + args.duration

        async def user(index: int) -> None:
            rng = random.Random(1729 + index)
            delay = args.ramp * index / max(1, args.concurrency - 1)
            if delay:
                await asyncio.sleep(delay)
            while time.perf_counter() < deadline:
                scenario = args.scenario
                if scenario == "mixed":
                    scenario = rng.choices(("stream", "run", "reads"), weights=(60, 20, 20))[0]
                row = dict(scenario=scenario, status="unknown", started=time.perf_counter(), ttfb=None, first_token=None)
                try:
                    await asyncio.wait_for(_request(client, scenario, args.task, rng, row), timeout=120)
                except Exception as exc:
                    row["status"] = type(exc).__name__
                    row["outcome"] = "exception"
                row["finished"] = time.perf_counter()
                row["latency"] = row["finished"] - row["started"]
                records.append(row)
                retry_after = row.get("retry_after")
                if (getattr(args, "honor_retry_after", True) and row["status"] in ("429", "503")
                        and retry_after is not None):
                    await asyncio.sleep(min(retry_after, 30.0))

        await asyncio.gather(*(user(index) for index in range(args.concurrency)))
        elapsed = time.perf_counter() - started
        after = await _scrape(client, args.metrics_token)
    diff = None if before is None or after is None else {
        key: after.get(key, 0) - before.get(key, 0) for key in sorted(before.keys() | after.keys())
    }
    config = {key: getattr(args, key) for key in ("base_url", "scenario", "concurrency", "duration", "ramp", "task")}
    config.update(auth_requested=bool(args.username), seed=1729,
                  honor_retry_after=getattr(args, "honor_retry_after", True))
    return dict(config=config, elapsed_seconds=elapsed, scenarios=summarize(records, elapsed_seconds=elapsed),
                metrics=dict(before=before, after=after, diff=diff))


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _seconds(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be finite and non-negative")
    return number


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--scenario", choices=(*_SCENARIOS, "mixed"), default="mixed")
    parser.add_argument("--concurrency", type=_positive_int, default=50)
    parser.add_argument("--duration", type=_seconds, default=60)
    parser.add_argument("--ramp", type=_seconds, default=0)
    parser.add_argument("--task", default="calculate 2 + 2")
    parser.add_argument("--username")
    parser.add_argument("--password")
    parser.add_argument("--metrics-token")
    parser.add_argument("--no-honor-retry-after", dest="honor_retry_after", action="store_false",
                        help="Disable the default wait after HTTP 429/503 Retry-After (capped at 30 seconds).")
    parser.add_argument("--output", type=Path, default=Path("reports") / ("loadtest-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + ".json"))
    args = parser.parse_args(argv)
    if args.duration <= 0 or args.ramp > args.duration:
        parser.error("duration must be positive and ramp must not exceed duration")
    if bool(args.username) != bool(args.password):
        parser.error("username and password must be supplied together")
    try:
        url = httpx.URL(args.base_url)
        if url.scheme not in ("http", "https") or not url.host or url.username or url.password:
            raise ValueError()
    except (ValueError, httpx.InvalidURL):
        parser.error("base-url must be an HTTP(S) URL without credentials")
    try:
        report = asyncio.run(run_load(args))
    except ConnectionError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except OSError as exc:
        parser.error(f"cannot write output ({type(exc).__name__})")
    print("scenario  count  errors   rps  success/s     p50 ms    p99 ms    max ms")
    for scenario, summary in report["scenarios"].items():
        timings = ["-" if summary[key] is None else f"{summary[key] * 1000:.1f}" for key in ("p50", "p99", "max")]
        print(f"{scenario:<8} {summary['count']:>6} {sum(summary['errors_by_status'].values()):>7} "
              f"{summary['rps']:>6.1f} {summary['success_rps']:>10.1f} {timings[0]:>10} {timings[1]:>9} {timings[2]:>9}")
        print("  outcomes: " + ", ".join(f"{name}={count}" for name, count in summary["outcomes"].items()))
    print(f"Report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
