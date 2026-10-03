"""Expose optional process metrics without buffering SSE bodies.

The scrape route lives outside /api/ and is not covered by account auth.
METRICS_TOKEN provides independent bearer authentication when it is enabled.
"""

from __future__ import annotations

import hmac
import os
import time
from typing import Any, Dict

from fastapi import FastAPI, HTTPException, Request
from starlette.responses import PlainTextResponse

from agent.metrics import METRICS
from app.config import ServerConfig


def record_storage_busy(component: str) -> None:
    try:
        METRICS.counter(
            "agent_storage_busy_total", "Storage contention mapped to HTTP 503", ("component",),
        ).labels(component=component).inc()
    except Exception:
        pass


class MetricsMiddleware:
    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http" or scope.get("path") == "/metrics":
            await self.app(scope, receive, send)
            return
        started = time.perf_counter()
        status = "0"

        async def capture(message: Dict[str, Any]) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = str(message["status"])
            await send(message)

        try:
            await self.app(scope, receive, capture)
        except Exception:
            status = "500"
            raise
        finally:
            try:
                labels = dict(method=scope.get("method", ""),
                              route=getattr(scope.get("route"), "path", "unmatched"), status=status)
                METRICS.histogram(
                    "agent_http_request_seconds", "HTTP request duration including streaming",
                    ("method", "route", "status"),
                ).labels(**labels).observe(time.perf_counter() - started)
                METRICS.counter(
                    "agent_http_requests_total", "HTTP responses", ("method", "route", "status"),
                ).labels(**labels).inc()
            except Exception:
                # Telemetry cannot prevent response delivery or error propagation.
                pass


def install_metrics(app: FastAPI, config: ServerConfig) -> None:
    enabled = config.metrics_enabled or os.getenv("METRICS_ENABLED", "").strip().lower() in {
        "1", "true", "yes", "on",
    }
    if not enabled:
        return
    app.add_middleware(MetricsMiddleware)

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics(request: Request) -> PlainTextResponse:
        token = os.getenv("METRICS_TOKEN", "")
        if token and not hmac.compare_digest(
            request.headers.get("authorization", "").encode("utf-8"),
            ("Bearer " + token).encode("utf-8"),
        ):
            raise HTTPException(401, "Metrics token required.", headers={"WWW-Authenticate": "Bearer"})
        return PlainTextResponse(METRICS.render(), media_type="text/plain; version=0.0.4")
