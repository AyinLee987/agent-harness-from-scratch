"""Expose only the signed-in account's remote workspace, never a caller's owner ID."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from typing import Any, Callable, Dict, Optional

from fastapi import FastAPI, HTTPException, Request

from agent.auth import current_user
from agent.errors import RecoverableToolError
from agent.execution_control import DeadlineExceeded, ExecutionCancelled, ExecutionControl
from agent.sandbox import SandboxManager
from app import storage
from app.metrics_http import record_storage_busy


def install_sandbox(app: FastAPI, manager: Callable[[], Optional[SandboxManager]]) -> None:
    def owned() -> tuple[SandboxManager, str]:
        user = current_user.get()
        if user is None:
            raise HTTPException(401, "Sign in to use a sandbox.")
        service = manager()
        if service is None:
            raise HTTPException(503, "CubeSandbox is not configured.")
        return service, user.user_id

    @app.get("/api/sandbox")
    async def status(session_id: str = "default") -> Dict[str, Any]:
        service, user_id = owned()
        try:
            return {"enabled": True, "sandbox": await asyncio.to_thread(service.status, user_id, session_id=session_id)}
        except RecoverableToolError as exc:
            raise HTTPException(400, str(exc)) from None

    @app.delete("/api/sandbox")
    async def delete(session_id: str = "default") -> Dict[str, Any]:
        service, user_id = owned()
        try:
            deleted = await asyncio.to_thread(service.delete, user_id, session_id=session_id)
        except RecoverableToolError as exc:
            raise HTTPException(400, str(exc)) from None
        return {"deleted": deleted, "cleanup_pending": not deleted}

    @app.post("/api/sandbox/execute")
    async def execute(request: Request) -> Dict[str, Any]:
        service, user_id = owned()

        async def read_body() -> Dict[str, Any]:
            body = bytearray()
            async for part in request.stream():
                body.extend(part)
                if len(body) > service.max_input_bytes + 4096:
                    raise HTTPException(413, "Sandbox input is too large.")
            try:
                value = json.loads(body)
            except (ValueError, UnicodeDecodeError):
                raise HTTPException(400, "Invalid JSON body.") from None
            if (not isinstance(value, dict)
                    or set(value) - {"operation", "arguments", "session_id"}
                    or not {"operation", "arguments"} <= set(value)
                    or not isinstance(value["arguments"], dict)):
                raise HTTPException(400, "Provide operation, arguments, and an optional session_id only.")
            if not isinstance(value["operation"], str):
                raise HTTPException(400, "Operation must be a string.")
            if not isinstance(value.get("session_id", "default"), str):
                raise HTTPException(400, "Session ID must be a string.")
            return value

        try:
            payload = await asyncio.wait_for(read_body(), timeout=10)
        except asyncio.TimeoutError:
            raise HTTPException(408, "Sandbox upload deadline exceeded.") from None
        cancelled = threading.Event()
        control = ExecutionControl(time.monotonic() + service.execution_seconds, cancelled)
        task = asyncio.create_task(asyncio.to_thread(
            service.execute, user_id, payload["operation"], payload["arguments"], control,
            session_id=payload.get("session_id", "default"),
        ))
        try:
            while not task.done():
                await asyncio.wait({task}, timeout=0.05)
                if not task.done() and await request.is_disconnected():
                    cancelled.set()
            return await task
        except DeadlineExceeded:
            raise HTTPException(504, "Sandbox deadline exceeded; remote cleanup was requested.") from None
        except ExecutionCancelled:
            raise HTTPException(499, "Sandbox request was cancelled.") from None
        except RecoverableToolError as exc:
            message = str(exc)
            status_code = 429 if any(term in message.lower() for term in ("busy", "capacity")) else 400
            raise HTTPException(status_code, message) from None
        except storage.BUSY_ERRORS:
            record_storage_busy("sandbox")
            raise HTTPException(503, "Sandbox storage is busy.") from None
        finally:
            if not task.done():
                cancelled.set()
                # The manager retains its reservation and performs real cleanup.
                task.add_done_callback(lambda finished: finished.exception() if not finished.cancelled() else None)
