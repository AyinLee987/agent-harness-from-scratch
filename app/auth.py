"""Authenticate before reaching agent routes, and bind identity through streaming."""

from __future__ import annotations

import asyncio
import json
from contextvars import copy_context
from typing import Any, Callable, Dict

from fastapi import HTTPException, Request
from starlette.responses import JSONResponse

from agent.auth import AccountExists, AuthRateLimited, AuthService, current_user
from app import storage
from app.metrics_http import record_storage_busy

COOKIE = "agent_session"
_PUBLIC = {"/api/auth/login", "/api/auth/register", "/api/auth/config", "/api/health"}


def _service(request: Request) -> AuthService:
    service = getattr(request.app.state, "auth_service", None)
    if service is None:
        raise HTTPException(503, "Account service is unavailable.")
    return service


class AuthenticationMiddleware:
    def __init__(self, app: Any, *, enabled: bool = True) -> None:
        self.app = app
        self.enabled = enabled

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http" or not self.enabled:
            await self.app(scope, receive, send)
            return
        request = Request(scope, receive)
        path = scope["path"]
        if not (path.startswith("/api/") or path in {"/docs", "/redoc", "/openapi.json"}):
            await self.app(scope, receive, send)
            return
        origin = request.headers.get("origin")
        own_origin = str(request.base_url).rstrip("/")
        if origin is not None and origin != own_origin:
            await JSONResponse({"detail": "Cross-origin API access is not allowed."}, status_code=403)(scope, receive, send)
            return
        mutating = request.method not in {"GET", "HEAD", "OPTIONS"} or path == "/api/stream" or path.endswith("/title")
        if mutating and request.headers.get("x-requested-with") != "AgentPlayground":
            await JSONResponse({"detail": "Missing request verification header."}, status_code=403)(scope, receive, send)
            return
        token = None
        started = False
        try:
            if path not in _PUBLIC:
                service = _service(request)
                user = await asyncio.to_thread(service.authenticate, request.cookies.get(COOKIE, ""))
                if user is None:
                    raise HTTPException(401, "Login required.")
                expected_user = request.headers.get("x-account-id")
                if expected_user is not None and expected_user != user.user_id:
                    raise HTTPException(401, "Account changed. Sign in again.")
                token = current_user.set(user)
                parts = path.strip("/").split("/")
                if len(parts) >= 3 and parts[:2] == ["api", "runs"]:
                    owner = await asyncio.to_thread(service.store.resource_owner, "run", parts[2])
                    if owner != user.user_id:
                        raise HTTPException(404, "Run not found.")
                if path == "/api/rag/documents" and request.method == "POST":
                    raise HTTPException(403, "Shared corpus publication is restricted to the local ingestion CLI.")

            async def private_send(message: Dict[str, Any]) -> None:
                nonlocal started
                if message["type"] == "http.response.start":
                    started = True
                    headers = list(message.get("headers", []))
                    headers.append((b"cache-control", b"no-store"))
                    message = {**message, "headers": headers}
                await send(message)

            await self.app(scope, receive, private_send)
        except HTTPException as exc:
            if started:
                raise
            await JSONResponse({"detail": exc.detail}, status_code=exc.status_code, headers={"Cache-Control": "no-store"})(scope, receive, send)
        except storage.BUSY_ERRORS:
            if started:
                raise
            record_storage_busy("auth")
            await JSONResponse({"detail": "Account storage is busy. Retry shortly."}, status_code=503, headers={"Cache-Control": "no-store"})(scope, receive, send)
        finally:
            if token is not None:
                current_user.reset(token)


async def _credentials(request: Request) -> Dict[str, str]:
    if request.headers.get("content-type", "").split(";", 1)[0].strip() != "application/json":
        raise HTTPException(415, "Use application/json.")
    async def read() -> bytes:
        body = bytearray()
        async for part in request.stream():
            body.extend(part)
            if len(body) > 4096:
                raise HTTPException(413, "Account request is too large.")
        return bytes(body)
    try:
        body = await asyncio.wait_for(read(), 10)
        value = json.loads(body)
        if not isinstance(value, dict) or set(value) != {"username", "password"} or not all(isinstance(v, str) for v in value.values()):
            raise ValueError()
        return value
    except asyncio.TimeoutError:
        raise HTTPException(408, "Account request timed out.") from None
    except (ValueError, UnicodeError, RecursionError):
        raise HTTPException(422, "Provide username and password as strings.") from None


async def _hash_work(service: AuthService, operation: Callable[[], Any]) -> Any:
    if not service.slots.acquire(blocking=False):
        raise HTTPException(429, "Account service is busy. Retry shortly.")
    def execute() -> Any:
        try:
            return operation()
        finally:
            service.slots.release()
    try:
        future = asyncio.get_running_loop().run_in_executor(None, copy_context().run, execute)
    except BaseException:
        service.slots.release()
        raise
    future.add_done_callback(lambda done: None if done.cancelled() else done.exception())
    try:
        return await asyncio.shield(future)
    except AccountExists:
        raise HTTPException(409, "Username is unavailable.") from None
    except AuthRateLimited:
        raise HTTPException(429, "Too many attempts. Try again later.", headers={"Retry-After": "60"}) from None
    except (ValueError, UnicodeError):
        raise HTTPException(422, "Use a 3-32 character ASCII username and a 12-128 character password.") from None
    except storage.BUSY_ERRORS:
        record_storage_busy("auth")
        raise HTTPException(503, "Account storage is busy. Retry shortly.") from None


async def auth_config(request: Request) -> Dict[str, Any]:
    config = request.app.state.auth_config
    return {"enabled": config.enabled, "registration_enabled": config.allow_registration}


async def register(request: Request) -> JSONResponse:
    if not request.app.state.auth_config.allow_registration:
        raise HTTPException(403, "Self-registration is disabled.")
    service = _service(request)
    values = await _credentials(request)
    address = request.client.host if request.client else "unknown"
    user = await _hash_work(service, lambda: service.register(**values, address=address))
    return JSONResponse({"user": user.public()}, status_code=201, headers={"Cache-Control": "no-store"})


async def login(request: Request) -> JSONResponse:
    service = _service(request)
    values = await _credentials(request)
    address = request.client.host if request.client else "unknown"
    result = await _hash_work(service, lambda: service.login(**values, address=address))
    if result is None:
        raise HTTPException(401, "Invalid username or password.")
    user, token = result
    response = JSONResponse({"user": user.public()}, headers={"Cache-Control": "no-store"})
    response.set_cookie(COOKIE, token, max_age=int(service.session_seconds), httponly=True,
                        secure=request.app.state.auth_config.cookie_secure or request.url.scheme == "https",
                        samesite="strict", path="/")
    return response


async def logout(request: Request) -> JSONResponse:
    service = _service(request)
    await asyncio.to_thread(service.logout, request.cookies.get(COOKIE, ""))
    response = JSONResponse({"logged_out": True}, headers={"Cache-Control": "no-store"})
    response.delete_cookie(COOKIE, path="/", httponly=True, samesite="strict",
                           secure=request.app.state.auth_config.cookie_secure or request.url.scheme == "https")
    return response


async def me(request: Request) -> Dict[str, Any]:
    user = current_user.get()
    if user is None:
        raise HTTPException(401, "Login required.")
    return {"user": user.public()}


def install_auth(app: Any, config: Any) -> None:
    app.state.auth_config = config
    app.state.auth_service = None
    app.add_middleware(AuthenticationMiddleware, enabled=config.enabled)
    for path, endpoint, methods in (
        ("/api/auth/config", auth_config, ["GET"]),
        ("/api/auth/register", register, ["POST"]),
        ("/api/auth/login", login, ["POST"]),
        ("/api/auth/logout", logout, ["POST"]),
        ("/api/auth/me", me, ["GET"]),
    ):
        app.add_api_route(path, endpoint, methods=methods)
