"""Check that server accounting follows owned execution rather than response iteration."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import replace
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect

from agent import AgentGateway, InMemoryCheckpointStore, MockLLM, QueueFull
from agent.async_utils import current_executor, run_in_thread
from agent.metrics import METRICS, MetricsRegistry
from agent.llm_clients import get_default_client_pool
from agent.run_executor import RunExecutor
from agent.state.steering import InMemorySteeringStore
from app import server
from app.config import AgentConfig, ServerConfig
from app.metrics_http import MetricsMiddleware, install_metrics


def _sample(name, **labels):
    return METRICS.sample(name, **labels) or 0


def test_health_uses_cached_model_and_reports_executor_and_queue(monkeypatch):
    def fail():
        raise AssertionError("Health constructed a cached model")

    monkeypatch.setattr(server, "MODEL_NAME", "cached-model")
    monkeypatch.setattr(server, "_build_llm", fail)
    monkeypatch.setattr(server, "GATEWAY", AgentGateway(max_queue=7))
    with RunExecutor(2, name="run", registry=MetricsRegistry()) as pool:
        monkeypatch.setattr(server, "RUN_EXECUTOR", pool)
        payload = asyncio.run(server.health())
    assert payload["model"] == "cached-model"
    assert payload["gateway"]["max_queue"] == 7
    assert payload["executor"] == {"active": 0, "queued": 0, "max_workers": 2}


def test_health_constructs_uncached_model_off_the_event_loop(monkeypatch):
    observed = []

    def build():
        observed.append(threading.current_thread() is threading.main_thread())
        return MockLLM()

    monkeypatch.setattr(server, "MODEL_NAME", None)
    monkeypatch.setattr(server, "_build_llm", build)
    assert asyncio.run(server.health())["model"] == "mock"
    assert observed == [False]


def test_queue_full_maps_to_retryable_service_unavailable():
    exc = server._gateway_http_error(QueueFull("fixture full"))
    assert exc.status_code == 503
    assert exc.headers == {"Retry-After": "1"}
    assert exc.detail == "fixture full"


def test_disabled_gateway_returns_no_ticket(monkeypatch):
    monkeypatch.setattr(server, "GATEWAY", None)
    assert asyncio.run(server._admit()) is None


def test_run_measurement_finishes_exactly_once():
    before = _sample("agent_runs_in_flight", endpoint="run")
    count = _sample("agent_run_duration_seconds", endpoint="run", stop_reason="finished")
    measurement = server._RunMeasurement("run")
    measurement.start()
    measurement.start()
    assert _sample("agent_runs_in_flight", endpoint="run") == before + 1
    threads = [threading.Thread(target=measurement.finish, args=("finished",)) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=2)
        assert not thread.is_alive()
    assert _sample("agent_runs_in_flight", endpoint="run") == before
    assert _sample("agent_run_duration_seconds", endpoint="run", stop_reason="finished") == count + 1


@pytest.mark.parametrize("close_mode", ["unstarted", "asgi_failure", "runtime_failure"])
def test_stream_measurement_finishes_once_even_when_body_fails(monkeypatch, close_mode):
    gateway = AgentGateway(max_concurrency=1)
    monkeypatch.setattr(server, "GATEWAY", gateway)
    monkeypatch.setattr(server, "CHECKPOINT_STORE", InMemoryCheckpointStore())
    monkeypatch.setattr(server, "STEERING_STORE", InMemorySteeringStore())
    monkeypatch.setattr(server, "SKILL_REPOSITORY", None)
    before = _sample("agent_runs_in_flight", endpoint="stream")
    count = _sample("agent_run_duration_seconds", endpoint="stream", stop_reason="interrupted")

    def fail(*args, **kwargs):
        raise ValueError("fixture runtime")

    if close_mode == "runtime_failure":
        monkeypatch.setattr(server, "_plan_run", fail)

    async def check():
        response = await server.stream("hello")
        assert _sample("agent_runs_in_flight", endpoint="stream") == before + 1
        if close_mode == "asgi_failure":
            async def receive():
                await asyncio.Event().wait()

            async def send(message):
                raise OSError("fixture disconnected")

            with pytest.raises((OSError, ClientDisconnect)):
                await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)
        elif close_mode == "runtime_failure":
            assert "event: request_started" in await response.body_iterator.__anext__()
            with pytest.raises(ValueError, match="fixture runtime"):
                await response.body_iterator.__anext__()
        await response.body_iterator.aclose()
        await response.body_iterator.aclose()
        assert gateway.concurrency_guard.available == 1
        assert _sample("agent_runs_in_flight", endpoint="stream") == before
        assert _sample("agent_run_duration_seconds", endpoint="stream", stop_reason="interrupted") == count + 1

    asyncio.run(check())


def test_steered_events_selects_run_pool_for_advances_and_close(monkeypatch):
    observed = []
    with RunExecutor(1, name="run", registry=MetricsRegistry()) as pool:
        monkeypatch.setattr(server, "RUN_EXECUTOR", pool)

        class Agent:
            async def aiter_run(self, task):
                try:
                    assert current_executor() is pool
                    observed.append(await run_in_thread(lambda: threading.current_thread().name))
                    yield "event"
                finally:
                    assert current_executor() is pool
                    observed.append(await run_in_thread(lambda: threading.current_thread().name))

        async def check():
            events = server._steered_events(Agent(), "task", None, None)
            assert await events.__anext__() == "event"
            assert current_executor() is None
            await events.aclose()
            assert current_executor() is None

        asyncio.run(check())
    assert len(observed) == 2
    assert all(name.startswith("run") for name in observed)


@pytest.mark.parametrize("endpoint", ["run", "stream", "resume"])
def test_full_queue_rejects_before_execution_or_checkpoint_claim(monkeypatch, endpoint):
    gateway = AgentGateway(max_queue=1)
    queued = gateway.queue.enqueue("occupied")
    monkeypatch.setattr(server, "GATEWAY", gateway)
    monkeypatch.setattr(server, "STEERING_STORE", InMemorySteeringStore())
    monkeypatch.setattr(server, "SKILL_REPOSITORY", None)

    class Store(InMemoryCheckpointStore):
        def claim(self, *args, **kwargs):
            raise AssertionError("Admission rejection must precede resume claims")

    monkeypatch.setattr(server, "CHECKPOINT_STORE", Store())

    def fail(*args, **kwargs):
        raise AssertionError("Rejected requests cannot execute")

    monkeypatch.setattr(server, "_plan_run", fail)
    before = _sample("agent_runs_in_flight", endpoint=endpoint)

    async def check():
        with pytest.raises(HTTPException) as caught:
            if endpoint == "run":
                await server.run(server.RunRequest(task="hello"))
            elif endpoint == "stream":
                await server.stream("hello")
            else:
                await server.resume_run("unknown")
        assert caught.value.status_code == 503
        assert caught.value.headers["Retry-After"] == "1"

    asyncio.run(check())
    gateway.queue.release(queued)
    assert _sample("agent_runs_in_flight", endpoint=endpoint) == before


@pytest.mark.parametrize("enabled,threads,expected", [(True, None, 6), (False, None, 32), (True, 2, 2)])
@pytest.mark.parametrize("metrics_env", [None, "yes"])
def test_lifespan_sizes_pools_and_resets_resources_after_cleanup_errors(
    monkeypatch, enabled, threads, expected, metrics_env,
):
    config = AgentConfig()
    monkeypatch.setattr(server, "CONFIG", replace(
        config, auth=replace(config.auth, enabled=False),
        gateway=replace(config.gateway, enabled=enabled, max_concurrency=3),
        server=replace(config.server, io_threads=2, execution_threads=threads),
    ))
    if metrics_env is None:
        monkeypatch.delenv("METRICS_ENABLED", raising=False)
    else:
        monkeypatch.setenv("METRICS_ENABLED", metrics_env)
    monkeypatch.setattr(server, "GATEWAY", AgentGateway(max_concurrency=3) if enabled else None)
    registry = MetricsRegistry()
    monkeypatch.setattr(server, "METRICS", registry)
    pools = []

    def executor(max_workers, *, name):
        pool = RunExecutor(max_workers, name=name, registry=registry)
        pools.append(pool)
        return pool

    monkeypatch.setattr(server, "RunExecutor", executor)
    closed = []
    prewarmed = []
    client_pools = []

    class ClientPool:
        def __init__(self, loop):
            self.loop = loop
            client_pools.append(self)

        async def aclose(self, *, close_sync=True):
            assert asyncio.get_running_loop() is self.loop
            assert closed == ["sandbox", "jobs", "checkpoint", "steering", "session"]
            assert pools[1]._shutdown
            self.close_sync = close_sync

    class Supervisor:
        pending_count = 0 if enabled else 1

        def wait_until_idle(self, timeout):
            assert timeout == 5.0
            assert threading.current_thread() is not threading.main_thread()
            return enabled

    def build(tier):
        assert get_default_client_pool() is client_pools[0]
        assert threading.current_thread() is not threading.main_thread()
        prewarmed.append(tier)
        if tier == "fast" and metrics_env is not None:
            raise RuntimeError("fixture prewarm")
        return SimpleNamespace(model="fixture-model")

    monkeypatch.setattr(server, "LLMClientPool", ClientPool)
    monkeypatch.setattr(server, "_CLEANUP_SUPERVISOR", Supervisor())
    monkeypatch.setattr(server, "_build_llm", lambda: build("react"))
    monkeypatch.setattr(server, "_build_fast_llm", lambda: build("fast"))

    class Store:
        def __init__(self, name, fail=False):
            self.name, self.fail = name, fail

        def close(self):
            closed.append(self.name)
            if self.fail:
                raise OSError("fixture cleanup")

    for name in ("_start_sandbox", "_start_skills", "_start_rag", "_start_memory", "_migrate_checkpoint_users"):
        monkeypatch.setattr(server, name, lambda: None)
    for name in (
        "MEMORY_MANAGER", "RAG_REPOSITORY", "RAG_EMBEDDINGS", "RAG_PIPELINE", "RAG_INGESTION",
        "MCP_MANAGER", "SESSION_STORE", "CHECKPOINT_STORE", "EXPERIENCE_SERVICE", "JOB_RUNNER",
        "SKILL_REPOSITORY", "RUN_EXECUTOR", "LOOP_MONITOR", "MODEL_NAME",
    ):
        monkeypatch.setattr(server, name, None)
    monkeypatch.setattr(server, "SANDBOX_MANAGER", Store("sandbox", fail=True))
    monkeypatch.setattr(server, "_start_session_store", lambda: Store("session"))
    monkeypatch.setattr(server, "_start_experience", lambda: None)
    monkeypatch.setattr(server, "_start_jobs", lambda: (Store("jobs"), Store("checkpoint")))
    monkeypatch.setattr(server.storage, "build_steering_store", lambda: Store("steering"))
    monkeypatch.setattr(server, "_fetch_mcp_enabled", lambda: False)

    async def check():
        async with server.lifespan(FastAPI()):
            assert prewarmed == ["react", "fast"]
            assert server.MODEL_NAME == ("fixture-model" if metrics_env is None else None)
            assert server.LLM_CLIENT_POOL is client_pools[0]
            assert server.RUN_EXECUTOR.max_workers == expected
            assert pools[0].max_workers == 2
            assert (await asyncio.to_thread(lambda: threading.current_thread().name)).startswith("io")
            assert (server.LOOP_MONITOR is not None) == (metrics_env is not None)
            assert ("agent_gateway_free_slots" in registry.render()) == enabled
        assert server.RUN_EXECUTOR is server.LOOP_MONITOR is server.MODEL_NAME is None
        assert server.LLM_CLIENT_POOL is get_default_client_pool() is None
        assert client_pools[0].close_sync == enabled
        assert "agent_gateway_free_slots" not in registry.render()
        assert "agent_gateway_queued" not in registry.render()
        with pytest.raises(RuntimeError):
            pools[1].submit(lambda: None)
        # The event loop, not lifespan, still owns the default executor.
        assert await asyncio.to_thread(lambda: "still available") == "still available"

    asyncio.run(check())
    assert closed == ["sandbox", "jobs", "checkpoint", "steering", "session"]


@pytest.mark.parametrize("endpoint", ["run", "resume"])
def test_cancelled_execution_keeps_measurement_and_ticket_until_run_thread_exits(monkeypatch, endpoint):
    from agent.execution_control import ExecutionControl, use_execution_control
    from agent.multi_agent.orchestrator import ROOT_BUDGET_CHECKPOINT_KEY
    from agent.state.checkpoints import RunCheckpoint
    from agent.token_budget import TokenBudget

    gateway = AgentGateway(max_concurrency=1)
    monkeypatch.setattr(server, "GATEWAY", gateway)
    store = InMemoryCheckpointStore()
    store.save(RunCheckpoint("fixture", "task", {ROOT_BUDGET_CHECKPOINT_KEY: TokenBudget(5000).snapshot()}))
    monkeypatch.setattr(server, "CHECKPOINT_STORE", store)
    entered, allowed, exited = threading.Event(), threading.Event(), threading.Event()
    control = ExecutionControl(None, threading.Event())
    observed = []

    def execute(*args, **kwargs):
        observed.append(threading.current_thread().name)
        entered.set()
        try:
            assert allowed.wait(3)
            control.check()
        finally:
            exited.set()

    monkeypatch.setattr(server, "_plan_run", lambda task: server.RunPlan(server.Route.REACT, task, task, False))
    monkeypatch.setattr(server, "_build_leader_runtime", lambda *args, **kwargs: (
        SimpleNamespace(run_leader=execute), SimpleNamespace(),
    ))
    monkeypatch.setattr(server, "close_worker_runtime", lambda *args, **kwargs: [])
    before = _sample("agent_runs_in_flight", endpoint=endpoint)
    count = _sample("agent_run_duration_seconds", endpoint=endpoint, stop_reason="cancelled")
    with RunExecutor(1, name="run", registry=MetricsRegistry()) as pool:
        monkeypatch.setattr(server, "RUN_EXECUTOR", pool)

        async def check():
            with use_execution_control(control):
                task = asyncio.create_task(
                    server.run(server.RunRequest(task="hello")) if endpoint == "run"
                    else server.resume_run("fixture")
                )
            try:
                assert await asyncio.to_thread(entered.wait, 2)
                for _ in range(2):
                    task.cancel()
                    await asyncio.sleep(0.01)
                    assert not task.done()
                    assert gateway.concurrency_guard.available == 0
                    assert _sample("agent_runs_in_flight", endpoint=endpoint) == before + 1
                assert not exited.is_set()
            finally:
                allowed.set()
                with pytest.raises(asyncio.CancelledError):
                    await task
            assert exited.is_set()
            assert gateway.concurrency_guard.available == 1
            assert _sample("agent_runs_in_flight", endpoint=endpoint) == before
            assert _sample("agent_run_duration_seconds", endpoint=endpoint, stop_reason="cancelled") == count + 1

        try:
            asyncio.run(check())
        finally:
            allowed.set()
    assert len(observed) == 1 and observed[0].startswith("run")


@pytest.mark.parametrize("config_enabled,env", [(False, None), (True, None), (False, "yes"), (False, "TRUE"), (False, "1")])
def test_http_metrics_installation_and_content_type(monkeypatch, config_enabled, env):
    monkeypatch.delenv("METRICS_TOKEN", raising=False)
    monkeypatch.delenv("METRICS_ENABLED", raising=False)
    if env is not None:
        monkeypatch.setenv("METRICS_ENABLED", env)
    app = FastAPI()
    install_metrics(app, ServerConfig(metrics_enabled=config_enabled))
    enabled = config_enabled or env is not None
    assert any(item.cls is MetricsMiddleware for item in app.user_middleware) == enabled
    with TestClient(app) as client:
        response = client.get("/metrics")
    assert response.status_code == (200 if enabled else 404)
    if enabled:
        assert response.headers["content-type"].startswith("text/plain; version=0.0.4")
        assert "agent_http_requests_total" not in response.text or 'route="/metrics"' not in response.text


def test_metrics_bearer_token_is_separate_from_account_auth(monkeypatch):
    from app.auth import install_auth

    monkeypatch.setenv("METRICS_TOKEN", "scrape-secret")
    app = FastAPI()
    install_auth(app, AgentConfig().auth)
    install_metrics(app, ServerConfig(metrics_enabled=True))
    with TestClient(app) as client:
        for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": "scrape-secret"}):
            response = client.get("/metrics", headers=headers)
            assert response.status_code == 401
            assert response.headers["www-authenticate"] == "Bearer"
        assert client.get("/metrics", headers={"Authorization": "Bearer scrape-secret"}).status_code == 200


def test_http_metrics_use_route_templates_and_record_errors(monkeypatch):
    monkeypatch.delenv("METRICS_TOKEN", raising=False)
    app = FastAPI()
    install_metrics(app, ServerConfig(metrics_enabled=True))

    @app.get("/fixture/{run_id}")
    async def fixture(run_id: str):
        return {"run_id": run_id}

    @app.get("/failure")
    async def failure():
        raise ValueError("fixture")

    labels = dict(method="GET", route="/fixture/{run_id}", status="200")
    before = _sample("agent_http_requests_total", **labels)
    error_labels = dict(method="GET", route="/failure", status="500")
    errors = _sample("agent_http_requests_total", **error_labels)
    unmatched = _sample("agent_http_requests_total", method="GET", route="unmatched", status="404")
    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.get("/fixture/a").status_code == 200
        assert client.get("/fixture/b").status_code == 200
        assert client.get("/missing").status_code == 404
        assert client.get("/failure").status_code == 500
    assert _sample("agent_http_requests_total", **labels) == before + 2
    assert _sample("agent_http_requests_total", **error_labels) == errors + 1
    assert _sample("agent_http_requests_total", method="GET", route="unmatched", status="404") == unmatched + 1
    assert METRICS.sample("agent_http_requests_total", method="GET", route="/fixture/a", status="200") is None


def test_http_metrics_forward_stream_messages_immediately_without_reading_body():
    messages = [
        {"type": "http.response.start", "status": 200, "headers": []},
        {"type": "http.response.body", "body": b"event: token\ndata: first\n\n", "more_body": True},
        {"type": "http.response.body", "body": b"event: done\n\n", "more_body": False},
    ]
    received = []
    labels = dict(method="GET", route="/stream-fixture", status="200")
    before = _sample("agent_http_request_seconds", **labels)

    async def app(scope, receive, send):
        scope["route"] = SimpleNamespace(path="/stream-fixture")
        for message in messages:
            await send(message)
            assert received[-1] is message
            assert _sample("agent_http_request_seconds", **labels) == before

    async def receive():
        raise AssertionError("Middleware must not consume the body")

    async def send(message):
        received.append(message)

    asyncio.run(MetricsMiddleware(app)({"type": "http", "path": "/stream-fixture", "method": "GET"}, receive, send))
    assert received == messages
    assert _sample("agent_http_request_seconds", **labels) == before + 1


def test_storage_busy_counters_cover_auth_and_sandbox_503_paths(monkeypatch):
    import sqlite3
    from agent.auth import current_user
    from app import auth, sandbox
    from starlette.requests import Request

    before = {name: _sample("agent_storage_busy_total", component=name) for name in ("auth", "sandbox")}

    def busy(*args, **kwargs):
        raise sqlite3.OperationalError("fixture locked")

    async def check():
        service = SimpleNamespace(slots=threading.BoundedSemaphore(1))
        with pytest.raises(HTTPException) as caught:
            await auth._hash_work(service, busy)
        assert caught.value.status_code == 503
        assert service.slots.acquire(blocking=False)
        service.slots.release()
        app = FastAPI()
        app.state.auth_service = SimpleNamespace(authenticate=busy)
        scope = {"type": "http", "path": "/api/tools", "method": "GET", "headers": [],
                 "scheme": "http", "server": ("testserver", 80), "query_string": b"", "app": app}
        sent = []

        async def send(message):
            sent.append(message)

        async def unreachable(*args):
            raise AssertionError("Busy auth must not enter the route")

        await auth.AuthenticationMiddleware(unreachable)(scope, unreachable, send)
        assert sent[0]["status"] == 503

        manager = SimpleNamespace(max_input_bytes=1024, execution_seconds=1, execute=busy)
        sandbox.install_sandbox(app, lambda: manager)
        endpoint = next(route.endpoint for route in app.routes if route.path == "/api/sandbox/execute")
        body = b'{"operation":"fixture","arguments":{}}'

        async def receive():
            return {"type": "http.request", "body": body, "more_body": False}

        request = Request(dict(scope, path="/api/sandbox/execute", method="POST"), receive)
        token = current_user.set(SimpleNamespace(user_id="fixture"))
        try:
            with pytest.raises(HTTPException) as caught:
                await endpoint(request)
            assert caught.value.status_code == 503
        finally:
            current_user.reset(token)

    asyncio.run(check())
    assert _sample("agent_storage_busy_total", component="auth") == before["auth"] + 2
    assert _sample("agent_storage_busy_total", component="sandbox") == before["sandbox"] + 1
