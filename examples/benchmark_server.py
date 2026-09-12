"""Exercise real local HTTP routes with an isolated fake model provider.

Each variant runs in its own process on an ephemeral loopback port. No user
service, account database, model API, OCR endpoint, or execution sandbox is used.
Optional RAG reads a copy of the real corpus and cached document vectors, with
deterministic cached query vectors. This is bounded concurrency sampling, not
a claim about production capacity or answer quality.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import httpx
import uvicorn
from fastapi import FastAPI, Request

from benchmark_retrieval import FixedCachedEmbeddings, copy_database, corpus_fingerprint, percentile, source_fingerprints


ROOT = Path(__file__).resolve().parents[1]
PASSWORD = "benchmark-only-password"
HEADERS = {"X-Requested-With": "AgentPlayground"}


def serve_app(args: argparse.Namespace) -> None:
    # The benchmark deliberately never imports deployment .env settings.
    import dotenv
    dotenv.load_dotenv = lambda *values, **options: False
    for key in list(os.environ):
        if key.startswith(("ENABLE_", "DEEPSEEK_", "BAILIAN_", "RAG_", "OPENAI_", "CUBE", "SANDBOX_")):
            os.environ.pop(key, None)
    os.environ["ENABLE_SANDBOX"] = "0"
    os.environ["ENABLE_LOCAL_CLI"] = "0"
    os.environ["ENABLE_LOCAL_FILE_TOOLS"] = "0"
    os.environ["AGENT_CONFIG_PATH"] = str(args.configuration)
    sys.path.insert(0, str(args.code_root))
    from agent.auth import AuthService, InMemoryAuthStore, SQLiteAuthStore
    from agent.llm import OpenAILLM
    from agent.memory.session import InMemorySessionStore, SQLiteSessionStore
    from agent.retry import RetryPolicy
    from app import server

    auth_store = SQLiteAuthStore(str(args.ready_file.parent / "auth.sqlite")) if args.sqlite_state else InMemoryAuthStore()
    service = AuthService(auth_store)
    service.provision("benchalice", PASSWORD)
    service.provision("benchbob", PASSWORD)
    server.app.state.auth_service = service
    server.SESSION_STORE = (SQLiteSessionStore(str(args.ready_file.parent / "sessions.sqlite"))
                            if args.sqlite_state else InMemorySessionStore())
    server.RAG_PIPELINE = None
    server.MEMORY_MANAGER = None
    server.SKILL_REPOSITORY = None
    server.JOB_RUNNER = None
    model = OpenAILLM(
        model="benchmark-fixed-model", base_url=args.provider_url,
        api_key="benchmark-only", retry_policy=RetryPolicy(max_attempts=1),
    )
    server._build_llm = lambda: model
    server._build_fast_llm = lambda: model
    server._build_worker_llm = lambda: model
    corpus_identity = None
    if args.corpus:
        from agent.rag.pipeline import RAGPipeline
        from agent.rag.repository import SQLiteRAGRepository
        from agent.rag.retrieval import BM25Retriever, DenseRetriever
        copied = args.ready_file.parent / "rag.sqlite"
        copy_database(args.corpus, copied)
        repository = SQLiteRAGRepository(copied)
        chunks = repository.active_chunks()
        embeddings = FixedCachedEmbeddings(args.cache, chunks, args.namespace)
        if args.variant == "optimized":
            from agent.rag.fts import SQLiteFTS5BM25Retriever
            from agent.state.faiss_store import FaissVectorStore
            sparse = SQLiteFTS5BM25Retriever(repository)
            dense = DenseRetriever(repository, embeddings, FaissVectorStore())
        else:
            sparse = BM25Retriever(repository)
            dense = DenseRetriever(repository, embeddings)
        sparse.rebuild()
        dense.rebuild()
        server.RAG_PIPELINE = RAGPipeline(repository, sparse, dense)
        server.RAG_REPOSITORY = repository
        server.RAG_EMBEDDINGS = embeddings
        corpus_identity = {"active_child_chunks": len(chunks), "dimension": embeddings.dimension,
                           "fingerprint": embeddings.fingerprint,
                           "payload_fingerprint": corpus_fingerprint(repository._connection)}

    loaded_sources = source_fingerprints([
        "app/server.py", "app/tenancy.py", "app/rag_backends.py", "agent/rag/fts.py",
        "agent/rag/retrieval.py", "agent/rag/repository.py", "agent/rag/sqlite_search.py",
        "agent/state/faiss_store.py", "agent/state/store.py",
    ], root=args.code_root)

    @server.app.get("/__benchmark__/metrics")
    async def metrics() -> Dict[str, Any]:
        return {"process_cpu_seconds": time.process_time(), "threads": threading.active_count(),
                "rag": corpus_identity, "loaded_source_sha256": loaded_sources,
                "auth_and_session_storage": "temporary SQLite files" if args.sqlite_state else "in memory",
                "gateway_available": server.GATEWAY.concurrency_guard.available if server.GATEWAY else None}

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(128)
    args.ready_file.write_text(json.dumps({"port": listener.getsockname()[1]}), encoding="utf-8")
    app_server = uvicorn.Server(uvicorn.Config(server.app, log_level="error", lifespan="off"))
    app_server.run(sockets=[listener])


class LocalProvider:
    def __init__(self, delay_seconds: float) -> None:
        self.delay_seconds = delay_seconds
        self.calls = 0
        self.active = 0
        self.maximum_active = 0
        self.app = FastAPI()

        @self.app.post("/v1/chat/completions")
        async def complete(request: Request) -> Dict[str, Any]:
            body = await request.json()
            self.calls += 1
            self.active += 1
            self.maximum_active = max(self.maximum_active, self.active)
            try:
                await asyncio.sleep(self.delay_seconds)
                user_text = next((message.get("content", "") for message in reversed(body.get("messages", []))
                                  if message.get("role") == "user"), "")
                answer = "Benchmark completion. " + user_text[:80]
                return {"id": "benchmark-completion", "object": "chat.completion", "created": 0,
                        "model": "benchmark-fixed-model",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": answer},
                                     "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 32, "completion_tokens": 12, "total_tokens": 44}}
            finally:
                self.active -= 1

    def __enter__(self) -> "LocalProvider":
        self.socket = socket.socket()
        self.socket.bind(("127.0.0.1", 0))
        self.socket.listen(128)
        self.url = f"http://127.0.0.1:{self.socket.getsockname()[1]}/v1"
        self.server = uvicorn.Server(uvicorn.Config(self.app, log_level="error", lifespan="off"))
        self.thread = threading.Thread(target=self.server.run, kwargs={"sockets": [self.socket]}, daemon=True)
        self.thread.start()
        deadline = time.monotonic() + 10
        while not self.server.started and time.monotonic() < deadline:
            time.sleep(0.02)
        if not self.server.started:
            raise RuntimeError("Local fake provider failed to start.")
        return self

    def __exit__(self, *error: Any) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=5)
        self.socket.close()


def baseline_source(revision: str, directory: Path) -> None:
    archive = subprocess.check_output(
        ["git", "archive", revision, "agent", "app", "config", "skills"], cwd=ROOT,
    )
    directory.mkdir()
    with tarfile.open(fileobj=io.BytesIO(archive)) as tree:
        tree.extractall(directory, filter="data")


async def wait_ready(process: subprocess.Popen, ready: Path) -> str:
    deadline = time.monotonic() + 60
    async with httpx.AsyncClient(trust_env=False) as client:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError("Benchmark app exited before readiness; inspect its local log.")
            if ready.exists():
                base_url = "http://127.0.0.1:" + str(json.loads(ready.read_text(encoding="utf-8"))["port"])
                try:
                    response = await client.get(base_url + "/api/health", timeout=0.5)
                    if response.status_code == 200:
                        return base_url
                except httpx.HTTPError:
                    pass
            await asyncio.sleep(0.05)
    raise RuntimeError("Benchmark app did not become ready within 60 seconds.")


async def sample_variant(process: subprocess.Popen, ready: Path, args: argparse.Namespace,
                         provider: LocalProvider) -> Dict[str, Any]:
    base_url = await wait_ready(process, ready)
    result: Dict[str, Any] = {"loads": []}
    limits = httpx.Limits(max_connections=max(args.loads) + 4, max_keepalive_connections=max(args.loads) + 4)
    async with httpx.AsyncClient(base_url=base_url, trust_env=False, limits=limits,
                                timeout=args.request_timeout, headers=HEADERS) as alice, \
            httpx.AsyncClient(base_url=base_url, trust_env=False, headers=HEADERS, timeout=args.request_timeout) as bob:
        for client, username in ((alice, "benchalice"), (bob, "benchbob")):
            login = await client.post("/api/auth/login", json={"username": username, "password": PASSWORD})
            if login.status_code != 200:
                raise RuntimeError("Isolated benchmark account login failed.")
        marker = "benchmark-alice-private-marker"
        first = await alice.post("/api/run", json={"task": marker, "conversation_id": "shared-name"})
        own = await alice.get("/api/conversations/shared-name")
        other = await bob.get("/api/conversations/shared-name")
        result["http_identity_checks"] = {
            "run_success": first.status_code == 200,
            "owner_can_read": marker in own.text,
            "other_user_cannot_read": marker not in other.text,
        }
        if not all(result["http_identity_checks"].values()):
            raise RuntimeError("HTTP identity isolation check failed.")
        for _ in range(args.warmup_requests):
            warmed = await alice.post("/api/run", json={"task": "diabetes treatment blood pressure", "max_steps": 2})
            if warmed.status_code != 200:
                raise RuntimeError("HTTP benchmark warmup did not complete successfully.")
        result["runtime"] = (await alice.get("/__benchmark__/metrics")).json()
        for concurrency in args.loads:
            outcomes: List[Dict[str, Any]] = []
            started_cpu = (await alice.get("/__benchmark__/metrics")).json()["process_cpu_seconds"]
            calls_before = provider.calls
            provider.maximum_active = provider.active
            start = time.perf_counter()

            async def request(index: int) -> None:
                before = time.perf_counter()
                try:
                    response = await alice.post("/api/run", json={
                        "task": "diabetes treatment blood pressure",
                        "conversation_id": f"load-{concurrency}-{index}", "max_steps": 2,
                    })
                    outcome: Dict[str, Any] = {"status": response.status_code}
                    if response.status_code == 200:
                        body = response.json()
                        outcome["answer_present"] = bool(body.get("answer"))
                except httpx.TimeoutException:
                    outcome = {"status": "timeout"}
                except httpx.HTTPError as error:
                    outcome = {"status": "transport_error", "error_type": type(error).__name__}
                outcome["latency_ms"] = (time.perf_counter() - before) * 1000
                outcomes.append(outcome)

            request_count = max(concurrency, args.requests_per_level)

            async def closed_loop_worker(lane: int) -> None:
                for index in range(lane, request_count, concurrency):
                    await request(index)

            await asyncio.gather(*(closed_loop_worker(lane) for lane in range(concurrency)))
            elapsed = time.perf_counter() - start
            end_metrics = (await alice.get("/__benchmark__/metrics")).json()
            counts = Counter(str(outcome["status"]) for outcome in outcomes)
            successful = [outcome["latency_ms"] for outcome in outcomes if outcome["status"] == 200]
            result["loads"].append({
                "concurrency": concurrency, "requests": len(outcomes), "status_counts": dict(counts),
                "successes": counts["200"], "rate_limited_429": counts["429"],
                "unavailable_503": counts["503"], "timeouts": counts["timeout"],
                "wall_seconds": elapsed, "server_cpu_seconds": end_metrics["process_cpu_seconds"] - started_cpu,
                "successful_requests_per_second": counts["200"] / max(elapsed, 1e-9),
                "success_p50_ms": percentile(successful, 0.5), "success_p95_ms": percentile(successful, 0.95),
                "provider_calls": provider.calls - calls_before, "max_simultaneous_provider_calls": provider.maximum_active,
                "gateway_available_after": end_metrics["gateway_available"], "outcomes": outcomes,
            })
            print(json.dumps({"variant": process.args[process.args.index("--variant") + 1],
                              "concurrency": concurrency, "status_counts": dict(counts),
                              "success_p95_ms": percentile(successful, 0.95)}), flush=True)
            # Separate the configured one-second admission windows.
            await asyncio.sleep(1.05)
    return result


def run(args: argparse.Namespace) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "schema_version": 1, "baseline_ref": args.baseline_ref,
        "working_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "python": platform.python_version(), "platform": platform.platform(),
        "logical_cpu_count": os.cpu_count(),
        "optimized_source_sha256": source_fingerprints([
            "app/server.py", "app/tenancy.py", "app/rag_backends.py", "agent/rag/fts.py",
            "agent/rag/retrieval.py", "agent/rag/repository.py", "agent/state/faiss_store.py",
        ]),
        "rag_enabled": bool(args.corpus), "fake_provider_delay_ms": args.provider_delay * 1000,
        "auth_and_session_storage": "temporary SQLite files" if args.sqlite_state else "in memory",
        "profile": {"concurrency": args.loads, "requests_per_level": args.requests_per_level,
                    "arrival_model": "closed loop, each client sends its next request after completion",
                    "warmup_requests": args.warmup_requests, "request_timeout_seconds": args.request_timeout,
                    "gateway_max_concurrency": 8, "rate_limit_per_second": 100, "queue_timeout_seconds": args.queue_timeout},
        "limitations": [
            "Real loopback HTTP and app routes, with a fake model response and no live model quality/cost/latency measurement.",
            "Router, durable memory, jobs, OCR, CLI, external sandboxes, and deployment startup integrations are disabled.",
            "No Worker is spawned; RAG uses HeuristicReranker, excluding the extra model calls of ENABLE_LLM_RERANKER=1.",
            ("Authentication/session storage uses temporary SQLite files; real scrypt login happens before timed samples."
             if args.sqlite_state else "Authentication/session storage is in memory; real scrypt login happens before timed samples."),
            "The app uses a shared OpenAI client pointed at the fake endpoint; per-request client construction is excluded.",
            "Optional RAG uses the real corpus copy with fixed cached query vectors; no remote embedding calls.",
            "Finite closed-loop samples do not establish long-duration stability or production capacity.",
        ], "variants": {},
    }
    with tempfile.TemporaryDirectory(prefix="agent-http-benchmark-") as temporary, LocalProvider(args.provider_delay) as provider:
        directory = Path(temporary)
        baseline = directory / "baseline"
        if not args.optimized_only:
            baseline_source(args.baseline_ref, baseline)
        current = directory / "current"
        current.mkdir()
        for name in ("agent", "app", "config", "skills"):
            shutil.copytree(ROOT / name, current / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        if args.corpus:
            snapshot = directory / "source.sqlite"
            copy_database(args.corpus, snapshot)
        configuration = directory / "agent.yaml"
        configuration.write_text(
            "auth:\n  enabled: true\n  allow_registration: false\n"
            "router:\n  enabled: false\n"
            "models:\n  react:\n    provider: mock\n  fast:\n    provider: mock\n"
            "gateway:\n  enabled: true\n  max_concurrency: 8\n  rate_limit: 100\n"
            f"  rate_window_seconds: 1.0\n  queue_timeout_seconds: {args.queue_timeout}\n",
            encoding="utf-8",
        )
        variants = ["reference"] if args.baseline_only else (["optimized"] if args.optimized_only else ["reference", "optimized"])
        for variant in variants:
            local = directory / variant
            local.mkdir()
            ready = local / "ready.json"
            command = [sys.executable, str(Path(__file__).resolve()), "--serve-app", "--variant", variant,
                       "--code-root", str(baseline if variant == "reference" else current),
                       "--ready-file", str(ready), "--configuration", str(configuration), "--provider-url", provider.url]
            if args.corpus:
                command.extend(["--corpus", str(snapshot), "--cache", str(args.cache.resolve())])
            if args.namespace:
                command.extend(["--namespace", args.namespace])
            if args.sqlite_state:
                command.append("--sqlite-state")
            env = dict(os.environ)
            env["PYTHONUTF8"] = "1"
            env["PYTHON_DOTENV_DISABLED"] = "1"
            log_path = local / "server.log"
            with log_path.open("w", encoding="utf-8") as log:
                process = subprocess.Popen(command, cwd=local, env=env, stdout=log, stderr=log,
                                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                try:
                    report["variants"][variant] = asyncio.run(sample_variant(process, ready, args, provider))
                except Exception:
                    # Logs contain synthetic inputs only, but retain just the useful tail.
                    log.flush()
                    print(log_path.read_text(encoding="utf-8")[-6000:], file=sys.stderr)
                    raise
                finally:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5)
        identities = [variant["runtime"]["rag"] for variant in report["variants"].values()]
        if any(identity != identities[0] for identity in identities):
            raise ValueError("HTTP variants did not use identical corpus vectors.")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", default="97fea19")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--baseline-only", action="store_true")
    selection.add_argument("--optimized-only", action="store_true")
    parser.add_argument("--sqlite-state", action="store_true")
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--namespace")
    parser.add_argument("--loads", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    parser.add_argument("--requests-per-level", type=int, default=32)
    parser.add_argument("--warmup-requests", type=int, default=2)
    parser.add_argument("--provider-delay", type=float, default=0.05)
    parser.add_argument("--queue-timeout", type=float, default=2.0)
    parser.add_argument("--request-timeout", type=float, default=20.0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--serve-app", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--variant", choices=["reference", "optimized"], help=argparse.SUPPRESS)
    parser.add_argument("--code-root", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--ready-file", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--configuration", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--provider-url", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.serve_app:
        serve_app(args)
        return
    if bool(args.corpus) != bool(args.cache):
        parser.error("Provide both --corpus and --cache for RAG, or neither.")
    if not args.output or not args.loads or any(not 1 <= value <= 128 for value in args.loads):
        parser.error("Specify --output and concurrency values between 1 and 128.")
    if not 1 <= args.requests_per_level <= 128 or not 0 <= args.warmup_requests <= 5:
        parser.error("Use 1-128 requests per level and 0-5 warmup requests.")
    if not 0 <= args.provider_delay <= 1 or not 0.1 <= args.queue_timeout <= 30:
        parser.error("Use 0-1 second provider delay and 0.1-30 second queue timeout.")
    if not 2 <= args.request_timeout <= 60:
        parser.error("Request timeout must be between 2 and 60 seconds.")
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "rag_enabled": result["rag_enabled"],
                      "variants": list(result["variants"])}))


if __name__ == "__main__":
    main()
