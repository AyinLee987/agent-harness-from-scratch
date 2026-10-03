"""FastAPI server for the ReAct agent — sync + SSE streaming endpoints.

Start with (from the repo root)::

    uvicorn app.server:app --reload --host 0.0.0.0 --port 8000

Endpoints
---------
``POST /api/run``         —  non-streaming agent run, returns full result as JSON.
``GET  /api/stream``      —  SSE endpoint: streams think/tool_call/tool_result/answer
                             events in real time.  Pass ``task`` as a query param.
``GET  /api/health``      —  health check with model info.
``GET  /api/tools``       —  list registered tools (schemas).
"""

from __future__ import annotations

import asyncio
import base64
import hmac
import json
import logging
import math
import os
import sys
import math
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import replace
from enum import Enum
from pathlib import Path as _Path
from typing import Any, AsyncGenerator, Dict, List, Optional, Sequence, Tuple

# This module lives at <repo root>/app/server.py — one level below the repo
# root, where the `agent` package lives. Put the repo root on sys.path before
# anything below imports `agent`, so this works whether it's launched as
# `uvicorn app.server:app`, `python app/server.py`, or a debugger pointed
# straight at this file (none of which reliably put the repo root there on
# their own the way `python -m app.server` would).
_REPO_ROOT = _Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
# Only needed for the opt-in tool_scaling_kit import in build_registry() below
# (bare `tool_scaling_kit` / `tool_scaling_verbose_kit`, matching how the
# examples/tool_scaling_*.py scripts import each other) — harmless to add
# unconditionally since it's just a sys.path entry, not an import.
_EXAMPLES_DIR = str(_REPO_ROOT / "examples")
if _EXAMPLES_DIR not in sys.path:
    sys.path.insert(0, _EXAMPLES_DIR)

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, HTTPException, Query, Request
from app.ocr import upload_image
from app.attachments import UploadedMessage, prepare_upload_message
from app.attachment_context import AttachmentContextProvider, attachment_task, SANDBOX_FILE_INSTRUCTIONS
from app import storage
from app.auth import install_auth
from app.metrics_http import install_metrics
from app.tenancy import UserJobRunner, conversation_key, memory_subject
from app.experience import install_experience
from app.sandbox import install_sandbox
from agent.auth import AuthService, current_user
from agent.sandbox import (
    SANDBOX_TOOL_NAMES, CubeSandboxProvider, SandboxManager,
    create_sandbox_tools,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel
from pydantic import Field, StrictInt

from agent import (
    AdmissionTicket,
    AgentGateway,
    AgentRegistry,
    AgentSpec,
    AgentResult,
    BaseLLM,
    ContextCompressor,
    ContextProvider,
    DIRECT_SYSTEM_PROMPT,
    GatewayError,
    InMemoryCheckpointStore,
    CheckpointStore,
    JobBudget,
    JobRunner,
    LongRunningTool,
    RunCheckpoint,
    create_job_tools,
    LexicalToolSelector,
    LLMQueryRouter,
    MultiAgentRunResult,
    QueueFull,
    QueueTimeout,
    RateLimitExceeded,
    Route,
    RunPlan,
    wants_escalation,
    DeepSeekLLM,
    ExplicitRequestMemoryExtractor,
    FatalToolError,
    MemoryManager,
    MemoryStatus,
    MockLLM,
    MultiAgentOrchestrator,
    LocalToolConfig,
    BM25Retriever,
    CitationCounter,
    DenseRetriever,
    DocumentStatus,
    LLMQueryDecomposer,
    LLMReranker,
    MedicalParentChildChunker,
    OpenAICompatibleEmbeddingProvider,
    InMemorySessionStore,
    RAGContextProvider,
    RAGIngestionService,
    RAGPipeline,
    SessionContextProvider,
    SessionMemoryStore,
    create_rag_search_tool,
    create_local_tools,
    ReActAgent,
    RunBudget,
    ToolOutputGuard,
    ToolRegistry,
    UserLimitExceeded,
    RequestLoggingMiddleware,
    bind_log_context,
    configure_logging,
    get_logger,
    log_event,
    tool,
)
from agent.async_utils import run_in_thread, use_executor
from agent.execution_control import ExecutionCancelled, get_execution_control
from agent.loop_monitor import EventLoopLagMonitor
from agent.llm_clients import LLMClientPool, set_default_client_pool
from agent.metrics import METRICS
from agent.provider_gate import ProviderGate
from agent.run_executor import RunExecutor
from agent.experience.context import ExperienceContextProvider
from agent.experience.outcomes import is_limit_stop, limit_feedback_message
from agent.experience.service import ExperienceService
from agent.memory.dictionary import SemanticDictionary
from agent.memory.errors import MemoryNotFoundError, MemoryProtectedError
from agent.memory.models import MemoryCandidate, MemoryProposal, MemoryRecord, RunCompletedEvent
from agent.mcp.tool import MCPTool
from agent.skills import (
    FileSkillRepository,
    SkillContextProvider,
    SkillRepository,
    SkillSelectionError,
    SkillToolExecution,
    create_skill_tools,
    resolve_skill_selection,
)
from agent.tool_execution import BoundedToolExecution
from agent.trigger.events import (
    ERROR,
    RAG_COMPLETED,
    REFLECTION,
    RUN_COMPLETED,
    SUSPENDED,
    TEXT,
    THINK_COMPLETED,
    THINK_STARTED,
    TOOL_COMPLETED,
    TOOL_STARTED,
)
from agent.trigger.react_loop import SUSPENDED_STOP_REASON
from app.config import ModelConfig, load_agent_config, retry_policy
from app.citations import build_citation_snapshot
from app.request_lifetime import RequestCancellationMiddleware
from app.run_recovery import RequestRun
from agent.state.checkpoints import RunStatus
from agent.state.steering import (
    InMemorySteeringStore, Steering, SteeringClosedError, SteeringNotFoundError,
    SteeringOwnershipError, SteeringStore, use_steering,
)
from agent.multi_agent.orchestrator import ROOT_BUDGET_CHECKPOINT_KEY
from app.streaming import OwnedStreamingResponse, StreamLifetime
from app.worker_cleanup import _CLEANUP_SUPERVISOR, close_worker_runtime

configure_logging()
logger = get_logger("server")

# Leader/Worker run-tuning knobs (step/token budgets, delegation limits,
# retry/loop-detection behavior, session windowing) -- see config/agent.yaml
# and app/config.py. Loaded once at import time; edit the YAML and restart
# to pick up changes. AGENT_CONFIG_PATH points at a different file.
CONFIG = load_agent_config()
SANDBOX_MANAGER: Optional[SandboxManager] = None
RUN_EXECUTOR: Optional[RunExecutor] = None
LLM_CLIENT_POOL: Optional[LLMClientPool] = None
LOOP_MONITOR: Optional[EventLoopLagMonitor] = None
MODEL_NAME: Optional[str] = None

# Keep cancelled executions charged across request-scoped orchestrators until
# they really stop, including when HTTP admission control is disabled.
WORKER_CAPACITY = threading.BoundedSemaphore(
    max(1, CONFIG.gateway.max_concurrency) * CONFIG.run_budget.max_subagents
)

# Deadline/retry policy for every provider call this process makes -- see
# config/agent.yaml's `retry:` section and agent/retry.py for why the SDK
# defaults (600s, two blind retries) are not acceptable here.
RETRY_POLICY = retry_policy(CONFIG.retry)
PROVIDER_GATES = {
    "react": ProviderGate("react", CONFIG.models.react.limits.to_limits("react")),
    "fast": ProviderGate("fast", CONFIG.models.fast.limits.to_limits("fast")),
}

# Process-wide admission control. `None` when config/agent.yaml sets
# `gateway.enabled: false`, which restores the pre-gateway behaviour of
# admitting every request immediately -- see _admit() below.
GATEWAY: Optional[AgentGateway] = (
    AgentGateway(
        rate_limit=CONFIG.gateway.rate_limit,
        rate_window_seconds=CONFIG.gateway.rate_window_seconds,
        max_concurrency=CONFIG.gateway.max_concurrency,
        queue_timeout=CONFIG.gateway.queue_timeout_seconds,
        max_queue=CONFIG.gateway.max_queue,
        per_user_max_inflight=CONFIG.gateway.per_user_max_inflight,
        per_user_rate_limit=CONFIG.gateway.per_user_rate_limit,
        per_user_rate_window_seconds=CONFIG.gateway.per_user_rate_window_seconds,
    )
    if CONFIG.gateway.enabled
    else None
)

# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
import ast as _ast
import operator as _operator
from datetime import datetime as _dt, timezone as _tz

_SAFE_OPS = {
    _ast.Add: _operator.add,
    _ast.Sub: _operator.sub,
    _ast.Mult: _operator.mul,
    _ast.Div: _operator.truediv,
    _ast.Pow: _operator.pow,
    _ast.USub: _operator.neg,
    _ast.UAdd: _operator.pos,
}

def _safe_eval(node):
    if isinstance(node, _ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, _ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, _ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, _ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Unsupported expression")


@tool
def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression and return the result.
    Args:
        expression: An arithmetic expression, e.g. '23 * 17'.
    """
    try:
        tree = _ast.parse(expression, mode="eval")
        result = _safe_eval(tree)
    except Exception as exc:
        return f"Could not evaluate '{expression}': {exc}"
    if result == int(result):
        return str(int(result))
    return str(result)


@tool
def datetime_now() -> str:
    """Return the current UTC date and time in ISO-8601 format."""
    return _dt.now(_tz.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def build_registry() -> ToolRegistry:
    registry = ToolRegistry([calculator])
    datetime_now.name = "datetime"
    registry.register(datetime_now)
    file_tools_enabled = os.getenv("ENABLE_LOCAL_FILE_TOOLS", "0").strip().lower() in {
        "1", "true", "yes", "on",
    }
    cli_enabled = os.getenv("ENABLE_LOCAL_CLI", "0").strip().lower() in {
        "1", "true", "yes", "on",
    }
    if file_tools_enabled or cli_enabled:
        allowed_commands = tuple(
            item.strip() for item in os.getenv(
                "AGENT_CLI_ALLOWED_COMMANDS", "git,rg,python,python.exe,pytest"
            ).split(",") if item.strip()
        )
        config = LocalToolConfig(
            workspace_root=os.getenv("AGENT_WORKSPACE_ROOT", str(_REPO_ROOT)),
            max_read_bytes=int(os.getenv("AGENT_FILE_MAX_READ_BYTES", str(2 * 1024 * 1024))),
            max_write_bytes=int(os.getenv("AGENT_FILE_MAX_WRITE_BYTES", str(2 * 1024 * 1024))),
            max_command_output_bytes=int(os.getenv("AGENT_CLI_MAX_OUTPUT_BYTES", str(256 * 1024))),
            command_timeout_seconds=float(os.getenv("AGENT_CLI_TIMEOUT_SECONDS", "30")),
            allowed_commands=allowed_commands,
        )
        registry.register_many(create_local_tools(
            config, include_files=file_tools_enabled, include_cli=cli_enabled,
        ))
        log_event(
            logger,
            logging.INFO,
            "local_tools.registered",
            workspace_root=str(config.workspace_root),
            file_tools_enabled=file_tools_enabled,
            cli_enabled=cli_enabled,
            allowed_command_count=len(allowed_commands),
        )
    _raw_scaling_flag = os.getenv("ENABLE_TOOL_SCALING_KIT", "0")
    scaling_kit_enabled = _raw_scaling_flag.strip().lower() in {
        "1", "true", "yes", "on",
    }
    # Always log this decision (not just when enabled) -- the raw value is
    # included so a stale process env (e.g. a debugger session started
    # before an .env edit, or a launcher that pre-populates os.environ from
    # its own cached copy) is visible in the logs instead of silently
    # looking like the kit was never wired in at all.
    log_event(
        logger,
        logging.INFO,
        "tool_scaling_kit.flag_read",
        raw_value=_raw_scaling_flag,
        enabled=scaling_kit_enabled,
    )
    if scaling_kit_enabled:
        verbose = os.getenv("TOOL_SCALING_KIT_VERBOSE", "0").strip().lower() in {
            "1", "true", "yes", "on",
        }
        try:
            size = int(os.getenv("TOOL_SCALING_KIT_SIZE", "50"))
        except ValueError:
            size = 50
        if verbose:
            from tool_scaling_verbose_kit import ALL_TOOLS_VERBOSE as _kit_tools
        else:
            from tool_scaling_kit import ALL_TOOLS as _kit_tools
        size = max(1, min(size, len(_kit_tools)))
        registry.register_many(_kit_tools[:size])
        log_event(
            logger,
            logging.INFO,
            "tool_scaling_kit.registered",
            verbose=verbose,
            tool_count=size,
        )
    return registry


# ---------------------------------------------------------------------------
# Build the agent (LLM selection)
# ---------------------------------------------------------------------------
REGISTRY = build_registry()
# build_registry owns the pure builtins/scaling kit and filesystem/CLI tools.
# Keep object identities: replacing a tool by name must not grant permission
# to discard its parent-memory state in an isolated child process.
_WORKER_PROCESS_SAFE_TOOLS = tuple(REGISTRY.get(name) for name in REGISTRY.names())
MCP_MANAGER = None
RAG_REPOSITORY = None
RAG_PIPELINE = None
RAG_INGESTION = None
RAG_EMBEDDINGS = None
MEMORY_MANAGER: Optional[MemoryManager] = None
EXPERIENCE_SERVICE: Optional[ExperienceService] = None
SKILL_REPOSITORY: Optional[SkillRepository] = None
_SKILL_TOOL_NAMES = ("read_skill", "read_skill_resource")
# Legacy local data stays unassigned; authenticated requests use separate subjects.
MEMORY_NAMESPACE = "default"
MEMORY_SUBJECT_ID = "web-ui"
OUTPUT_GUARD = ToolOutputGuard()
# Swapped for a durable store from app.storage in lifespan() startup; kept as a
# dependency-free default here so importing this module (e.g. from a test
# that calls route functions directly, bypassing lifespan) never touches
# disk — see AGENTS.md's rule on production defaulting to durable, tests to
# in-memory.
SESSION_STORE: SessionMemoryStore = InMemorySessionStore()

# Long-running tool execution. Both default to the dependency-free
# in-memory/absent form for the same reason SESSION_STORE does -- importing
# this module (as a test calling route functions directly does) must never
# touch disk or start threads. lifespan() swaps in the durable versions.
JOB_RUNNER: Optional[JobRunner] = None
CHECKPOINT_STORE: CheckpointStore = InMemoryCheckpointStore()
STEERING_STORE: SteeringStore = InMemorySteeringStore()

def _auto_llm(spec: ModelConfig, tier: Optional[str] = None) -> BaseLLM:
    """The historical environment chain: DeepSeek > OpenAI > MockLLM."""

    if os.getenv("DEEPSEEK_API_KEY"):
        return DeepSeekLLM(
            model=spec.model, temperature=spec.temperature, retry_policy=RETRY_POLICY,
            max_output_tokens=spec.max_output_tokens, gate=PROVIDER_GATES.get(tier),
        )
    if os.getenv("OPENAI_API_KEY") and os.getenv("USE_OPENAI"):
        from agent import OpenAILLM

        kwargs = {
            "temperature": spec.temperature, "retry_policy": RETRY_POLICY,
            "max_output_tokens": spec.max_output_tokens,
            "gate": PROVIDER_GATES.get(tier),
        }
        if spec.model:
            kwargs["model"] = spec.model
        return OpenAILLM(**kwargs)
    return MockLLM()


def _llm_for(spec: ModelConfig, tier: Optional[str] = None) -> BaseLLM:
    """Build one model tier from its ``config/agent.yaml`` entry."""

    provider = (spec.provider or "auto").strip().lower()
    if provider == "auto":
        return _auto_llm(spec, tier=tier)
    if provider == "mock":
        return MockLLM()
    if provider == "mock_latency":
        from agent import LatencyMockLLM

        seed = os.getenv("MOCK_LLM_SEED", "").strip()
        return LatencyMockLLM(
            min_ms=int(os.getenv("MOCK_LLM_MIN_MS") or 2000),
            max_ms=int(os.getenv("MOCK_LLM_MAX_MS") or 10000),
            token_delay_ms=int(os.getenv("MOCK_LLM_TOKEN_DELAY_MS") or 20),
            seed=int(seed) if seed else None,
            gate=PROVIDER_GATES.get(tier),
            error_rate=float(os.getenv("MOCK_LLM_ERROR_RATE") or 0),
            error_kind=os.getenv("MOCK_LLM_ERROR_KIND") or "mixed",
            retry_after_seconds=float(os.getenv("MOCK_LLM_RETRY_AFTER_SECONDS") or 1),
            retry_policy=RETRY_POLICY,
        )
    if provider == "deepseek":
        return DeepSeekLLM(
            model=spec.model, temperature=spec.temperature, retry_policy=RETRY_POLICY,
            max_output_tokens=spec.max_output_tokens, gate=PROVIDER_GATES.get(tier),
        )
    if provider == "bailian":
        from agent import BailianLLM

        return BailianLLM(
            model=spec.model, temperature=spec.temperature, retry_policy=RETRY_POLICY,
            max_output_tokens=spec.max_output_tokens, gate=PROVIDER_GATES.get(tier),
        )
    if provider in ("openai", "openai_compatible"):
        from agent import OpenAILLM

        api_key = os.getenv(spec.api_key_env) if spec.api_key_env else None
        if spec.api_key_env and not api_key:
            # Fail loud on setup (AGENTS.md §1.3): a tier pointed at an
            # unset key would otherwise only blow up on the first request
            # that happened to route to it.
            raise RuntimeError(
                f"config/agent.yaml points a model tier at {spec.api_key_env}, "
                f"which is not set."
            )
        kwargs = {
            "temperature": spec.temperature,
            "retry_policy": RETRY_POLICY,
            "base_url": spec.base_url,
            "api_key": api_key,
            "max_output_tokens": spec.max_output_tokens,
            "gate": PROVIDER_GATES.get(tier),
        }
        if spec.model:
            kwargs["model"] = spec.model
        return OpenAILLM(**kwargs)
    raise RuntimeError(
        f"Unknown model provider {spec.provider!r} in config/agent.yaml. "
        f"Use one of: auto, mock, mock_latency, deepseek, bailian, openai, openai_compatible."
    )


def _build_llm() -> BaseLLM:
    """Build the ReAct tier; a nonblank REACT_MODEL overrides its YAML name."""

    spec = CONFIG.models.react
    model = os.getenv("REACT_MODEL", "").strip()
    if model:
        spec = replace(spec, model=model)
    return _llm_for(spec, tier="react")


def _build_worker_llm() -> BaseLLM:
    """A separate injection point; Workers use the configured ReAct model."""

    return _build_llm()


def _build_fast_llm() -> BaseLLM:
    """The cheap tier (``models.fast``) for short, structured, verifiable calls.

    A nonblank FAST_MODEL overrides the fast tier's YAML model name.
    With ``provider: auto``, an explicit fast name reuses the ReAct tier's
    provider and endpoint. Without a fast name, delegate to _build_llm so
    its model override and dependency injection still apply.
    """

    spec = CONFIG.models.fast
    model = os.getenv("FAST_MODEL", "").strip() or spec.model
    if (spec.provider or "auto").strip().lower() == "auto":
        if not model:
            return _build_llm()
        spec = replace(
            CONFIG.models.react, model=model, temperature=spec.temperature,
            max_output_tokens=spec.max_output_tokens,
        )
    else:
        spec = replace(spec, model=model)
    return _llm_for(spec, tier="fast")


def _admission_subject() -> Optional[str]:
    user = current_user.get()
    return user.user_id if user is not None else None


async def _admit(trace_id: Optional[str] = None) -> Optional[AdmissionTicket]:
    """Wait for admission without consuming a thread from either executor."""
    if GATEWAY is None:
        return None
    return await GATEWAY.admit_async(trace_id, subject=_admission_subject())


class _RunMeasurement:
    """Keep accounting attached to resource ownership, even for unstarted bodies."""

    def __init__(self, endpoint: str) -> None:
        self.endpoint = endpoint
        self._lock = threading.Lock()
        self._started: Optional[float] = None
        self._finished = False
        self._counted = False

    def start(self) -> None:
        with self._lock:
            if self._started is not None or self._finished:
                return
            self._started = time.perf_counter()
            try:
                METRICS.gauge(
                    "agent_runs_in_flight", "Admitted runs holding resources", ("endpoint",),
                ).labels(endpoint=self.endpoint).inc()
                self._counted = True
            except Exception:
                pass

    def finish(self, stop_reason: str) -> None:
        with self._lock:
            if self._finished or self._started is None:
                return
            self._finished = True
            try:
                if self._counted:
                    METRICS.gauge(
                        "agent_runs_in_flight", "Admitted runs holding resources", ("endpoint",),
                    ).labels(endpoint=self.endpoint).dec()
                METRICS.histogram(
                    "agent_run_duration_seconds", "Admitted run resource lifetime",
                    ("endpoint", "stop_reason"),
                ).labels(endpoint=self.endpoint, stop_reason=stop_reason).observe(
                    time.perf_counter() - self._started,
                )
            except Exception:
                # Metric failures cannot interfere with runtime or ticket cleanup.
                pass


def _record_runtime_build(endpoint: str, started: float) -> None:
    try:
        METRICS.histogram(
            "agent_runtime_build_seconds", "Time constructing a Leader runtime", ("endpoint",),
        ).labels(endpoint=endpoint).observe(time.perf_counter() - started)
    except Exception:
        pass


def _gateway_http_error(exc: GatewayError) -> HTTPException:
    """Map an admission rejection onto the status a client should act on.

    ``429`` says "you are asking too often, back off"; ``503`` says "the
    server is saturated, this request never started". Both carry
    ``Retry-After`` so a client has something better than a guess.
    """

    if isinstance(exc, UserLimitExceeded):
        return HTTPException(
            status_code=429,
            detail=("Too many concurrent runs for this account." if exc.reason == "concurrency"
                    else "Too many runs for this account; retry later."),
            headers={"Retry-After": str(max(1, math.ceil(exc.retry_after)))},
        )
    if isinstance(exc, RateLimitExceeded):
        return HTTPException(
            status_code=429,
            detail=str(exc),
            headers={"Retry-After": str(max(1, int(exc.retry_after)))},
        )
    if isinstance(exc, QueueFull):
        return HTTPException(status_code=503, detail=str(exc), headers={"Retry-After": "1"})
    if isinstance(exc, QueueTimeout):
        return HTTPException(
            status_code=503,
            detail=str(exc),
            headers={"Retry-After": str(max(1, int(CONFIG.gateway.queue_timeout_seconds)))},
        )
    return HTTPException(status_code=503, detail=str(exc))


def _fetch_mcp_enabled() -> bool:
    return os.getenv("ENABLE_FETCH_MCP", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _enabled(name: str) -> bool:
    return os.getenv(name, "0").strip().lower() in {"1", "true", "yes", "on"}


def _start_skills() -> None:
    """Freeze an operator-managed local catalog only when explicitly enabled."""

    global SKILL_REPOSITORY
    SKILL_REPOSITORY = None
    if not _enabled("ENABLE_SKILLS"):
        return
    root = _Path(os.getenv("SKILL_ROOT", "skills"))
    if not root.is_absolute():
        root = _REPO_ROOT / root
    repository = FileSkillRepository(
        root, max_skills=64, max_skill_bytes=32768,
        max_resource_bytes=65536, max_package_bytes=1048576,
    )
    SkillContextProvider(
        repository, max_selected=CONFIG.skills.max_selected,
        max_catalog_chars=CONFIG.skills.max_catalog_chars,
        max_active_chars=CONFIG.skills.max_active_chars,
        max_resource_reads=CONFIG.skills.max_resource_reads,
        max_resource_chars=CONFIG.skills.max_resource_chars,
    )
    SKILL_REPOSITORY = repository
    log_event(
        logger, logging.INFO, "skills.catalog.loaded",
        skill_count=len(SKILL_REPOSITORY.list_skills()),
    )


def _fetch_server_args(base_args: List[str]) -> List[str]:
    """Append ``--ignore-robots-txt`` when explicitly opted in.

    mcp-server-fetch respects robots.txt by default, which most major
    sites (LinkedIn, Facebook, Reddit, Twitter/X, ...) use to explicitly
    disallow automated fetching -- verified live: fetching any of those
    fails with an explicit "robots.txt ... specifies that autonomous
    fetching ... is not allowed" error, which is most of why a research
    Worker's fetch calls fail so often in practice. This flag makes the
    tool ignore robots.txt and fetch anyway. It is a deliberate opt-in past
    sites' stated access policy, not a bug fix -- off by default; see
    .env.example and the README for the tradeoff before turning it on.
    """
    if _enabled("MCP_FETCH_IGNORE_ROBOTS_TXT"):
        return [*base_args, "--ignore-robots-txt"]
    return list(base_args)


def _start_rag():
    """Build the governed RAG runtime and ingest configured text sources."""
    global RAG_REPOSITORY, RAG_PIPELINE, RAG_INGESTION, RAG_EMBEDDINGS
    if not _enabled("ENABLE_RAG"):
        return
    model = os.getenv("RAG_EMBEDDING_MODEL") or os.getenv("OPENAI_EMBED_MODEL")
    if not model:
        raise RuntimeError("ENABLE_RAG=1 requires RAG_EMBEDDING_MODEL.")
    from app.rag_ingest import build_rag_embeddings
    repository = storage.build_rag_repository()
    from app.rag_backends import build_bm25, build_dense_store
    bm25 = build_bm25(repository)
    # Keep handles available to lifespan cleanup even if rebuilding fails.
    RAG_REPOSITORY = repository
    RAG_EMBEDDINGS = build_rag_embeddings()
    dense = DenseRetriever(repository, RAG_EMBEDDINGS, vector_store=build_dense_store(),
                           max_input_tokens=int(os.getenv("RAG_EMBEDDING_MAX_INPUT_TOKENS", "8192")))
    bm25.rebuild()
    dense.rebuild()
    ingestion = RAGIngestionService(
        repository, MedicalParentChildChunker(
            max_context_tokens=dense.max_input_tokens, count_context_tokens=dense.count_tokens,
        ), [bm25, dense]
    )
    source_dir = _Path(os.getenv("RAG_SOURCE_DIR", "data/rag_sources"))
    existing = {doc.logical_id: doc for doc in repository.list_documents(DocumentStatus.ACTIVE)}
    if source_dir.exists():
        for path in sorted(source_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
                logical_id = path.relative_to(source_dir).as_posix()
                previous = existing.get(logical_id)
                # A chunker upgrade must not replace governed provenance
                # with a local filename and the default CN jurisdiction.
                provenance = dict(
                    title=previous.title,
                    source_url=previous.source_url,
                    publisher=previous.publisher,
                    jurisdiction=previous.jurisdiction,
                    document_type=previous.document_type,
                    language=previous.language,
                    version=previous.version,
                    metadata=previous.metadata,
                    published_at=previous.published_at,
                    effective_at=previous.effective_at,
                    reviewed_at=previous.reviewed_at,
                ) if previous else dict(
                    title=path.stem,
                    source_url=path.resolve().as_uri(),
                    publisher=os.getenv("RAG_DEFAULT_PUBLISHER", "local-corpus"),
                    jurisdiction=os.getenv("RAG_DEFAULT_JURISDICTION", "CN"),
                )
                ingestion.ingest_text(
                    logical_id=logical_id,
                    content=path.read_text(encoding="utf-8"),
                    **provenance,
                )
    # Opt-in: classifies each question (single_hop/parallel/sequential) and
    # retrieves independent sub-questions separately before merging -- see
    # agent/rag/decomposition.py. Off by default: one extra LLM call per
    # retrieval, only worth it if your corpus actually has compound/
    # multi-hop questions to answer.
    decomposer = LLMQueryDecomposer(_build_fast_llm()) if _enabled("ENABLE_RAG_QUERY_DECOMPOSITION") else None
    # Opt-in: replace the default HeuristicReranker (lexical-overlap
    # heuristic) with one that asks the chat model itself to score each
    # candidate's relevance. Real cost: ~2.2s added per retrieval (one more
    # LLM call) -- measured on BEIR NFCorpus (see the companion evaluation
    # project's benchmarks/rag_recall_beir/RESULTS_llm_rerank.md) to beat
    # both plain RRF fusion and HeuristicReranker on every metric,
    # significantly on Recall@5/10 and nDCG@5/10 -- not on MRR. Off by
    # default because of that latency, not because it measures worse.
    reranker = LLMReranker(
        _build_fast_llm(),
        max_passage_chars=int(os.getenv("RAG_RERANK_MAX_PASSAGE_CHARS", "2000")),
    ) if _enabled("ENABLE_LLM_RERANKER") else None
    RAG_REPOSITORY = repository
    RAG_PIPELINE = RAGPipeline(repository, bm25, dense, reranker=reranker, decomposer=decomposer)
    RAG_INGESTION = ingestion
    log_event(
        logger, logging.INFO, "rag.started",
        document_count=len(repository.list_documents(DocumentStatus.ACTIVE)),
        query_decomposition_enabled=decomposer is not None,
        llm_reranker_enabled=reranker is not None,
    )


def _start_memory():
    """Build the policy-controlled long-term memory runtime, if enabled.

    Off by default. The consolidated pipeline extracts explicit requests,
    then compares candidates with existing memory. Unresolved conflicts
    wait for a decision through the memory API. Implicit extraction is a
    separate opt-in; the legacy pipeline preserves the previous behavior.
    """
    global MEMORY_MANAGER
    if not _enabled("ENABLE_LONG_TERM_MEMORY"):
        return
    pipeline = os.getenv("MEMORY_PIPELINE", "consolidated").strip().lower()
    if pipeline not in ("consolidated", "legacy"):
        raise RuntimeError("MEMORY_PIPELINE must be consolidated or legacy.")
    implicit = os.getenv("MEMORY_EXTRACT_IMPLICIT", "0").strip()
    if implicit not in ("0", "1"):
        raise RuntimeError("MEMORY_EXTRACT_IMPLICIT must be 0 or 1.")
    if pipeline == "legacy" and implicit == "1":
        raise RuntimeError("MEMORY_EXTRACT_IMPLICIT=1 requires MEMORY_PIPELINE=consolidated.")
    model = (
        os.getenv("MEMORY_EMBEDDING_MODEL")
        or os.getenv("RAG_EMBEDDING_MODEL")
        or os.getenv("OPENAI_EMBED_MODEL")
    )
    if not model:
        raise RuntimeError("ENABLE_LONG_TERM_MEMORY=1 requires MEMORY_EMBEDDING_MODEL.")
    api_key = (
        os.getenv("MEMORY_EMBEDDING_API_KEY")
        or os.getenv("RAG_EMBEDDING_API_KEY")
        or os.getenv("OPENAI_API_KEY")
    )
    base_url = (
        os.getenv("MEMORY_EMBEDDING_BASE_URL")
        or os.getenv("RAG_EMBEDDING_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
    )
    embeddings = OpenAICompatibleEmbeddingProvider(
        model=model, api_key=api_key, base_url=base_url, provider_name="memory",
    )
    repository = storage.build_memory_repository()
    dictionary = None
    dictionary_store = None
    try:
        if pipeline == "consolidated":
            from agent.memory.extraction import LLMMemoryExtractor
            from agent.memory.consolidation import LLMMemoryConsolidator

            dictionary_store = storage.build_semantic_dictionary_store()
            dictionary = SemanticDictionary(
                embeddings, store=dictionary_store, include_common_definitions=True,
            )
            manager = MemoryManager(
                embeddings, repository=repository,
                extractor=LLMMemoryExtractor(
                    _build_fast_llm(), explicit_only=implicit != "1", semantic_dictionary=dictionary,
                ),
                consolidator=LLMMemoryConsolidator(_build_fast_llm()),
                semantic_dictionary=dictionary,
            )
        else:
            manager = MemoryManager(
                embeddings, repository=repository, extractor=ExplicitRequestMemoryExtractor(),
            )
        # SQLite is the source of truth; the derived index starts empty.
        restored = manager.rebuild_index()
        manager.resume_consolidation(namespace=MEMORY_NAMESPACE, subject_id=MEMORY_SUBJECT_ID, limit=8)
    except Exception:
        if dictionary_store is not None:
            dictionary_store.close()
        repository.close()
        raise
    MEMORY_MANAGER = manager
    log_event(logger, logging.INFO, "memory.started", restored_record_count=restored, pipeline=pipeline)


LEADER_SYSTEM_PROMPT = (
    "You are the Leader. Solve ordinary tasks directly with the normal tools. "
    "When a task is genuinely separable or benefits from specialist work, use "
    "spawn_subagent with an explicit role or role='auto'. Include a contract "
    "with required_capabilities/required_tools and expected_output; request "
    "JSON with output_schema when a structured result is needed. The available "
    "roles and their actual tools are listed in the spawn_subagent tool. "
    "Prefer a capable specialist Worker. The generalist role has all enabled "
    "business tools and is a fallback for tasks the specialists cannot cover; "
    "use it only when their capabilities are insufficient. It does not "
    "automatically retry failed work. If "
    "selection reports no_match or ambiguous, clarify the requirements or "
    "choose an eligible role explicitly. A result's validation checks its "
    "format, not its factual correctness. Start independent "
    "subtasks before calling wait_subagents so they can run in parallel. Read "
    "the Worker results, recover from child failures when possible, and return "
    "one coherent final answer. Do not delegate simple tasks unnecessarily. "
    "When dispatching, emit actual structured spawn_subagent tool calls; a statement "
    "such as 'I will dispatch the Workers' is only a preamble, not a completed task. "
    "Once a Worker reports back (even a partial or failed result), use what "
    "it already found — do not redo the same investigation yourself with your "
    "own tools; that wastes your own step budget on work already attempted. "
    "If the Worker's result is genuinely insufficient, say so plainly in your "
    "final answer rather than silently retrying the same approach. When using "
    "fetch yourself, some sites block automated requests -- if a source fails "
    "twice in a row, stop retrying it and try a different one instead of "
    "digging deeper into a source that isn't going to answer."
)


GENERALIST_DESCRIPTION = (
    "A general-purpose Worker with all currently enabled business tools, "
    "available as a fallback. Prefer other specialist Workers whenever they can handle the task."
)
GENERALIST_SYSTEM_PROMPT = (
    "You are generalist, a general-purpose Worker with all currently enabled business tools. "
    "You handle tasks that other specialist Workers cannot cover; the Leader should prefer "
    "a capable specialist whenever one is available. Solve only the current delegated task "
    "and respect its tool permissions, deadline, and token budget. Use tools and enabled "
    "skills as needed; their availability does not grant additional user authorization. "
    "You are a leaf Worker and must not delegate further. Return a concise, verifiable "
    "report to the Leader, identifying completed actions, evidence sources, failures, "
    "and unfinished work. Do not present plans or guesses as executed results."
)


def _tool_selector():
    """Optional schema selection for the Leader and all-tools generalist.

    Specialist Workers keep their small, purpose-built registries.
    Selection changes what the model sees, never its execution permissions.
    """

    if not CONFIG.tool_router.enabled:
        return None
    pinned = list(CONFIG.tool_router.pinned)
    if SKILL_REPOSITORY is not None:
        pinned = list(dict.fromkeys([*pinned, *_SKILL_TOOL_NAMES]))
    return LexicalToolSelector(
        top_k=CONFIG.tool_router.top_k,
        min_tools=CONFIG.tool_router.min_tools,
        pinned=pinned,
    )


def _copy_tools(*names: str) -> ToolRegistry:
    if current_user.get() is not None:
        names = tuple(name for name in names if name in {"calculator", "datetime"})
    selected = [REGISTRY.get(name) for name in names]
    return ToolRegistry([item for item in selected if item is not None])


def _build_leader_runtime(
    max_steps: Optional[int] = None,
    extra_context_providers: Optional[Sequence[ContextProvider]] = None,
    attach_rag: bool = True,
    skill_names: Optional[Sequence[str]] = None,
    conversation_id: Optional[str] = None,
    citation_start: int = 1,
):
    """Create a request-scoped Leader whose delegation ability is a tool set.

    ``max_steps=None`` (the default) lets the Leader and each Worker use
    their own independent step budget from ``config/agent.yaml``
    (``CONFIG.leader.max_steps`` / ``CONFIG.worker.max_steps``). Passing an
    explicit value (e.g. a client's ``POST /api/run`` request) overrides
    both with that one number, matching the pre-config behavior where a
    single ``max_steps`` applied to the whole run.

    ``attach_rag=False`` skips the *mandatory* evidence injection
    (``RAGContextProvider``) while still registering
    ``medical_evidence_search`` as a tool. That distinction is the whole
    point of the router's ``react`` route: a task that needs tools may or
    may not also need the corpus, and paying for a full retrieval before
    the model has decided is the cost this removes. It never removes the
    model's *ability* to retrieve.
    """

    leader_max_steps = CONFIG.leader.max_steps if max_steps is None else max_steps
    worker_max_steps = CONFIG.worker.max_steps if max_steps is None else max_steps

    skill_provider = None
    if SKILL_REPOSITORY is not None:
        skill_provider = SkillContextProvider(
            SKILL_REPOSITORY, selected=skill_names or (),
            max_selected=CONFIG.skills.max_selected,
            max_catalog_chars=CONFIG.skills.max_catalog_chars,
            max_active_chars=CONFIG.skills.max_active_chars,
            max_resource_reads=CONFIG.skills.max_resource_reads,
            max_resource_chars=CONFIG.skills.max_resource_chars,
        )

    workers = AgentRegistry()
    user = current_user.get()
    sandbox_tools = create_sandbox_tools(SANDBOX_MANAGER, user.user_id, conversation_id or "default") if user and SANDBOX_MANAGER else []
    sandbox_instructions = SANDBOX_FILE_INSTRUCTIONS if sandbox_tools else ""
    research_base_tools = _copy_tools("fetch__fetch")
    analyst_base_tools = _copy_tools("calculator", "datetime")
    analyst_base_tools.register_many(sandbox_tools)
    worker_rag = RAG_PIPELINE
    worker_memory = MEMORY_MANAGER
    worker_dictionary = getattr(worker_memory, "semantic_dictionary", None)
    subject_id = memory_subject(MEMORY_SUBJECT_ID)
    generalist_base_tools = _copy_tools(*REGISTRY.names())
    generalist_base_tools.register_many(sandbox_tools)
    generalist_names = generalist_base_tools.names()
    generalist_bounded = [
        name for name in generalist_names
        if isinstance(generalist_base_tools.get(name), MCPTool) or name in SANDBOX_TOOL_NAMES
    ]
    generalist_process_safe = [
        name for name in generalist_names
        if any(generalist_base_tools.get(name) is item for item in _WORKER_PROCESS_SAFE_TOOLS)
        and name not in generalist_bounded
    ]
    if worker_rag is not None:
        generalist_names.append("medical_evidence_search")
        generalist_bounded.append("medical_evidence_search")
    if worker_memory is not None:
        generalist_names.extend(["memory_search", "memory_details"])
        generalist_bounded.extend(["memory_search", "memory_details"])
    if worker_dictionary is not None:
        generalist_names.append("memory_dictionary_search")
        generalist_bounded.append("memory_dictionary_search")
    if skill_provider is not None:
        generalist_names.extend(_SKILL_TOOL_NAMES)
    research_names = research_base_tools.names()
    research_capabilities: List[str] = []
    research_aliases: List[str] = []
    if "fetch__fetch" in research_names:
        research_capabilities.append("web_fetch")
        research_aliases.extend(["fetch", "web page", "url", "网页", "抓取", "网址"])
    if worker_rag is not None:
        research_names.append("medical_evidence_search")
        research_capabilities.append("medical_evidence")
        research_aliases.extend(["medical evidence", "rag", "医学", "证据", "文献", "检索"])
    analyst_names = analyst_base_tools.names()
    analyst_capabilities = ["analysis"]
    analyst_aliases = ["analysis", "analyze", "compare", "分析", "比较"]
    if sandbox_tools:
        analyst_capabilities.extend(["code_execution", "sandbox_files"])
        analyst_aliases.extend(["python", "code", "script", "sandbox", "代码", "脚本", "沙箱"])
    if "calculator" in analyst_names:
        analyst_capabilities.append("calculation")
        analyst_aliases.extend(["calculate", "arithmetic", "计算", "加减乘除", "毛利率"])
    if "datetime" in analyst_names:
        analyst_capabilities.append("datetime")
        analyst_aliases.extend(["date", "time", "日期", "时间"])

    def build_researcher() -> ReActAgent:
        worker_tools = ToolRegistry([
            research_base_tools.get(name) for name in research_base_tools.names()
        ])
        if worker_rag is not None:
            # Own counter, scoped to this worker instance: a researcher's
            # medical_evidence_search calls stay inside its own private
            # trajectory (only its final text report reaches the Leader),
            # so they never share a message list -- and thus never share a
            # citation-numbering space -- with the Leader's own citations.
            worker_tools.register(create_rag_search_tool(
                worker_rag, citation_counter=CitationCounter(),
            ))
        return ReActAgent(
            llm=_build_worker_llm(),
            tools=worker_tools,
            tool_execution=BoundedToolExecution(
                CONFIG.run_budget.subagent_timeout_seconds,
                bounded_tools=research_names,
            ),
            system_prompt=(
                "You are a research Worker. Investigate only the delegated task, "
                "use available source tools when useful, and return a concise "
                "evidence-focused report to the Leader. Some sites block automated "
                "fetching (robots.txt, anti-bot challenges, rate limits) -- if a "
                "source fails twice in a row, stop retrying it and move to a "
                "different source instead. For any one sub-question, two or three "
                "sources are usually enough; report what you found (including gaps) "
                "rather than exhaustively chasing every remaining lead."
            ),
            output_guard=OUTPUT_GUARD,
            max_steps=worker_max_steps,
            max_tool_retries=CONFIG.react_loop.max_tool_retries,
            loop_same_call_limit=CONFIG.react_loop.loop_same_call_limit,
            source_failure_hint_threshold=CONFIG.react_loop.source_failure_hint_threshold,
            compressor=ContextCompressor(),
            compress_at_fraction=CONFIG.react_loop.compress_at_fraction,
            agent_name="researcher",
        )

    def build_analyst() -> ReActAgent:
        return ReActAgent(
            llm=_build_worker_llm(),
            tools=ToolRegistry([
                analyst_base_tools.get(name) for name in analyst_names
            ]),
            tool_execution=BoundedToolExecution(
                CONFIG.run_budget.subagent_timeout_seconds,
                process_safe_tools=[name for name in analyst_names if name not in SANDBOX_TOOL_NAMES],
                bounded_tools=[name for name in analyst_names if name in SANDBOX_TOOL_NAMES],
            ),
            system_prompt=(
                "You are an analysis Worker. Solve only the delegated task, "
                "return a focused report, and do not delegate further."
            ) + sandbox_instructions,
            output_guard=OUTPUT_GUARD,
            max_steps=worker_max_steps,
            max_tool_retries=CONFIG.react_loop.max_tool_retries,
            loop_same_call_limit=CONFIG.react_loop.loop_same_call_limit,
            source_failure_hint_threshold=CONFIG.react_loop.source_failure_hint_threshold,
            compressor=ContextCompressor(),
            compress_at_fraction=CONFIG.react_loop.compress_at_fraction,
            agent_name="analyst",
        )

    def build_generalist() -> ReActAgent:
        worker_tools = ToolRegistry([
            generalist_base_tools.get(name) for name in generalist_base_tools.names()
        ])
        if worker_rag is not None:
            worker_tools.register(create_rag_search_tool(
                worker_rag, citation_counter=CitationCounter(),
            ))
        if worker_memory is not None:
            worker_tools.register(worker_memory.as_search_tool(
                namespace=MEMORY_NAMESPACE, subject_id=subject_id,
            ))
            worker_tools.register(worker_memory.as_details_tool(
                namespace=MEMORY_NAMESPACE, subject_id=subject_id,
            ))
        if worker_dictionary is not None:
            worker_tools.register(worker_dictionary.as_search_tool(
                namespace=MEMORY_NAMESPACE, subject_id=subject_id,
            ))
        execution = BoundedToolExecution(
            CONFIG.run_budget.subagent_timeout_seconds,
            process_safe_tools=generalist_process_safe,
            bounded_tools=generalist_bounded,
        )
        if skill_provider is not None:
            # The provider's deployment snapshot is immutable; activation and
            # resource-read counters belong to this Worker's ExecutionContext.
            worker_tools.register_many(create_skill_tools(skill_provider))
        return ReActAgent(
            llm=_build_worker_llm(), tools=worker_tools,
            tool_execution=SkillToolExecution(execution) if skill_provider is not None else execution,
            system_prompt=GENERALIST_SYSTEM_PROMPT + sandbox_instructions,
            output_guard=OUTPUT_GUARD,
            max_steps=worker_max_steps,
            max_tool_retries=CONFIG.react_loop.max_tool_retries,
            loop_same_call_limit=CONFIG.react_loop.loop_same_call_limit,
            source_failure_hint_threshold=CONFIG.react_loop.source_failure_hint_threshold,
            compressor=ContextCompressor(),
            compress_at_fraction=CONFIG.react_loop.compress_at_fraction,
            agent_name="generalist",
            tool_selector=_tool_selector(),
            context_providers=[skill_provider] if skill_provider is not None else None,
        )

    workers.register(
        AgentSpec(
            "researcher", "Researches source material using its listed tools.",
            capabilities=research_capabilities,
            capability_tools={
                name: ["fetch__fetch" if name == "web_fetch" else "medical_evidence_search"]
                for name in research_capabilities
            },
            aliases=research_aliases,
            tool_names=research_names,
            enabled=bool(research_names),
        ),
        build_researcher,
    )
    workers.register(
        AgentSpec(
            "analyst", "Performs focused analysis using its listed tools.",
            capabilities=analyst_capabilities,
            capability_tools={
                name: (["sandbox_python", "sandbox_shell"] if name == "code_execution" else
                       ["sandbox_read_file", "sandbox_write_file"] if name == "sandbox_files" else
                       [] if name == "analysis" else [
                    "calculator" if name == "calculation" else "datetime"
                ])
                for name in analyst_capabilities
            },
            aliases=analyst_aliases,
            tool_names=analyst_names,
        ),
        build_analyst,
    )
    generalist_capabilities = ["general", *analyst_capabilities, *research_capabilities]
    generalist_dependencies = {
        capability: tools
        for spec in workers.specs()
        for capability, tools in spec.capability_tools.items()
    }
    if worker_memory is not None:
        generalist_capabilities.append("memory_recall")
        generalist_dependencies["memory_recall"] = ["memory_search", "memory_details"]
        if worker_dictionary is not None:
            generalist_dependencies["memory_recall"].append("memory_dictionary_search")
    if skill_provider is not None:
        generalist_capabilities.append("skills")
        generalist_dependencies["skills"] = list(_SKILL_TOOL_NAMES)
    workers.register(
        AgentSpec(
            "generalist", GENERALIST_DESCRIPTION,
            capabilities=generalist_capabilities,
            capability_tools=generalist_dependencies,
            aliases=["general purpose", "fallback", "通用", "兜底"],
            tool_names=generalist_names, is_fallback=True,
        ),
        build_generalist,
    )
    orchestrator = MultiAgentOrchestrator(
        workers,
        RunBudget(
            max_subagents=CONFIG.run_budget.max_subagents,
            max_parallel_tasks=CONFIG.run_budget.max_parallel_tasks,
            max_depth=CONFIG.run_budget.max_depth,
            max_repeated_task=CONFIG.run_budget.max_repeated_task,
            subagent_timeout_seconds=CONFIG.run_budget.subagent_timeout_seconds,
            max_total_tokens=_root_token_limit(),
        ),
        capacity=WORKER_CAPACITY,
    )
    leader_registry = _copy_tools(*REGISTRY.names())
    leader_registry.register_many(sandbox_tools)
    # One counter shared between the Leader's mandatory RAG injection and
    # its medical_evidence_search tool, scoped to this one run -- see
    # CitationCounter's docstring for the [E1]/[E1] collision this avoids.
    # A resumed run continues the numbering its checkpointed evidence used.
    leader_citation_counter = CitationCounter(citation_start)
    if RAG_PIPELINE:
        leader_registry.register(create_rag_search_tool(
            RAG_PIPELINE, citation_counter=leader_citation_counter,
        ))
    if MEMORY_MANAGER:
        leader_registry.register(MEMORY_MANAGER.as_search_tool(
            namespace=MEMORY_NAMESPACE, subject_id=subject_id,
        ))
        leader_registry.register(MEMORY_MANAGER.as_details_tool(
            namespace=MEMORY_NAMESPACE, subject_id=subject_id,
        ))
    if worker_dictionary is not None:
        leader_registry.register(worker_dictionary.as_search_tool(
            namespace=MEMORY_NAMESPACE, subject_id=subject_id,
        ))
    leader_registry.register_many(orchestrator.leader_tools())
    if skill_provider is not None:
        leader_registry.register_many(create_skill_tools(skill_provider))
    leader_registry = _register_job_tools(leader_registry)
    context_providers: List[ContextProvider] = []
    if skill_provider is not None:
        context_providers.append(skill_provider)
    if RAG_PIPELINE and attach_rag:
        context_providers.append(RAGContextProvider(
            RAG_PIPELINE, citation_counter=leader_citation_counter,
        ))
    context_providers.extend(extra_context_providers or [])
    leader_execution = BoundedToolExecution(
        CONFIG.leader.tool_timeout_seconds,
        process_safe_tools=[
            name for name in leader_registry.names()
            if any(leader_registry.get(name) is item for item in _WORKER_PROCESS_SAFE_TOOLS)
        ],
        # Shared adapters own state and must observe ExecutionControl themselves.
        # Injected third-party tools retain their existing in-process semantics.
        strict=False,
    )
    leader = ReActAgent(
        llm=_build_llm(),
        tools=leader_registry,
        tool_execution=SkillToolExecution(leader_execution) if skill_provider is not None else leader_execution,
        system_prompt=LEADER_SYSTEM_PROMPT + sandbox_instructions,
        output_guard=OUTPUT_GUARD,
        max_steps=leader_max_steps,
        max_tokens=CONFIG.leader.max_tokens,
        max_tool_retries=CONFIG.react_loop.max_tool_retries,
        loop_same_call_limit=CONFIG.react_loop.loop_same_call_limit,
        source_failure_hint_threshold=CONFIG.react_loop.source_failure_hint_threshold,
        compressor=ContextCompressor(),
        compress_at_fraction=CONFIG.react_loop.compress_at_fraction,
        agent_name="leader",
        tool_selector=_tool_selector(),
        context_providers=context_providers or None,
        memory_manager=MEMORY_MANAGER,
        memory_namespace=MEMORY_NAMESPACE,
        memory_subject_id=subject_id,
    )
    # Read back by _attach_citation_state when this run suspends.
    leader.citation_counter = leader_citation_counter
    return orchestrator, leader


#: Checkpoint key for the Leader's next [E#] index. Evidence already in the
#: checkpointed transcript keeps its numbers; a resumed search continues them.
CITATION_CHECKPOINT_KEY = "rag_citation_next"


def _attach_citation_state(checkpoint: Optional[Dict[str, Any]], leader: Any) -> Optional[Dict[str, Any]]:
    counter = getattr(leader, "citation_counter", None)
    if checkpoint is None or counter is None:
        return checkpoint
    return {**checkpoint, CITATION_CHECKPOINT_KEY: counter.next_index}


def _restored_citation_start(checkpoint: Dict[str, Any]) -> int:
    value = checkpoint.get(CITATION_CHECKPOINT_KEY, 1)
    return value if type(value) is int and value >= 1 else 1


def _root_token_limit() -> int:
    if CONFIG.run_budget.max_total_tokens is None:
        return CONFIG.leader.max_tokens
    return CONFIG.run_budget.max_total_tokens


def _has_root_ledger(checkpoint: Dict[str, Any]) -> bool:
    """Whether a checkpoint carries the whole run's token ledger.

    Checkpoints written before the ledger was persisted cannot be restored:
    Worker and tool-internal model calls (RAG query decomposition, reranking)
    were charged only to the root ledger, so the Leader's own ``tokens_used``
    undercounts the run. Such a record is treated as interrupted, not resumed.
    """
    return isinstance(checkpoint.get(ROOT_BUDGET_CHECKPOINT_KEY), dict)


LEGACY_CHECKPOINT_MESSAGE = (
    "This task was saved by an earlier version that did not record its full token "
    "usage, so it cannot be resumed safely. Review the original task before "
    "restarting; earlier actions may already have completed."
)


RAG_DOMAIN_HINT = os.getenv(
    "ROUTER_DOMAIN_HINT",
    "Healthcare: symptom triage, common conditions, medication and care guidance, supported by authoritative medical sources.",
)


def _plan_run(task: str) -> RunPlan:
    """Classify one request, or return the pre-router plan when disabled.

    The disabled path deliberately reports ``needs_retrieval=True``: with no
    router, ``RAGContextProvider`` ran on every single request, and turning
    the router off has to mean *exactly* the old behaviour, not a quietly
    different one.
    """

    plan = RunPlan(
        route=Route.REACT, task=task, original_task=task,
        needs_retrieval=True, reasoning="router disabled", routing_source="disabled",
    )
    try:
        # An unknown explicit request is already invalid locally; do not
        # spend a model call before reporting that configuration mismatch.
        plan = resolve_skill_selection(plan, SKILL_REPOSITORY, CONFIG.skills.max_selected)
    except SkillSelectionError as exc:
        raise HTTPException(422, str(exc)) from exc
    if CONFIG.router.enabled:
        plan = LLMQueryRouter(
            _build_fast_llm(), domain_hint=RAG_DOMAIN_HINT if RAG_PIPELINE else "",
            skill_catalog=SKILL_REPOSITORY.list_skills() if SKILL_REPOSITORY is not None else (),
            max_skills=CONFIG.skills.max_selected,
            max_catalog_chars=CONFIG.skills.max_catalog_chars,
        ).route(task)
        if not CONFIG.router.use_rewrite:
            # Explicit skill names are resolved against original_task below,
            # never against a rewrite that might have dropped the mention.
            plan = replace(plan, task=plan.original_task)
    try:
        plan = resolve_skill_selection(plan, SKILL_REPOSITORY, CONFIG.skills.max_selected)
    except SkillSelectionError as exc:
        raise HTTPException(422, str(exc)) from exc
    if MEMORY_MANAGER is not None:
        # Preserve actual user evidence and use the one Leader completion hook.
        # A direct answer has neither memory tools nor that hook; a rewrite
        # can also drop "remember" or change the fact the user asked to save.
        explicit = ExplicitRequestMemoryExtractor().extract(RunCompletedEvent(
            run_id="", task=task, answer="", success=True, stop_reason="finished",
        ))
        implicit = getattr(getattr(MEMORY_MANAGER, "extractor", None), "explicit_only", True) is False
        if explicit or implicit:
            plan = replace(
                plan, task=task,
                route=Route.REACT if plan.route is Route.DIRECT else plan.route,
                reasoning=f"{plan.reasoning} Memory processing preserves the original user wording and access to saved facts.".strip(),
            )
    return plan


def _routing_payload(plan: RunPlan, *, phase: str = "planned") -> Dict[str, Any]:
    """Describe the actual execution plan, without another classifier call."""
    execution_route = plan.route.value
    if phase == "escalated" or (plan.route is Route.DIRECT and not CONFIG.router.act_on_direct):
        execution_route = Route.REACT.value
    return {
        "route": plan.route.value,
        "classified_route": plan.classified_route.value if plan.classified_route is not None else None,
        "execution_route": execution_route,
        "routing_source": plan.routing_source,
        "router_enabled": CONFIG.router.enabled,
        "original_task": plan.original_task[:16384],
        "normalized_task": plan.task[:16384],
        "rewritten": plan.rewritten,
        "needs_retrieval": plan.needs_retrieval,
        "reasoning": plan.reasoning[:2000],
        "skill_names": list(plan.skill_names),
        "phase": phase,
        "text_truncated": len(plan.original_task) > 16384 or len(plan.task) > 16384 or len(plan.reasoning) > 2000,
    }


def _direct_agent(max_steps: Optional[int] = None) -> ReActAgent:
    agent = ReActAgent(
        llm=_build_llm(),
        tools=ToolRegistry([]),
        system_prompt=DIRECT_SYSTEM_PROMPT,
        max_steps=(CONFIG.router.direct_max_steps if max_steps is None else
                   min(CONFIG.router.direct_max_steps, max_steps)),
        max_tokens=min(CONFIG.leader.max_tokens, _root_token_limit()),
        agent_name="direct",
    )
    agent._loop.answer_requires_handoff = wants_escalation
    agent._loop.handoff_on_steer = True
    return agent


def _handoff_checkpoint(result: Any, max_steps: Optional[int] = None) -> Optional[Dict[str, Any]]:
    checkpoint = getattr(result, "checkpoint", None)
    if not checkpoint or not checkpoint.get("state", {}).get("__direct_handoff__"):
        return None
    accounting = dict(result.token_budget or {})
    if accounting:
        accounting["max_total_tokens"] = _root_token_limit()
    return {
        **checkpoint,
        "max_steps": CONFIG.leader.max_steps if max_steps is None else max_steps,
        ROOT_BUDGET_CHECKPOINT_KEY: accounting,
    }


def _run_direct(plan: RunPlan, max_steps: Optional[int] = None) -> MultiAgentRunResult:
    """Answer a ``direct``-routed request with one tool-less model call.

    An escalation or an accepted addition carries a continuation checkpoint
    into the Leader, including every token and step already consumed.
    """

    agent = _direct_agent(max_steps)
    result = agent.run(plan.task)
    if _handoff_checkpoint(result) is not None:
        log_event(
            logger,
            logging.INFO,
            "router.route.escalated",
            reason="direct answer requested tools",
            task_chars=len(plan.task),
        )
    else:
        log_event(
            logger,
            logging.INFO,
            "router.route.direct_answered",
            steps=result.steps,
            tokens=result.tokens,
        )
    return MultiAgentRunResult(
        root_run_id="",
        answer=result.answer,
        success=result.success,
        steps=result.steps,
        tokens=result.tokens,
        stop_reason=result.stop_reason,
        trajectory=result.trajectory,
        subagents=[],
        checkpoint=result.checkpoint,
        token_budget=result.token_budget,
    )


def _start_session_store() -> SessionMemoryStore:
    """Swap the module-default in-memory session store for a durable one."""

    return storage.build_session_store()


def _start_experience() -> Optional[ExperienceService]:
    if os.getenv("ENABLE_EXPERIENCE_MEMORY", "1").strip().lower() not in {"1", "true", "yes", "on"}:
        return None
    return ExperienceService(storage.build_experience_repository())


def _experience_providers(
    selected_ids: Sequence[str], scenario: str = "",
    expected_versions: Optional[Dict[str, int]] = None,
) -> List[ContextProvider]:
    if any(not isinstance(item, str) or not item or len(item) > 128 for item in selected_ids):
        raise HTTPException(422, "Invalid lesson identifier.")
    if len(selected_ids) > 3 or len(set(selected_ids)) != len(selected_ids):
        raise HTTPException(422, "Select at most three distinct lessons.")
    versions = {} if expected_versions is None else expected_versions
    if (not isinstance(versions, dict) or set(versions) != set(selected_ids)
            or any(type(version) is not int or version < 1 for version in versions.values())):
        raise HTTPException(422, "Each selected lesson requires its exact positive integer version, with no extra entries.")
    if not isinstance(scenario, str) or len(scenario) > 80:
        raise HTTPException(422, "Lesson scenario is too long.")
    if not selected_ids:
        return []
    if EXPERIENCE_SERVICE is None:
        raise HTTPException(503, "Experience memory is disabled.")
    if not scenario:
        raise HTTPException(422, "Selected lessons require an explicit scenario.")
    return [ExperienceContextProvider(
        EXPERIENCE_SERVICE.repository, namespace=MEMORY_NAMESPACE,
        subject_id=memory_subject(MEMORY_SUBJECT_ID), selected_ids=selected_ids,
        scenario=scenario, expected_versions=versions,
    )]


def _parse_lesson_versions(value: Optional[str]) -> Dict[str, int]:
    if value is None:
        return {}
    if not isinstance(value, str) or len(value) > 1024:
        raise HTTPException(422, "Lesson versions must be a bounded JSON object.")

    def unique_object(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, item in pairs:
            if key in result:
                raise ValueError("Duplicate version key.")
            result[key] = item
        return result

    try:
        versions = json.loads(value, object_pairs_hook=unique_object)
        if not isinstance(versions, dict):
            raise ValueError("Expected an object.")
        return versions
    except (ValueError, TypeError, RecursionError) as exc:
        raise HTTPException(422, "Lesson versions must be a JSON object without duplicate keys.") from exc


def _restored_experience_providers(checkpoint: Dict[str, Any]) -> List[ContextProvider]:
    state = checkpoint.get("state", {})
    if not isinstance(state, dict) or "__experience__" not in state:
        return []
    experience = state["__experience__"]
    if not isinstance(experience, dict) or not isinstance(experience.get("selected_ids"), list):
        raise HTTPException(409, "Experience checkpoint is malformed; the original run is preserved.")
    return _experience_providers(
        experience["selected_ids"], experience.get("scenario", ""),
        experience.get("expected_versions"),
    )


def _start_jobs():
    """Always open durable request storage; optionally start background jobs."""

    if not CONFIG.jobs.enabled:
        return None, storage.build_checkpoint_store()
    if any(name in CONFIG.jobs.long_running for name in _SKILL_TOOL_NAMES):
        raise ValueError("Skill reading tools cannot be configured as long-running jobs.")
    runner = JobRunner(
        store=storage.build_job_store(),
        budget=JobBudget(
            max_parallel_jobs=CONFIG.jobs.max_parallel_jobs,
            max_duration_seconds=CONFIG.jobs.max_duration_seconds,
            stall_timeout_seconds=CONFIG.jobs.stall_timeout_seconds,
            dedupe_ttl_seconds=CONFIG.jobs.dedupe_ttl_seconds,
            max_queued_jobs=CONFIG.jobs.max_queued_jobs,
            startup_timeout_seconds=CONFIG.jobs.startup_timeout_seconds,
            max_result_bytes=CONFIG.jobs.max_result_bytes,
        ),
        execution_mode=CONFIG.jobs.execution_mode,
    )
    checkpoints = storage.build_checkpoint_store()
    # Jobs left running by a previous process are visible but not adopted:
    # their worker threads died with that process, so reporting them as
    # still running would be a lie. Surfacing the count is the honest
    # middle ground -- an operator can see that work was lost, which an
    # in-memory-only design could not have told them at all.
    orphans = runner.store.list_unfinished()
    log_event(
        logger,
        logging.INFO,
        "jobs.started",
        long_running_tools=list(CONFIG.jobs.long_running),
        orphaned_jobs=len(orphans),
        suspended_runs=len(checkpoints.list_suspended()),
    )
    return runner, checkpoints


def _request_job_runner():
    user = current_user.get()
    return UserJobRunner(JOB_RUNNER, user) if JOB_RUNNER is not None and user else JOB_RUNNER


def _migrate_checkpoint_users() -> None:
    """Bind legacy records only through their existing authenticated ownership."""
    service = getattr(app.state, "auth_service", None)
    if not CONFIG.auth.enabled or service is None:
        return
    before = None
    while True:
        rows = CHECKPOINT_STORE.list_for_user(None, limit=100, before=before)
        if not rows:
            return
        for row in rows:
            user_id = service.store.resource_owner("run", row.run_id)
            if user_id is not None:
                CHECKPOINT_STORE.assign_user(row.run_id, user_id)
        before = (rows[-1].created_at, rows[-1].run_id)


def _new_request_run(task: str, conversation_id: Optional[str], max_steps: Optional[int] = None) -> RequestRun:
    if not task.strip() or len(task) > 65536:
        raise HTTPException(422, "Task must contain between 1 and 65536 characters.")
    conversation_key(conversation_id)
    user = current_user.get()
    register = None
    if user is not None:
        owner_store = app.state.auth_service.store
        register = lambda run_id: owner_store.own_resource("run", run_id, user.user_id)
    return RequestRun(
        CHECKPOINT_STORE, task, conversation_id, user.user_id if user else None,
        max_steps=max_steps, register_owner=register,
    )


def _register_job_tools(registry: ToolRegistry) -> ToolRegistry:
    """Wrap the configured long-running tools and add the job control tools.

    Wrapping happens by re-registering under the same name, so the model's
    view of the tool -- its name and arguments -- is unchanged; only what
    it gets back differs. See :class:`~agent.jobs.LongRunningTool`.
    """

    runner = _request_job_runner()
    if runner is None:
        return registry
    if any(name in CONFIG.jobs.long_running and name in registry for name in _SKILL_TOOL_NAMES):
        raise ValueError("Skill reading tools cannot be configured as long-running jobs.")

    wrapped: List[Any] = []
    for name in registry.names():
        item = registry.get(name)
        if item is None:
            continue
        wrapped.append(
            LongRunningTool(item, runner)
            if name in CONFIG.jobs.long_running
            else item
        )
    rebuilt = ToolRegistry(wrapped)
    rebuilt.register_many(create_job_tools(
        runner, default_wait_seconds=CONFIG.jobs.await_seconds
    ))
    return rebuilt


def _build_sandbox_provider() -> CubeSandboxProvider:
    settings = CONFIG.sandbox
    return CubeSandboxProvider(
        api_url=os.getenv("CUBE_API_URL", ""), template_id=os.getenv("CUBE_TEMPLATE_ID", ""),
        api_key=os.getenv("CUBE_API_KEY"), proxy_node_ip=os.getenv("CUBE_PROXY_NODE_IP"),
        proxy_port=int(os.getenv("CUBE_PROXY_PORT_HTTP", "80")),
        sandbox_domain=os.getenv("CUBE_SANDBOX_DOMAIN", "cube.app"),
        request_timeout=settings.request_timeout_seconds, idle_seconds=settings.idle_seconds,
        cpu_count=settings.max_cpu_count, memory_mb=settings.max_memory_mb,
        allow_internet_access=settings.allow_internet_access, max_output_bytes=settings.max_output_bytes,
        file_platform=os.getenv("SANDBOX_FILE_PLATFORM", "sandbox"),
        file_root=str(_Path(__file__).resolve().parent.parent / os.getenv("SANDBOX_FILE_ROOT", "data/sandbox_files")),
        host_file_root=os.getenv("CUBE_HOST_FILE_ROOT") or None,
    )


def _start_sandbox() -> None:
    global SANDBOX_MANAGER
    if not _enabled("ENABLE_SANDBOX"):
        return
    if not CONFIG.auth.enabled:
        raise ValueError("ENABLE_SANDBOX requires account authentication.")
    settings = CONFIG.sandbox
    provider = _build_sandbox_provider()
    store = storage.build_sandbox_store()
    SANDBOX_MANAGER = SandboxManager(
        store, provider, max_active=settings.max_active, execution_seconds=settings.execution_seconds,
        idle_seconds=settings.idle_seconds, request_timeout=settings.request_timeout_seconds,
        max_input_bytes=settings.max_input_bytes, max_output_bytes=settings.max_output_bytes,
    )


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    """Own process executors and keep stores open until foreground work drains."""

    global MCP_MANAGER, RAG_REPOSITORY, RAG_PIPELINE, RAG_INGESTION, MEMORY_MANAGER, SESSION_STORE
    global JOB_RUNNER, CHECKPOINT_STORE, STEERING_STORE, RAG_EMBEDDINGS, SKILL_REPOSITORY
    global SANDBOX_MANAGER, EXPERIENCE_SERVICE
    global RUN_EXECUTOR, LLM_CLIENT_POOL, LOOP_MONITOR, MODEL_NAME
    manager = None
    try:
        loop = asyncio.get_running_loop()
        io = RunExecutor(CONFIG.server.io_threads, name="io")
        loop.set_default_executor(io)
        execution_threads = CONFIG.server.execution_threads or (
            2 * CONFIG.gateway.max_concurrency if CONFIG.gateway.enabled else 32
        )
        RUN_EXECUTOR = RunExecutor(execution_threads, name="run")
        LLM_CLIENT_POOL = LLMClientPool(loop)
        set_default_client_pool(LLM_CLIENT_POOL)
        try:
            MODEL_NAME = await asyncio.to_thread(lambda: getattr(_build_llm(), "model", "mock"))
            await asyncio.to_thread(_build_fast_llm)
        except Exception as exc:
            MODEL_NAME = None
            try:
                log_event(logger, logging.WARNING, "llm.client.prewarm_failed", error_type=type(exc).__name__)
            except Exception:
                pass
        if GATEWAY is not None:
            METRICS.gauge_callback(
                "agent_gateway_free_slots", "Available admission slots",
                lambda: GATEWAY.concurrency_guard.available,
            )
            METRICS.gauge_callback(
                "agent_gateway_queued", "Requests waiting for admission",
                lambda: GATEWAY.queue.size,
            )
        if CONFIG.server.metrics_enabled or _enabled("METRICS_ENABLED"):
            LOOP_MONITOR = EventLoopLagMonitor(CONFIG.server.loop_lag_interval_seconds)
            await LOOP_MONITOR.start()
        if CONFIG.auth.enabled:
            store = await asyncio.to_thread(storage.build_auth_store)
            _app.state.auth_service = AuthService(store, session_seconds=CONFIG.auth.session_seconds, max_hashes=CONFIG.auth.max_parallel_hashes)
        await asyncio.to_thread(_start_sandbox)
        await asyncio.to_thread(_start_skills)
        await asyncio.to_thread(_start_rag)
        await asyncio.to_thread(_start_memory)
        SESSION_STORE = await asyncio.to_thread(_start_session_store)
        EXPERIENCE_SERVICE = await asyncio.to_thread(_start_experience)
        JOB_RUNNER, CHECKPOINT_STORE = await asyncio.to_thread(_start_jobs)
        STEERING_STORE = await asyncio.to_thread(storage.build_steering_store)
        await asyncio.to_thread(_migrate_checkpoint_users)
        if _fetch_mcp_enabled():
            try:
                from agent.mcp import MCPManager, MCPServerConfig, uv_tool_command
            except ModuleNotFoundError as exc:
                if exc.name == "mcp":
                    raise RuntimeError(
                        "Fetch MCP is enabled but the MCP SDK is missing. "
                        "Install dependencies with: python -m pip install -r requirements.txt"
                    ) from exc
                raise
            command, args = uv_tool_command("mcp-server-fetch")
            args = _fetch_server_args(args)
            fetch = MCPServerConfig.stdio(
                name="fetch", command=command, args=args,
                env={"PYTHONIOENCODING": "utf-8"},
                connect_timeout=float(os.getenv("MCP_FETCH_CONNECT_TIMEOUT", "90")),
                call_timeout=float(os.getenv("MCP_FETCH_CALL_TIMEOUT", "60")),
            )
            manager = MCPManager([fetch])
            tools = await asyncio.to_thread(manager.connect_all)
            REGISTRY.register_many(tools)
            MCP_MANAGER = manager
        yield
    finally:
        def log_cleanup_failure(event: str, exc: Exception) -> None:
            try:
                log_event(logger, logging.WARNING, event, error_type=type(exc).__name__)
            except Exception:
                # Shutdown must continue even if a logging handler has already closed.
                pass

        async def cleanup(function: Any, *args: Any) -> None:
            try:
                await asyncio.to_thread(function, *args)
            except Exception as exc:
                log_cleanup_failure("server.cleanup.failed", exc)

        if LOOP_MONITOR is not None:
            try:
                await LOOP_MONITOR.stop()
            except Exception as exc:
                log_cleanup_failure("server.monitor.stop_failed", exc)
        if RUN_EXECUTOR is not None:
            await cleanup(RUN_EXECUTOR.shutdown, True)
        if SANDBOX_MANAGER is not None:
            await cleanup(SANDBOX_MANAGER.close)
            SANDBOX_MANAGER = None
        SKILL_REPOSITORY = None
        if JOB_RUNNER is not None:
            # Jobs still running are cancelled rather than waited on: an
            # in-flight half-hour job would otherwise block shutdown for
            # half an hour. Their records stay in the store, so the next
            # process can see that they were interrupted.
            await cleanup(JOB_RUNNER.close)
        JOB_RUNNER = None
        await cleanup(storage.close_store, CHECKPOINT_STORE)
        CHECKPOINT_STORE = InMemoryCheckpointStore()
        await cleanup(storage.close_store, STEERING_STORE)
        STEERING_STORE = InMemorySteeringStore()
        if manager is not None:
            await cleanup(manager.close)
        MCP_MANAGER = None
        if RAG_REPOSITORY is not None:
            await cleanup(RAG_REPOSITORY.close)
        if RAG_EMBEDDINGS is not None:
            await cleanup(RAG_EMBEDDINGS.close)
        RAG_EMBEDDINGS = None
        RAG_REPOSITORY = None
        RAG_PIPELINE = None
        RAG_INGESTION = None
        if MEMORY_MANAGER is not None:
            dictionary = getattr(MEMORY_MANAGER, "semantic_dictionary", None)
            if dictionary is not None:
                await cleanup(dictionary.close)
            await cleanup(storage.close_store, MEMORY_MANAGER.repository)
        MEMORY_MANAGER = None
        if EXPERIENCE_SERVICE is not None:
            await cleanup(EXPERIENCE_SERVICE.repository.close)
        EXPERIENCE_SERVICE = None
        await cleanup(storage.close_store, SESSION_STORE)
        SESSION_STORE = InMemorySessionStore()
        if getattr(_app.state, "auth_service", None) is not None:
            await cleanup(_app.state.auth_service.store.close)
            _app.state.auth_service = None
        if LLM_CLIENT_POOL is not None:
            idle = False
            try:
                idle = await asyncio.to_thread(_CLEANUP_SUPERVISOR.wait_until_idle, 5.0)
            except Exception as exc:
                log_cleanup_failure("worker.cleanup.wait_failed", exc)
            if not idle:
                try:
                    log_event(logger, logging.WARNING, "llm.client.close_deferred",
                              pending_count=_CLEANUP_SUPERVISOR.pending_count)
                except Exception:
                    pass
            try:
                await LLM_CLIENT_POOL.aclose(close_sync=idle)
            except Exception as exc:
                log_cleanup_failure("llm.client.close_failed", exc)
        set_default_client_pool(None)
        LLM_CLIENT_POOL = None
        RUN_EXECUTOR = None
        LOOP_MONITOR = None
        MODEL_NAME = None
        METRICS.unregister_callback("agent_gateway_free_slots")
        METRICS.unregister_callback("agent_gateway_queued")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Agent Harness API",
    description="ReAct agent with SSE streaming — no LangChain, pure Python.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(RequestCancellationMiddleware)
app.add_middleware(RequestLoggingMiddleware)
install_auth(app, CONFIG.auth)
install_metrics(app, CONFIG.server)
install_sandbox(app, lambda: SANDBOX_MANAGER)
install_experience(
    app, get_service=lambda: EXPERIENCE_SERVICE, get_session_store=lambda: SESSION_STORE,
    get_scope=lambda: {"namespace": MEMORY_NAMESPACE, "subject_id": memory_subject(MEMORY_SUBJECT_ID)},
    build_llm=lambda: _build_fast_llm(),
)
@app.post("/api/ocr")
async def parse_uploaded_image(request: Request) -> Dict[str, Any]:
    return await upload_image(request, ocr_config=CONFIG.ocr)


# -- Pydantic models -------------------------------------------------------
class RunRequest(BaseModel):
    task: str
    lesson_ids: List[str] = Field(default_factory=list, max_length=3)
    lesson_versions: Dict[str, StrictInt] = Field(default_factory=dict)
    lesson_scenario: str = Field(default="", max_length=80)
    # None (the default) lets the Leader and each Worker use their own
    # independent step budget from config/agent.yaml -- see
    # _build_leader_runtime. Passing a value overrides both with that one
    # number, same as before this was configurable.
    max_steps: Optional[int] = None
    conversation_id: Optional[str] = Field(
        default=None,
        description="Pass back the conversation_id from a prior response to "
        "continue that conversation. Omit it to start a new one.",
    )


class SteerRequest(BaseModel):
    submission_id: str = Field(min_length=1, max_length=128)
    text: str = Field(min_length=1, max_length=16000)


class RAGDocumentRequest(BaseModel):
    logical_id: str = Field(min_length=1, max_length=300)
    title: str = Field(min_length=1, max_length=500)
    content: str = Field(min_length=1)
    source_url: str = ""
    publisher: str = "unknown"
    document_type: str = "reference"
    jurisdiction: str = ""
    language: str = "zh-CN"
    version: str = "1"
    published_at: _dt | None = None
    effective_at: _dt | None = None
    reviewed_at: _dt | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RAGDocumentResponse(BaseModel):
    document_id: str
    logical_id: str
    status: str
    version: str
    chunk_count: int
    skipped: bool
    supersedes_id: str | None = None
    warnings: list[str]


def _result_citations(result: Any) -> Dict[str, Any]:
    """Only this Leader's evidence can resolve this answer's bare [E#] labels."""
    return build_citation_snapshot(
        getattr(result, "rag_results", []),
        truncated=getattr(result, "rag_trace_truncated", False),
    )


class RunResponse(BaseModel):
    answer: str
    success: bool
    steps: int
    tokens: int
    stop_reason: str
    trajectory: list[dict[str, Any]]
    user_message_id: Optional[str] = None
    assistant_message_id: Optional[str] = None
    feedback_message: Optional[str] = None
    routing: Optional[Dict[str, Any]] = None
    rag_results: List[Dict[str, Any]] = Field(default_factory=list)
    rag_trace_truncated: bool = False
    citations: Dict[str, Any] = Field(default_factory=lambda: build_citation_snapshot([]))
    request_run_id: Optional[str] = None
    steering: Dict[str, Any] = Field(default_factory=dict)
    root_run_id: Optional[str] = None
    subagents: List[dict[str, Any]] = Field(default_factory=list)
    usage_complete: bool = True
    conversation_id: Optional[str] = Field(
        default=None,
        description="Echoes the conversation this run belongs to; pass it "
        "back on the next request to continue. Absent when the caller "
        "didn't ask for continuation.",
    )
    run_id: Optional[str] = Field(
        default=None,
        description="Identifies a suspended run or a preserved checkpoint after "
        "a retryable preparation failure. POST /api/runs/{run_id}/resume once "
        "the pending jobs or required configuration are ready.",
    )
    resume_available: bool = Field(
        default=False, description="A checkpoint remains available for a later resume attempt.",
    )
    resume_message: Optional[str] = None
    pending_job_ids: list[str] = Field(
        default_factory=list,
        description="Jobs the suspended run is waiting on. Poll them with "
        "GET /api/jobs/{job_id}.",
    )

    @classmethod
    def from_result(
        cls,
        r: AgentResult,
        *,
        conversation_id: Optional[str] = None,
        run_id: Optional[str] = None,
        subagents: Optional[List[dict[str, Any]]] = None,
        resume_message: Optional[str] = None,
        routing: Optional[Dict[str, Any]] = None,
        user_message_id: Optional[str] = None,
        assistant_message_id: Optional[str] = None,
        feedback_message: Optional[str] = None,
    ) -> "RunResponse":
        return cls(
            answer=r.answer,
            success=r.success,
            steps=r.steps,
            tokens=r.tokens,
            stop_reason=r.stop_reason,
            trajectory=r.trajectory,
            user_message_id=user_message_id,
            assistant_message_id=assistant_message_id,
            feedback_message=feedback_message,
            routing=routing,
            rag_results=list(getattr(r, "rag_results", [])),
            rag_trace_truncated=getattr(r, "rag_trace_truncated", False),
            citations=_result_citations(r),
            root_run_id=getattr(r, "root_run_id", None),
            usage_complete=getattr(
                r, "usage_complete", (getattr(r, "token_budget", None) or {}).get("usage_complete", True),
            ),
            subagents=(subagents if subagents is not None else [
                item.to_dict(include_trajectory=True)
                for item in getattr(r, "subagents", [])
            ]),
            conversation_id=conversation_id,
            run_id=run_id,
            resume_available=run_id is not None,
            resume_message=resume_message,
            pending_job_ids=list(getattr(r, "pending_job_ids", []) or []),
        )


def _worker_result_snapshot(
    orchestrator: MultiAgentOrchestrator, result: MultiAgentRunResult,
) -> Tuple[MultiAgentRunResult, List[Dict[str, Any]]]:
    """Include usage that became known while request cleanup was running."""

    usage_complete = orchestrator.usage_complete(result.root_run_id)
    accounting = orchestrator.token_budget_for_run(result.root_run_id)
    children = orchestrator.results_for_run(result.root_run_id)
    result = replace(
        result, subagents=children, token_budget=accounting,
        usage_complete=usage_complete,
        # run_leader's ledger snapshot predates Worker cleanup; a request it
        # still held would be restored as unknown usage and block the resume.
        checkpoint=orchestrator.attach_root_budget(result.root_run_id, result.checkpoint),
        tokens=(accounting["total_tokens"] if accounting is not None else
                result.tokens - sum(child.tokens for child in result.subagents)
                + sum(child.tokens for child in children)),
    )
    return result, orchestrator.result_payloads_for_run(
        result.root_run_id, include_trajectory=True,
    )


# -- Endpoints -------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the Agent Playground UI."""
    playground = _REPO_ROOT / "web" / "playground.html"
    if not playground.exists():
        raise HTTPException(404, "playground.html not found")
    return HTMLResponse(playground.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    """Health check plus the two saturation numbers worth watching.

    ``free_slots``/``queued`` are what tell a load balancer (or a human
    reading a dashboard) whether 503s are coming: a queue that is
    persistently non-empty means ``gateway.max_concurrency`` is below what
    this deployment actually needs.
    """

    model = MODEL_NAME
    if model is None:
        model = await run_in_thread(lambda: getattr(_build_llm(), "model", "mock"))
    payload = {
        "status": "ok",
        "model": model,
        "tools": len(REGISTRY),
        "providers": {tier: gate.snapshot() for tier, gate in PROVIDER_GATES.items()},
    }
    if GATEWAY is not None:
        payload["gateway"] = {
            "max_concurrency": CONFIG.gateway.max_concurrency,
            "free_slots": GATEWAY.concurrency_guard.available,
            "queued": GATEWAY.queue.size,
            "rate_limit": CONFIG.gateway.rate_limit,
            "max_queue": GATEWAY.queue.max_size,
            "users": GATEWAY.snapshot_users(),
        }
    if RUN_EXECUTOR is not None:
        payload["executor"] = {
            "active": RUN_EXECUTOR.active,
            "queued": RUN_EXECUTOR.queued,
            "max_workers": RUN_EXECUTOR.max_workers,
        }
    return payload


@app.post("/api/rag/documents", response_model=RAGDocumentResponse, status_code=201)
async def ingest_rag_document(payload: RAGDocumentRequest, request: Request):
    """Validate, chunk, index, and atomically publish one corpus document."""
    if RAG_INGESTION is None:
        raise HTTPException(503, "RAG is disabled. Set ENABLE_RAG=1 and restart the server.")
    expected_token = os.getenv("RAG_ADMIN_TOKEN", "")
    supplied_token = request.headers.get("X-RAG-Admin-Token", "")
    if not expected_token:
        raise HTTPException(503, "Corpus writes are disabled until RAG_ADMIN_TOKEN is configured.")
    if not hmac.compare_digest(supplied_token, expected_token):
        raise HTTPException(401, "Invalid corpus administration token.")
    maximum_bytes = int(os.getenv("RAG_MAX_DOCUMENT_BYTES", str(5 * 1024 * 1024)))
    if len(payload.content.encode("utf-8")) > maximum_bytes:
        raise HTTPException(413, f"Document exceeds the {maximum_bytes}-byte ingestion limit.")
    dates = {
        key: value for key, value in {
            "published_at": payload.published_at,
            "effective_at": payload.effective_at,
            "reviewed_at": payload.reviewed_at,
        }.items() if value is not None
    }
    try:
        result = await asyncio.to_thread(
            RAG_INGESTION.ingest_text,
            logical_id=payload.logical_id,
            title=payload.title,
            content=payload.content,
            source_url=payload.source_url,
            publisher=payload.publisher,
            document_type=payload.document_type,
            jurisdiction=payload.jurisdiction,
            language=payload.language,
            version=payload.version,
            metadata=payload.metadata,
            **dates,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        log_event(logger, logging.ERROR, "rag.ingestion.failed", exc_info=True)
        raise HTTPException(503, "Corpus indexing failed; the document was not published.") from exc
    log_event(
        logger, logging.INFO, "rag.ingestion.completed",
        document_id=result.document.id, logical_id=result.document.logical_id,
        chunk_count=len(result.chunks), skipped=result.skipped,
    )
    return RAGDocumentResponse(
        document_id=result.document.id,
        logical_id=result.document.logical_id,
        status=result.document.status.value,
        version=result.document.version,
        chunk_count=len(result.chunks),
        skipped=result.skipped,
        supersedes_id=result.document.supersedes_id,
        warnings=result.warnings,
    )


@app.get("/api/tools")
async def list_tools():
    orchestrator, leader = _build_leader_runtime()
    try:
        return {"tools": leader.tools.schemas()}
    finally:
        close_worker_runtime(orchestrator)


@app.get("/api/memory")
async def list_memory() -> Dict[str, Any]:
    """Inspect active memory and the derived summary for this local user."""
    manager = _require_memory()

    def _list():
        records = manager.repository.list_records(
            namespace=MEMORY_NAMESPACE, subject_id=memory_subject(MEMORY_SUBJECT_ID), status=MemoryStatus.ACTIVE,
        )
        now = _dt.now(_tz.utc)
        records = [record for record in records if record.pinned or record.expires_at is None or record.expires_at > now]
        return {
            "namespace": MEMORY_NAMESPACE, "subject_id": memory_subject(MEMORY_SUBJECT_ID),
            "records": [_memory_record_payload(r) for r in sorted(records, key=lambda r: r.created_at)],
            "summary": manager.memory_summary(namespace=MEMORY_NAMESPACE, subject_id=memory_subject(MEMORY_SUBJECT_ID)),
        }

    return await asyncio.to_thread(_list)


def _require_memory() -> MemoryManager:
    if MEMORY_MANAGER is None:
        raise HTTPException(404, "Long-term memory is not enabled (set ENABLE_LONG_TERM_MEMORY=1).")
    return MEMORY_MANAGER


def _memory_record_payload(record: MemoryRecord) -> Dict[str, Any]:
    return {
        "id": record.id, "content": record.content, "kind": record.kind.value,
        "status": record.status.value, "version": record.version,
        "created_at": record.created_at.isoformat(), "updated_at": record.updated_at.isoformat(),
        "source_run_id": record.source_run_id, "source_type": record.source_type,
        "source_ref": record.source_ref, "fact_key": record.fact_key, "scope": record.scope,
        "source_quote": record.metadata.get("source_quote", ""),
        "temporal_scope": record.metadata.get("temporal_scope", "current"),
        "observed_at": record.observed_at.isoformat(), "evidence_kind": record.evidence_kind.value,
    }


def _memory_candidate_payload(candidate: MemoryCandidate) -> Dict[str, Any]:
    return {
        "id": candidate.id, "content": candidate.content, "kind": candidate.kind.value,
        "source_run_id": candidate.source_run_id, "source_type": candidate.source_type,
        "source_ref": candidate.source_ref, "fact_key": candidate.fact_key,
        "scope": candidate.scope, "sensitivity": candidate.sensitivity.value,
        "source_quote": candidate.metadata.get("source_quote", ""),
        "temporal_scope": candidate.metadata.get("temporal_scope", "current"),
        "observed_at": candidate.observed_at.isoformat(), "evidence_kind": candidate.evidence_kind.value,
    }


def _memory_in_scope(candidate: MemoryCandidate) -> bool:
    return candidate.namespace == MEMORY_NAMESPACE and candidate.subject_id == memory_subject(MEMORY_SUBJECT_ID)


def _memory_conflict_payload(manager: MemoryManager, proposal: MemoryProposal) -> Dict[str, Any]:
    existing = []
    for record_id in proposal.related_record_ids:
        record = manager.repository.get(record_id)
        if record is not None and record.namespace == MEMORY_NAMESPACE and record.subject_id == memory_subject(MEMORY_SUBJECT_ID):
            existing.append(_memory_record_payload(record))
    return {
        "id": proposal.id, "candidate": _memory_candidate_payload(proposal.candidate),
        "reason": proposal.reason, "existing_records": existing,
        "related_record_ids": [record["id"] for record in existing],
        "expected_versions": {record["id"]: proposal.expected_versions.get(record["id"]) for record in existing},
        "status": proposal.status.value, "created_at": proposal.created_at.isoformat(),
    }


@app.get("/api/memory/conflicts")
async def list_memory_conflicts() -> Dict[str, Any]:
    """List durable, unresolved consolidation proposals for this local user."""
    manager = _require_memory()

    def _list() -> Dict[str, Any]:
        proposals = manager.conflicts(namespace=MEMORY_NAMESPACE, subject_id=memory_subject(MEMORY_SUBJECT_ID))
        return {"conflicts": [_memory_conflict_payload(manager, p) for p in proposals if _memory_in_scope(p.candidate)]}

    return await asyncio.to_thread(_list)


class MemoryConflictResolution(str, Enum):
    USE_CANDIDATE = "use_candidate"
    KEEP_EXISTING = "keep_existing"


class MemoryConflictRequest(BaseModel):
    resolution: MemoryConflictResolution
    replace_record_ids: Optional[List[str]] = Field(default=None, max_length=50)


@app.post("/api/memory/conflicts/{proposal_id}/resolve")
async def resolve_memory_conflict(proposal_id: str, req: MemoryConflictRequest) -> Dict[str, Any]:
    """Apply a scoped decision; the manager atomically checks record versions."""
    manager = _require_memory()

    def _resolve() -> Dict[str, Any]:
        proposal = manager.repository.get_proposal(proposal_id)
        if proposal is None or not _memory_in_scope(proposal.candidate):
            raise HTTPException(404, "Memory conflict not found.")
        try:
            options: Dict[str, Any] = {"resolution": req.resolution.value}
            if req.replace_record_ids is not None:
                options["replace_record_ids"] = req.replace_record_ids
            record = manager.resolve_conflict(proposal_id, **options)
        except MemoryNotFoundError as exc:
            raise HTTPException(404, "Memory conflict not found.") from exc
        except (MemoryProtectedError, ValueError) as exc:
            raise HTTPException(409, "This decision cannot be applied to the current memory. Refresh and review the replacement targets.") from exc
        return {"proposal_id": proposal_id, "resolution": req.resolution.value,
                "record": _memory_record_payload(record) if record is not None else None}

    return await asyncio.to_thread(_resolve)


@app.get("/api/memory/pending")
async def list_pending_memory() -> Dict[str, Any]:
    """List permission requests, which currently last only for this process."""
    manager = _require_memory()
    candidates = await asyncio.to_thread(manager.pending_candidates)
    return {"candidates": [_memory_candidate_payload(c) for c in candidates if _memory_in_scope(c)], "durable": False}


async def _decide_pending_memory(candidate_id: str, *, confirm: bool) -> Dict[str, Any]:
    manager = _require_memory()

    def _decide() -> Dict[str, Any]:
        candidate = next((c for c in manager.pending_candidates() if c.id == candidate_id and _memory_in_scope(c)), None)
        if candidate is None:
            raise HTTPException(404, "Pending memory request not found.")
        try:
            if confirm:
                record = manager.confirm(candidate_id)
                return {"candidate_id": candidate_id, "confirmed": True,
                        "record": _memory_record_payload(record) if record is not None else None}
            if not manager.reject(candidate_id):
                raise HTTPException(409, "This memory request was already handled. Refresh memory.")
        except MemoryNotFoundError as exc:
            raise HTTPException(409, "This memory request was already handled. Refresh memory.") from exc
        except (MemoryProtectedError, ValueError) as exc:
            raise HTTPException(409, "This memory request cannot be saved. Refresh memory.") from exc
        return {"candidate_id": candidate_id, "confirmed": False}

    return await asyncio.to_thread(_decide)


@app.post("/api/memory/pending/{candidate_id}/confirm")
async def confirm_pending_memory(candidate_id: str) -> Dict[str, Any]:
    return await _decide_pending_memory(candidate_id, confirm=True)


@app.post("/api/memory/pending/{candidate_id}/reject")
async def reject_pending_memory(candidate_id: str) -> Dict[str, Any]:
    return await _decide_pending_memory(candidate_id, confirm=False)


@app.post("/api/run", response_model=RunResponse)
async def run(req: RunRequest):
    recovery = _new_request_run(req.task, req.conversation_id, req.max_steps)
    steering = Steering(STEERING_STORE, recovery.record.run_id)
    keep_open = False
    steering_registered = False
    try:
        await run_in_thread(recovery.begin)
        await run_in_thread(steering.store.register, steering.request_run_id, recovery.record.user_id)
        steering_registered = True
        with use_steering(steering):
            response = await _run_request(req, recovery)
        keep_open = response.stop_reason == SUSPENDED_STOP_REASON
        if response.stop_reason == "finished":
            await run_in_thread(recovery.complete)
        if not keep_open:
            await run_in_thread(steering.store.close, steering.request_run_id, response.stop_reason)
        response.request_run_id = steering.request_run_id
        response.steering = await run_in_thread(
            steering.store.snapshot, steering.request_run_id, recovery.record.user_id,
        )
        return response
    except HTTPException:
        await run_in_thread(recovery.complete)
        raise
    finally:
        if steering_registered and not keep_open:
            await run_in_thread(steering.store.close, steering.request_run_id, "interrupted")
        await run_in_thread(recovery.interrupt)


@app.post("/api/runs/{request_run_id}/steer")
async def steer_run(request_run_id: str, req: SteerRequest) -> Dict[str, Any]:
    """Accept once under the same store lock that commits the final answer."""
    user = current_user.get()
    try:
        return await run_in_thread(
            STEERING_STORE.enqueue, request_run_id, req.submission_id, req.text,
            user.user_id if user else None,
        )
    except (SteeringNotFoundError, SteeringOwnershipError):
        raise HTTPException(404, "Run not found.") from None
    except SteeringClosedError:
        raise HTTPException(409, "This task has ended and no longer accepts supplemental instructions.") from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/runs/{request_run_id}/steer")
async def steer_status(request_run_id: str) -> Dict[str, Any]:
    user = current_user.get()
    try:
        return await run_in_thread(
            STEERING_STORE.snapshot, request_run_id, user.user_id if user else None,
        )
    except (SteeringNotFoundError, SteeringOwnershipError):
        raise HTTPException(404, "Run not found.") from None


async def _run_request(req: RunRequest, recovery: RequestRun) -> RunResponse:
    """Run the request through a Leader with optional delegation tools.

    Stateless by default, matching every run before this endpoint knew
    conversations existed. Only when the caller sets ``conversation_id`` —
    a client-generated id, reused across calls to continue a conversation —
    does the run get threaded onto that conversation's stored history via
    :class:`SessionContextProvider`, with the turn persisted to
    ``SESSION_STORE`` afterwards. See ``agent/memory/context.py`` for why a
    stateless ``ReActLoop.run()`` needs this at all.
    """

    extra_providers: List[ContextProvider] = _experience_providers(
        req.lesson_ids, req.lesson_scenario, req.lesson_versions,
    )
    session_provider: Optional[SessionContextProvider] = None
    if req.conversation_id:
        session_provider = SessionContextProvider(
            SESSION_STORE,
            conversation_key(req.conversation_id),
            llm=_build_fast_llm(),
            recent_window=CONFIG.session.recent_window,
            summarize_beyond=CONFIG.session.summarize_beyond,
        )
        extra_providers.append(session_provider)

    def execute():
        plan = _plan_run(req.task)
        resume_from = None
        routing = _routing_payload(plan)
        if req.lesson_ids:
            routing["reason"] = "Selected lessons require the standard context-aware route."
            routing["phase"] = "experience_context"
            if plan.route is Route.DIRECT:
                routing["execution_route"] = Route.REACT.value
        if plan.route is Route.DIRECT and CONFIG.router.act_on_direct and not req.lesson_ids:
            direct = _run_direct(plan, req.max_steps)
            resume_from = _handoff_checkpoint(direct, req.max_steps)
            if resume_from is None:
                return direct, [], routing
            routing = _routing_payload(plan, phase="escalated")
        build_started = time.perf_counter()
        try:
            orchestrator, leader = _build_leader_runtime(
                req.max_steps,
                extra_context_providers=extra_providers,
                attach_rag=plan.needs_retrieval,
                skill_names=plan.skill_names,
                conversation_id=req.conversation_id,
            )
        finally:
            _record_runtime_build("run", build_started)
        try:
            run_options = {"resume_from": resume_from} if resume_from is not None else {}
            result = orchestrator.run_leader(leader, plan.task, **run_options)
            result = replace(result, checkpoint=_attach_citation_state(result.checkpoint, leader))
        finally:
            try:
                unfinished = close_worker_runtime(orchestrator, execution_policy=getattr(leader, "tool_execution", None))
            except BaseException:
                recovery.preserve_claim()
                raise
            if unfinished:
                recovery.preserve_claim()
                raise HTTPException(503, "Worker cleanup is still pending. Fetch unfinished tasks to inspect this run.")
        result, subagents = _worker_result_snapshot(orchestrator, result)
        return result, subagents, routing

    measurement = _RunMeasurement("run")
    try:
        ticket = await _admit()
    except GatewayError as exc:
        raise _gateway_http_error(exc) from exc
    stop_reason = "error"
    try:
        measurement.start()
        with use_executor(RUN_EXECUTOR):
            result, subagents, routing = await run_in_thread(execute)
        stop_reason = result.stop_reason
    except (asyncio.CancelledError, ExecutionCancelled):
        stop_reason = "cancelled"
        raise
    finally:
        try:
            measurement.finish(stop_reason)
        finally:
            if ticket is not None:
                ticket.release()

    if result.stop_reason == SUSPENDED_STOP_REASON:
        # Nothing is recorded on the conversation yet: the run has not
        # produced an answer, and persisting a half-finished one would
        # show up as the assistant's reply on the next reload.
        run_id = await run_in_thread(
            _save_checkpoint, req.task, result, req.conversation_id, recovery=recovery
        )
        return RunResponse.from_result(
            result, conversation_id=req.conversation_id, run_id=run_id,
            subagents=subagents, routing=routing,
        )

    user_message_id = assistant_message_id = feedback_message = None
    if session_provider is not None:
        if is_limit_stop(result.stop_reason):
            user_message_id = await run_in_thread(
                session_provider.record_user_message, req.task, request_run_id=recovery.record.run_id,
            )
            assistant_message_id, feedback_message = await run_in_thread(
                _record_limit_feedback, session_provider, user_message_id, result.stop_reason,
            )
        else:
            user_message_id, stored_assistant_id = await run_in_thread(
                session_provider.record_turn, req.task, result.answer,
                completed=result.stop_reason == "finished", request_run_id=recovery.record.run_id,
                citations=_result_citations(result),
            )
            if result.stop_reason == "finished":
                assistant_message_id = stored_assistant_id
    return RunResponse.from_result(
        result, conversation_id=req.conversation_id, subagents=subagents, routing=routing,
        user_message_id=user_message_id, assistant_message_id=assistant_message_id,
        feedback_message=feedback_message,
    )


def _record_limit_feedback(
    provider: SessionContextProvider, user_message_id: Optional[str], stop_reason: str,
) -> Tuple[Optional[str], Optional[str]]:
    """Persist only a bounded runtime receipt, never partial model reasoning."""
    if not user_message_id or not is_limit_stop(stop_reason):
        return None, None
    message = limit_feedback_message(stop_reason)
    message_id = provider.record_assistant_message(
        message, in_reply_to=user_message_id, completed=False,
        feedback_eligible=True, stop_reason=stop_reason, message_kind="run_outcome",
    )
    return message_id, message


def _save_checkpoint(
    task: str, result, conversation_id: Optional[str], *, recovery: Optional[RequestRun] = None,
) -> str:
    if recovery is not None:
        return recovery.suspend(result)
    run_id = uuid.uuid4().hex[:12]
    user = current_user.get()
    if user is not None:
        app.state.auth_service.store.own_resource("run", run_id, user.user_id)
    CHECKPOINT_STORE.save(
        RunCheckpoint(
            run_id=run_id,
            task=task,
            checkpoint=result.checkpoint or {},
            pending_job_ids=list(result.pending_job_ids),
            conversation_id=conversation_id,
            user_id=user.user_id if user is not None else None,
        )
    )
    log_event(
        logger,
        logging.INFO,
        "run.suspended.saved",
        run_id=run_id,
        pending_job_ids=list(result.pending_job_ids),
    )
    return run_id


@app.get("/api/jobs/{job_id}")
async def job_status(job_id: str):
    """Current state of one long-running job."""

    if JOB_RUNNER is None:
        raise HTTPException(503, "Long-running jobs are disabled (jobs.enabled).")
    job = await asyncio.to_thread(_request_job_runner().get, job_id)
    if job is None:
        raise HTTPException(404, f"Unknown job_id {job_id!r}.")
    return job.to_dict()


@app.delete("/api/jobs/{job_id}")
async def cancel_job(job_id: str):
    """Stop a long-running job whose result is no longer needed."""

    if JOB_RUNNER is None:
        raise HTTPException(503, "Long-running jobs are disabled (jobs.enabled).")
    job = await asyncio.to_thread(_request_job_runner().cancel, job_id)
    if job is None:
        raise HTTPException(404, f"Unknown job_id {job_id!r}.")
    return job.to_dict(include_result=False)


def _unfinished_payload(stored: RunCheckpoint) -> Dict[str, Any]:
    jobs = []
    runner = _request_job_runner()
    if runner is not None:
        for job_id in stored.pending_job_ids:
            job = runner.get(job_id)
            if job is not None:
                jobs.append({"job_id": job.job_id, "tool_name": job.tool_name,
                             "status": job.status.value, "progress": job.progress[:1000]})
    state = RunStatus(stored.status)
    legacy = state == RunStatus.SUSPENDED and not _has_root_ledger(stored.checkpoint)
    if legacy:
        state = RunStatus.INTERRUPTED
    status = "claimed" if stored.claim_owner and state != RunStatus.RUNNING else state.value
    resumable = state == RunStatus.SUSPENDED and not stored.claim_owner
    ready = (resumable and len(jobs) == len(stored.pending_job_ids)
             and all(job["status"] not in ("pending", "running") for job in jobs))
    messages = {
        "running": "Execution or cleanup is in progress. After a server crash, operator review is required.",
        "claimed": "A resume attempt owns this task. Do not replay it while its outcome is unknown.",
        "interrupted": "There is no resumable checkpoint. Review the original task before restarting; earlier actions may already have completed.",
        "suspended": "Ready to resume." if ready else "Waiting for background jobs or unavailable job records. Refresh to check again.",
    }
    return {
        "run_id": stored.run_id,
        "request_run_id": stored.run_id,
        "status": status,
        "task": stored.task,
        "conversation_id": stored.conversation_id,
        "created_at": stored.created_at,
        "updated_at": stored.updated_at,
        "pending_jobs": jobs,
        "ready": ready,
        "resume_available": resumable,
        "restart_available": state == RunStatus.INTERRUPTED and not stored.claim_owner,
        "message": LEGACY_CHECKPOINT_MESSAGE if legacy and status == "interrupted" else messages[status],
    }


@app.get("/api/runs")
async def unfinished_runs(limit: int = 20, cursor: Optional[str] = None) -> Dict[str, Any]:
    """Discover only this account's unfinished work; reading never starts execution."""
    if isinstance(limit, bool) or not 1 <= limit <= 100:
        raise HTTPException(422, "Limit must be between 1 and 100.")
    before = None
    if cursor is not None:
        try:
            if len(cursor) > 256:
                raise ValueError()
            value = json.loads(base64.b64decode(cursor, altchars=b"-_", validate=True))
            if (not isinstance(value, list) or len(value) != 2
                    or isinstance(value[0], bool) or not isinstance(value[0], (int, float))
                    or not math.isfinite(value[0]) or not isinstance(value[1], str)
                    or not 1 <= len(value[1]) <= 128):
                raise ValueError()
            before = (float(value[0]), value[1])
        except (ValueError, TypeError, UnicodeError):
            raise HTTPException(422, "Invalid unfinished-task cursor.") from None
    user = current_user.get()
    store = CHECKPOINT_STORE

    def discover() -> Dict[str, Any]:
        rows = store.list_for_user(user.user_id if user else None, limit=limit + 1, before=before)
        selected = rows[:limit]
        next_cursor = None
        if len(rows) > limit:
            last = selected[-1]
            next_cursor = base64.urlsafe_b64encode(json.dumps([last.created_at, last.run_id]).encode()).decode()
        return {"runs": [_unfinished_payload(row) for row in selected], "next_cursor": next_cursor}

    return await run_in_thread(discover)


@app.get("/api/runs/{run_id}")
async def suspended_run(run_id: str):
    stored = await run_in_thread(CHECKPOINT_STORE.load, run_id)
    if stored is None:
        raise HTTPException(404, f"Unknown or already-resumed run_id {run_id!r}.")
    return await run_in_thread(_unfinished_payload, stored)


@app.delete("/api/runs/{run_id}")
async def dismiss_run(run_id: str) -> Dict[str, bool]:
    """Dismiss a stopped record without cancelling its independently owned Jobs."""
    store = CHECKPOINT_STORE
    def dismiss() -> Dict[str, bool]:
        if store.load(run_id) is None:
            raise HTTPException(404, "Unfinished task not found.")
        if not store.delete(run_id):
            raise HTTPException(409, "This task is still owned by an execution and cannot be dismissed.")
        try:
            STEERING_STORE.close(run_id, "dismissed")
        except SteeringNotFoundError:
            pass
        return {"dismissed": True}
    return await run_in_thread(dismiss)


@app.post("/api/runs/{run_id}/resume", response_model=RunResponse)
async def resume_run(run_id: str) -> RunResponse:
    """Resume once, keeping ownership until the worker has really stopped.

    Setup failures release the unchanged checkpoint. Once execution starts,
    an unknown outcome retains its claim for explicit reconciliation: blindly
    replaying that snapshot could repeat an already-completed side effect.
    """

    checkpoint_store = CHECKPOINT_STORE
    control = get_execution_control()
    steering = Steering(STEERING_STORE, run_id)

    def execute():
        owner_id = uuid.uuid4().hex[:12]
        stored = checkpoint_store.claim(run_id, owner_id)
        if stored is None:
            if checkpoint_store.load(run_id) is None:
                raise HTTPException(404, f"Unknown or already-resumed run_id {run_id!r}.")
            raise HTTPException(
                409,
                "This run is already being resumed or its execution outcome needs "
                "reconciliation before it can be retried.",
            )

        if not _has_root_ledger(stored.checkpoint):
            # Nothing ran. Record the real state so the list offers Dismiss/restart.
            if not checkpoint_store.release_claim(
                run_id, owner_id, stored.revision,
                checkpoint=replace(stored, status=RunStatus.INTERRUPTED),
            ):
                raise RuntimeError("Lost checkpoint ownership while marking a legacy checkpoint.")
            try:
                steering.store.close(run_id, "legacy_checkpoint")
            except SteeringNotFoundError:
                pass
            raise HTTPException(409, LEGACY_CHECKPOINT_MESSAGE)

        execution_started = False
        cleanup_pending = False
        try:
            steering.store.register(run_id, stored.user_id)
            if steering.store.snapshot(run_id, stored.user_id)["status"] != "running":
                raise HTTPException(409, "This task's instruction queue has ended and cannot be resumed.")
            build_options = {"max_steps": stored.max_steps} if stored.max_steps is not None else {}
            build_options["conversation_id"] = stored.conversation_id
            build_options["citation_start"] = _restored_citation_start(stored.checkpoint)
            restored_providers = _restored_experience_providers(stored.checkpoint)
            if restored_providers:
                build_options["extra_context_providers"] = restored_providers
            build_started = time.perf_counter()
            try:
                orchestrator, leader = _build_leader_runtime(**build_options)
            finally:
                _record_runtime_build("resume", build_started)
            try:
                execution_started = True
                result = orchestrator.run_leader(
                    leader, stored.task, resume_from=stored.checkpoint
                )
                result = replace(result, checkpoint=_attach_citation_state(result.checkpoint, leader))
            finally:
                # A cleanup exception leaves execution ownership unresolved.
                cleanup_pending = True
                cleanup_pending = bool(close_worker_runtime(
                    orchestrator, execution_policy=getattr(leader, "tool_execution", None),
                ))
            result, subagents = _worker_result_snapshot(orchestrator, result)

            if cleanup_pending:
                raise HTTPException(503, "Worker cleanup is still pending. Fetch unfinished tasks to inspect this run.")

            if result.stop_reason == "context_integrity" and getattr(result, "preparation_failed", False):
                # Preparation stopped before execution. Keep the original
                # snapshot, not the failed attempt's context, so restoring
                # its matching deployment can safely retry this same run.
                if not checkpoint_store.release_claim(run_id, owner_id, stored.revision):
                    raise RuntimeError("Lost checkpoint ownership while preserving a preparation failure.")
                return RunResponse.from_result(
                    result, conversation_id=stored.conversation_id, run_id=run_id,
                    subagents=subagents,
                    resume_message=(
                        "The required context could not be restored before execution. "
                        "The original checkpoint is preserved. Restore the matching "
                        "Skill/provider configuration, then retry this run's resume endpoint."
                    ),
                )

            if result.stop_reason == SUSPENDED_STOP_REASON:
                stored.checkpoint = result.checkpoint or {}
                stored.pending_job_ids = list(result.pending_job_ids)
                if not checkpoint_store.release_claim(
                    run_id, owner_id, stored.revision, checkpoint=stored
                ):
                    raise RuntimeError("Lost checkpoint ownership while suspending.")
                return RunResponse.from_result(
                    result, conversation_id=stored.conversation_id, run_id=run_id,
                    subagents=subagents,
                )

            if result.stop_reason == "cancelled" or (control is not None and control.cancel_event.is_set()):
                if not cleanup_pending:
                    checkpoint_store.release_claim(
                        run_id, owner_id, stored.revision, checkpoint=replace(
                            stored, status=RunStatus.INTERRUPTED, checkpoint={}, pending_job_ids=[],
                        ),
                    )
                return RunResponse.from_result(result, conversation_id=stored.conversation_id, subagents=subagents)

            user_message_id = assistant_message_id = feedback_message = None
            if stored.conversation_id:
                provider = SessionContextProvider(
                    SESSION_STORE,
                    conversation_key(stored.conversation_id),
                    llm=_build_fast_llm(),
                    recent_window=CONFIG.session.recent_window,
                    summarize_beyond=CONFIG.session.summarize_beyond,
                )
                if stored.user_message_recorded:
                    linked = [message for message in SESSION_STORE.load_messages(provider.conversation_id)
                              if message.get("role") == "user" and message.get("request_run_id") == run_id]
                    if len(linked) == 1:
                        user_message_id = linked[0]["id"]
                else:
                    user_message_id = provider.record_user_message(stored.task, request_run_id=run_id)
                if is_limit_stop(result.stop_reason):
                    assistant_message_id, feedback_message = _record_limit_feedback(
                        provider, user_message_id, result.stop_reason,
                    )
                else:
                    stored_assistant_id = provider.record_assistant_message(
                        result.answer, in_reply_to=user_message_id,
                        completed=result.stop_reason == "finished",
                        citations=_result_citations(result),
                    )
                    if result.stop_reason == "finished" and user_message_id is not None:
                        assistant_message_id = stored_assistant_id
            if not checkpoint_store.complete_claim(run_id, owner_id, stored.revision):
                raise RuntimeError("Lost checkpoint ownership while completing.")
            return RunResponse.from_result(
                result, conversation_id=stored.conversation_id, subagents=subagents,
                user_message_id=user_message_id, assistant_message_id=assistant_message_id,
                feedback_message=feedback_message,
            )
        except BaseException:
            if execution_started:
                steering.store.close(run_id, "interrupted")
            if not execution_started:
                checkpoint_store.release_claim(run_id, owner_id, stored.revision)
            elif control is not None and control.cancel_event.is_set() and not cleanup_pending:
                checkpoint_store.release_claim(
                    run_id, owner_id, stored.revision, checkpoint=replace(
                        stored, status=RunStatus.INTERRUPTED, checkpoint={}, pending_job_ids=[],
                    ),
                )
            raise

    measurement = _RunMeasurement("resume")
    try:
        ticket = await _admit()
    except GatewayError as exc:
        raise _gateway_http_error(exc) from exc
    stop_reason = "error"
    try:
        measurement.start()
        # Keep checkpoint finalization and admission owned until execution stops.
        with use_steering(steering), use_executor(RUN_EXECUTOR):
            response = await run_in_thread(execute)
        stop_reason = response.stop_reason
    except (asyncio.CancelledError, ExecutionCancelled):
        stop_reason = "cancelled"
        raise
    finally:
        try:
            measurement.finish(stop_reason)
        finally:
            if ticket is not None:
                ticket.release()
    if not response.resume_available:
        await run_in_thread(steering.store.close, run_id, response.stop_reason)
    user = current_user.get()
    response.request_run_id = run_id
    response.steering = await run_in_thread(
        steering.store.snapshot, run_id, user.user_id if user else None,
    )
    return response


@app.get("/api/conversations/{conversation_id}")
async def conversation_messages(conversation_id: str):
    """Return a stored conversation's turns, so a UI can restore it.

    An id nothing has been recorded under yet is not an error — it's just a
    new conversation the client generated but hasn't sent a turn on — so
    this returns an empty list rather than 404ing.
    """

    messages = await asyncio.to_thread(SESSION_STORE.load_messages, conversation_key(conversation_id))
    return {"conversation_id": conversation_id, "messages": messages}


@app.get("/api/conversations/{conversation_id}/title")
async def conversation_title(conversation_id: str):
    """A short display title for a stored conversation — for a sidebar/history UI.

    Nothing here is persisted: ``SESSION_STORE``'s messages are the only
    source of truth, this just describes them. Re-calling this can return a
    differently-worded title each time, since it's a fresh LLM call, not a
    stored value — callers (the playground UI) cache the result client-side
    rather than re-requesting it on every render.
    """

    messages = await asyncio.to_thread(SESSION_STORE.load_messages, conversation_key(conversation_id))
    if not messages:
        raise HTTPException(404, "Unknown or empty conversation_id.")

    first_user = next((str(m.get("content") or "") for m in messages if m.get("role") == "user"), "")
    fallback = (first_user[:24] + "…") if len(first_user) > 24 else (first_user or "Conversation")

    llm = _build_fast_llm()
    transcript = "\n".join(
        f"{m.get('role')}: {m.get('content')}" for m in messages[:6] if m.get("content")
    )
    prompt = [
        {
            "role": "system",
            "content": "Write a short title summarizing what this conversation "
            "is about, at most 6 words, in the same language the conversation "
            "is written in. Output only the title itself — no quotes, no "
            "trailing punctuation, no explanation.",
        },
        {"role": "user", "content": transcript},
    ]
    resp = await asyncio.to_thread(llm.chat, prompt, [])
    title = (resp.content or "").strip().strip("\"“”")
    if not title or len(title) > 60:
        title = fallback
    return {"conversation_id": conversation_id, "title": title}


def _stream_message_fields(
    task: str, conversation_id: Optional[str], lesson_ids: str,
    lesson_scenario: str, lesson_versions: Optional[str],
) -> Tuple[List[str], List[ContextProvider]]:
    """Validate request semantics before uploads, model setup, or run admission."""
    if not task.strip() or len(task) > 65536:
        raise HTTPException(422, "Task must contain between 1 and 65536 characters.")
    conversation_key(conversation_id)
    selected_ids = [item.strip() for item in lesson_ids.split(",") if item.strip()]
    providers = _experience_providers(
        selected_ids, lesson_scenario, _parse_lesson_versions(lesson_versions),
    )
    return selected_ids, providers


def _validate_upload_fields(fields: Dict[str, str]) -> None:
    task = fields.get("task", "")
    _stream_message_fields(
        task if task.strip() else "Please review the attached files.",
        fields.get("conversation_id"), fields.get("lesson_ids", ""),
        fields.get("lesson_scenario", ""), fields.get("lesson_versions"),
    )


@app.get("/api/stream")
async def stream(
    task: str = Query(..., description="Task for the agent"),
    conversation_id: Optional[str] = None,
    lesson_ids: str = "",
    lesson_scenario: str = "",
    lesson_versions: Optional[str] = None,
):
    """Stream a text-only request; multipart attachments use POST on this path."""
    return await _stream_response(task, conversation_id, lesson_ids, lesson_scenario, lesson_versions)


@app.post("/api/stream")
async def stream_uploads(request: Request):
    """Accept the user's message and selected files in one authenticated request."""
    if current_user.get() is None:
        raise HTTPException(401, "Sign in to upload files.")
    if SANDBOX_MANAGER is None:
        raise HTTPException(503, "File uploads require a configured sandbox.")
    uploaded = await prepare_upload_message(
        request, SANDBOX_MANAGER, ocr_config=CONFIG.ocr, validate_fields=_validate_upload_fields,
    )
    return await _stream_response(
        attachment_task(uploaded.task, uploaded.files), uploaded.conversation_id,
        uploaded.lesson_ids, uploaded.lesson_scenario, uploaded.lesson_versions,
        uploaded=uploaded,
    )


async def _stream_response(
    task: str,
    conversation_id: Optional[str] = None,
    lesson_ids: str = "",
    lesson_scenario: str = "",
    lesson_versions: Optional[str] = None,
    *, uploaded: Optional[UploadedMessage] = None,
):
    """SSE streaming endpoint — real-time think / tool_call / tool_result / answer.

    Supports the same opt-in ``conversation_id`` continuity as ``POST /api/run``
    (see there, and ``agent/memory/context.py``, for why a stateless
    ``ReActLoop`` needs this at all) — stateless by default, threaded onto
    stored history and persisted afterwards only when the caller sets one.
    Passed as a plain query param, e.g. ``/api/stream?task=...&conversation_id=conv-123``.

    Note: unlike ``task``, this is intentionally *not* wrapped in
    ``fastapi.Query(...)`` — a route function called directly (as this
    project's tests do, bypassing FastAPI's request-parsing layer) would
    otherwise receive the unresolved ``Query`` sentinel object instead of
    ``None`` when the caller omits it.
    """

    selected_ids, extra_providers = _stream_message_fields(
        task, conversation_id, lesson_ids, lesson_scenario, lesson_versions,
    )
    if uploaded is not None:
        extra_providers.append(AttachmentContextProvider(uploaded.context_messages))
    session_provider: Optional[SessionContextProvider] = None
    if conversation_id:
        session_provider = SessionContextProvider(
            SESSION_STORE,
            conversation_key(conversation_id),
            llm=_build_fast_llm(),
            recent_window=CONFIG.session.recent_window,
            summarize_beyond=CONFIG.session.summarize_beyond,
        )
        extra_providers.append(session_provider)

    # Explicit skill validation is local; routing and context retrieval happen
    # after the client has received the id it needs to steer this request.
    try:
        resolve_skill_selection(
            RunPlan(route=Route.REACT, task=task, original_task=task, needs_retrieval=True),
            SKILL_REPOSITORY, CONFIG.skills.max_selected,
        )
    except SkillSelectionError as exc:
        raise HTTPException(422, str(exc)) from exc

    # Metadata survives the connection; admission still precedes HTTP headers.
    recovery = _new_request_run(task, conversation_id)
    steering = Steering(STEERING_STORE, recovery.record.run_id)
    steering_registered = False
    steering_suspended = False
    last_stop_reason: Optional[str] = None
    measurement = _RunMeasurement("stream")
    lifetime = StreamLifetime()
    lifetime.add_cleanup(recovery.interrupt)
    def close_steering() -> None:
        if steering_registered and not steering_suspended:
            steering.store.close(steering.request_run_id, "interrupted")
    lifetime.add_cleanup(close_steering)
    try:
        await run_in_thread(recovery.begin)
        await run_in_thread(steering.store.register, steering.request_run_id, recovery.record.user_id)
        steering_registered = True
        await lifetime.acquire_ticket(_admit)
        measurement.start()
        lifetime.add_cleanup(lambda: measurement.finish(last_stop_reason or "interrupted"))
    except GatewayError as exc:
        await run_in_thread(recovery.complete)
        await lifetime.aclose()
        raise _gateway_http_error(exc) from exc
    except BaseException:
        await lifetime.aclose()
        raise

    async def event_stream() -> AsyncGenerator[str, None]:
        nonlocal steering_suspended, last_stop_reason
        # No ExecutionContext, no dispatcher, no think/act loop here any
        # more: the run is ReActLoop.aiter_run() and this endpoint only
        # forwards its events. Everything this used to set up by hand --
        # and get subtly wrong, see BUGS.md #22 -- now comes from the one
        # implementation POST /api/run also uses.
        stop_reason = "max_steps"
        steps = tokens = 0
        root_run_id = ""
        final_answer: Optional[str] = None
        suspended_run_id: Optional[str] = None
        user_message_id = assistant_message_id = feedback_message = None
        result = None
        resume_from = None

        # Persist the question the moment the run starts, not after it
        # finishes — a disconnect (e.g. the client refreshing mid-stream) or
        # a run that never reaches a clean "answer" event (budget exhausted,
        # fatal tool error, cancelled) would otherwise leave nothing in
        # SESSION_STORE for this turn, so the conversation can look like it
        # vanished on the next reload even though it clearly happened.
        try:
            if session_provider is not None:
                user_message_id = await run_in_thread(
                    session_provider.record_user_message, task,
                    request_run_id=recovery.record.run_id,
                )
                recovery.mark_user_message_recorded()
            yield _sse("request_started", {
                "request_run_id": steering.request_run_id,
                "conversation_id": conversation_id,
            })
            with use_executor(RUN_EXECUTOR):
                plan = await run_in_thread(_plan_run, task)
            take_direct = plan.route is Route.DIRECT and CONFIG.router.act_on_direct and not selected_ids and uploaded is None
            build_started = time.perf_counter()
            try:
                orchestrator, agent = _build_leader_runtime(
                    extra_context_providers=extra_providers or None,
                    attach_rag=plan.needs_retrieval,
                    skill_names=plan.skill_names,
                    conversation_id=conversation_id,
                )
            finally:
                _record_runtime_build("stream", build_started)
            runtime_closed = False
            def close_runtime() -> None:
                nonlocal runtime_closed
                if runtime_closed:
                    return
                runtime_closed = True
                try:
                    unfinished = close_worker_runtime(orchestrator, execution_policy=getattr(agent, "tool_execution", None))
                except BaseException:
                    recovery.preserve_claim()
                    raise
                if unfinished:
                    recovery.preserve_claim()
                    raise RuntimeError("Worker cleanup is still pending; execution ownership is retained.")
            lifetime.add_cleanup(close_runtime)
            leader_registry = agent.tools
            if uploaded is not None:
                yield _sse("attachments", {"files": uploaded.files, "conversation_id": conversation_id})
            routing = _routing_payload(plan)
            if uploaded is not None:
                routing["reason"] = "Uploaded files require the standard context-aware route."
                routing["phase"] = "attachment_context"
                if plan.route is Route.DIRECT:
                    routing["execution_route"] = Route.REACT.value
            if selected_ids:
                routing["reason"] = "Selected lessons require the standard context-aware route."
                routing["phase"] = "experience_context"
                if plan.route is Route.DIRECT:
                    routing["execution_route"] = Route.REACT.value
            yield _sse("routing", routing)
            if take_direct:
                # Buffered rather than streamed through, deliberately: a
                # direct answer that turns out to need tools escalates into
                # the full loop, and tokens already delivered to a browser
                # cannot be unsaid. Buffering makes the escalation entirely
                # invisible to the client -- no "discard what I just sent"
                # event to handle -- and costs nothing worth having, since
                # the direct route is by definition the short answer.
                buffered: List[tuple] = []
                stats: Optional[Dict[str, Any]] = None
                async for event, data in _stream_direct_answer(plan, steering=steering):
                    if event == "__stats__":
                        stats = data
                    elif event == "__handoff__":
                        resume_from = data
                    elif event in {"steer_applied", "steer_submitted", "answer_superseded"}:
                        yield _sse(event, data)
                    else:
                        buffered.append((event, data))
                if stats is not None:
                    yield _sse("start", {
                        "task": task,
                        "tools": [],
                        "request_run_id": recovery.record.run_id,
                        "root_run_id": "",
                        "conversation_id": conversation_id,
                        "route": plan.route.value,
                    })
                    for event, data in buffered:
                        if event == "answer":
                            final_answer = data["text"]
                        yield _sse(event, data)
                    await run_in_thread(close_runtime)
                    direct_stop = stats["stop_reason"]
                    last_stop_reason = direct_stop
                    if session_provider is not None and is_limit_stop(direct_stop):
                        assistant_message_id, feedback_message = await run_in_thread(
                            _record_limit_feedback, session_provider, user_message_id, direct_stop,
                        )
                    elif session_provider is not None and final_answer is not None and stats["success"]:
                        assistant_message_id = await run_in_thread(
                            session_provider.record_assistant_message, final_answer,
                            in_reply_to=user_message_id,
                            citations=_result_citations(None),
                        )
                    if stats["success"]:
                        await run_in_thread(recovery.complete)
                    await run_in_thread(steering.store.close, steering.request_run_id, direct_stop)
                    yield _sse("done", {
                        **stats,
                        "root_run_id": "",
                        "subagents": [],
                        "conversation_id": conversation_id,
                        "route": plan.route.value,
                        "user_message_id": user_message_id,
                        "assistant_message_id": assistant_message_id,
                        "feedback_message": feedback_message,
                        "citations": _result_citations(None),
                        "request_run_id": steering.request_run_id,
                        "steering": await run_in_thread(
                            steering.store.snapshot, steering.request_run_id, recovery.record.user_id,
                        ),
                    })
                    return
                yield _sse("routing", _routing_payload(plan, phase="escalated"))

            scope_options = {"resume_from": resume_from} if resume_from is not None else {}
            with orchestrator.leader_scope(**scope_options) as root_run_id:
                stream_started = time.perf_counter()
                log_event(
                    logger,
                    logging.INFO,
                    "agent.stream.started",
                    task_chars=len(task),
                    max_steps=agent.max_steps,
                    tool_count=len(leader_registry),
                )
                yield _sse("start", {
                    "task": task,
                    "request_run_id": recovery.record.run_id,
                    "tools": leader_registry.names(),
                    "root_run_id": root_run_id,
                    "conversation_id": conversation_id,
                })

                async for name, data in _stream_leader_steps(
                    task=plan.task, agent=agent, steering=steering, resume_from=resume_from,
                ):
                    if name == "__stop__":
                        stop_reason = data["stop_reason"]
                        last_stop_reason = stop_reason
                        steps, tokens = data["steps"], data["tokens"]
                        result = data.get("result")
                        continue
                    if name == "answer":
                        final_answer = data["text"]
                    if name == "suspended":
                        # Announced here, but the resumable run_id is only
                        # known once the run has actually finished
                        # suspending and produced its checkpoint -- a second
                        # "suspended" event carrying it follows below.
                        continue
                    yield _sse(name, data)

                log_event(
                    logger,
                    logging.INFO,
                    "agent.stream.completed",
                    success=stop_reason == "finished",
                    stop_reason=stop_reason,
                    steps=steps,
                    tokens=tokens,
                    elapsed_ms=round((time.perf_counter() - stream_started) * 1000, 2),
                )

            # Do not publish a resumable snapshot until its old runtime stops.
            await run_in_thread(close_runtime)
            if stop_reason == SUSPENDED_STOP_REASON and result is not None:
                result = replace(result, checkpoint=_attach_citation_state(
                    orchestrator.attach_root_budget(root_run_id, result.checkpoint), agent,
                ))
                suspended_run_id = await run_in_thread(
                    _save_checkpoint, task, result, conversation_id, recovery=recovery
                )
                steering_suspended = True
                yield _sse("suspended", {
                    "run_id": suspended_run_id,
                    "pending_job_ids": list(result.pending_job_ids),
                    "resume_url": f"/api/runs/{suspended_run_id}/resume",
                })

            # Limit stops retain a runtime receipt for feedback, not a partial
            # model answer. Other incomplete executions remain ineligible.
            if session_provider is not None and is_limit_stop(stop_reason):
                assistant_message_id, feedback_message = await run_in_thread(
                    _record_limit_feedback, session_provider, user_message_id, stop_reason,
                )
            elif session_provider is not None and final_answer is not None:
                stored_assistant_id = await run_in_thread(
                    session_provider.record_assistant_message, final_answer,
                    in_reply_to=user_message_id, completed=stop_reason == "finished",
                    citations=_result_citations(result),
                )
                if stop_reason == "finished":
                    assistant_message_id = stored_assistant_id

            # include_trajectory=True here (unlike the Leader-facing
            # wait_subagents/get_subagent_status tools, which stay compact
            # to avoid bloating the model's own context): this goes
            # straight to the frontend as SSE data, never back into any
            # LLM prompt, so there's no token cost to giving the UI the
            # full per-step detail -- see SubagentResult.tool_call_summary.
            # result_payloads_for_run (not results_for_run) so each entry
            # carries its final "status" -- a Worker the Leader never polled
            # again after spawning it would otherwise report with no status,
            # and the playground merges this onto the card it already drew
            # from the spawn_subagent result, which *does* have a status
            # ("pending") -- without one here to overwrite it, that card
            # would look stuck on "pending" forever despite success/answer
            # already reflecting the real outcome.
            usage_complete = orchestrator.usage_complete(root_run_id)
            subagents = orchestrator.result_payloads_for_run(
                root_run_id, include_trajectory=True
            )
            accounting = orchestrator.token_budget_for_run(root_run_id)
            if stop_reason == "finished":
                await run_in_thread(recovery.complete)
            if not steering_suspended:
                await run_in_thread(steering.store.close, steering.request_run_id, stop_reason)
            yield _sse("done", {
                "steps": steps,
                "tokens": (accounting["total_tokens"] if accounting is not None else
                           tokens + sum(item["tokens"] for item in subagents)),
                "usage_complete": usage_complete,
                "success": stop_reason == "finished",
                "stop_reason": stop_reason,
                "root_run_id": root_run_id,
                "run_id": suspended_run_id,
                "subagents": subagents,
                "conversation_id": conversation_id,
                "rag_trace_truncated": getattr(result, "rag_trace_truncated", False),
                "citations": _result_citations(result),
                "user_message_id": user_message_id,
                "assistant_message_id": assistant_message_id,
                "feedback_message": feedback_message,
                "request_run_id": steering.request_run_id,
                "steering": await run_in_thread(
                    steering.store.snapshot, steering.request_run_id, recovery.record.user_id,
                ),
            })
        finally:
            await lifetime.aclose()

    return OwnedStreamingResponse(
        event_stream(), lifetime,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


async def _stream_direct_answer(plan: RunPlan, *, steering: Optional[Steering] = None):
    """Stream one tool-less answer for a ``direct``-routed request.

    Yields the same ``(event, data)`` pairs as :func:`_stream_leader_steps`
    plus a final ``("__stats__", {...})`` or a ``__handoff__`` checkpoint
    when tools or supplemental instructions need the Leader. Reusing
    :func:`_stream_leader_steps` with an empty registry rather than writing
    a second think loop keeps the reflection/budget/logging behaviour
    identical on both paths.
    """

    direct_agent = _direct_agent()

    collected: List[tuple] = []
    stats = {"steps": 0, "tokens": 0, "success": False, "stop_reason": "no_answer"}
    resume_from = None
    async for event, data in _stream_leader_steps(task=plan.task, agent=direct_agent, steering=steering):
        if event == "__stop__":
            resume_from = _handoff_checkpoint(data.get("result"))
            stats = {
                "steps": data["steps"], "tokens": data["tokens"],
                "success": data["success"], "stop_reason": data["stop_reason"],
            }
            continue
        if event in {"steer_applied", "steer_submitted", "answer_superseded"}:
            yield event, data
            continue
        collected.append((event, data))

    if resume_from is not None:
        log_event(
            logger,
            logging.INFO,
            "router.route.escalated",
            reason="direct answer requested tools",
            task_chars=len(plan.task),
        )
        yield "__handoff__", resume_from
        return

    log_event(
        logger,
        logging.INFO,
        "router.route.direct_answered",
        steps=stats["steps"],
        tokens=stats["tokens"],
    )

    for payload in collected:
        yield payload
    yield "__stats__", stats


async def _steered_events(
    agent: ReActAgent, task: str, steering: Optional[Steering],
    resume_from: Optional[Dict[str, Any]],
):
    """Bind each advance so closing a response from another task is safe."""
    run_options = {"resume_from": resume_from} if resume_from is not None else {}
    iterator = agent.aiter_run(task, **run_options)
    try:
        while True:
            with use_steering(steering), use_executor(RUN_EXECUTOR):
                try:
                    event = await iterator.__anext__()
                except StopAsyncIteration:
                    return
            yield event
    finally:
        with use_steering(steering), use_executor(RUN_EXECUTOR):
            await iterator.aclose()


async def _stream_leader_steps(*, task, agent, steering=None, resume_from=None):
    """Translate one run's events into the SSE pairs the playground reads.

    This used to be a hand-written second copy of the ReAct loop -- the only
    way to observe a run *while* it happened. The copies drifted (BUGS.md
    #22): tool dispatch blocked the event loop, ``SuspendRun`` escaped
    uncaught with no checkpoint saved, and the reported step count was
    always zero because this loop counted with a local variable and never
    created a ``Step``.

    All of that is gone because none of it lives here any more. The run is
    ``ReActLoop.aiter_run()``; this function only renames its events. Both
    endpoints now execute the same state machine and differ in transport,
    which is the only thing they were ever meant to differ in.

    Yields ``(event, data)`` pairs, ending with ``("__stop__", {...})``
    carrying the finished :class:`AgentResult` under ``result``.
    """

    reported_error = False

    async for event in _steered_events(agent, task, steering, resume_from):
        kind, data = event.kind, event.data

        if kind == THINK_STARTED:
            yield "think_start", data

        elif kind in {"steer_applied", "steer_submitted", "answer_superseded"}:
            yield kind, data

        elif kind == RAG_COMPLETED:
            yield "rag_result", data

        elif kind == TEXT:
            yield "text", data

        elif kind == THINK_COMPLETED:
            calls = data.get("tool_calls") or []
            version = {"instruction_version": data["instruction_version"]} if "instruction_version" in data else {}
            for call in calls:
                yield "tool_call", {"step": data["step"], "tool": call, **version}
            if calls:
                yield "act_start", {
                    "step": data["step"],
                    "tools": [call["name"] for call in calls],
                }

        elif kind == REFLECTION:
            yield "reflection", data

        elif kind == TOOL_STARTED:
            yield "tool_started", data

        elif kind == TOOL_COMPLETED:
            yield "tool_result", {
                "step": data["step"],
                "id": data["id"],
                "tool": data["name"],
                "result": data["observation"],
            }

        elif kind == SUSPENDED:
            # New on this path. Previously SuspendRun propagated out of the
            # generator, so the stream died mid-run with no run id to resume
            # and the jobs it was waiting on were stranded.
            yield "suspended", data

        elif kind == ERROR:
            reported_error = True
            yield "error", data

        elif kind == RUN_COMPLETED:
            handoff = _handoff_checkpoint(data.get("result")) is not None
            if data["success"] and not handoff:
                yield "answer", {"text": data["answer"]}
            elif not handoff and data["stop_reason"] != SUSPENDED_STOP_REASON and not reported_error:
                # Budget, loop detection, cancellation and "ran out of steps
                # without answering" all end the run without any node having
                # emitted an error. Saying so explicitly matters: a run that
                # genuinely exhausted its budget used to look exactly like a
                # dropped connection from the frontend's side.
                yield "error", {"message": _stop_reason_message(data, agent)}
            yield "__stop__", data


def _stop_reason_message(data: dict, agent) -> str:
    """A sentence a user can act on, for a run that stopped without answering.

    The stop reasons themselves now come from ``ReActLoop`` rather than
    being invented here, so this only has to render them -- one vocabulary
    for both endpoints instead of the streaming path's own bare
    ``"max_steps"`` versus ``/api/run``'s ``"budget: max_steps (N) reached"``.
    """

    stop_reason = str(data.get("stop_reason", ""))
    detail = stop_reason.split(":", 1)[-1].strip()

    if "max_steps" in stop_reason:
        return (
            f"Stopped after {data.get('steps', agent.max_steps)} steps without "
            f"a final answer (max_steps reached)."
        )
    if stop_reason.startswith("budget"):
        return f"Budget exceeded: {detail}"
    if stop_reason.startswith("loop_detected"):
        return f"Stopped making progress: {detail}."
    if stop_reason == "cancelled":
        return "Run cancelled."
    if stop_reason == "llm_unavailable":
        return "The model provider was unreachable after retries."
    if stop_reason == "no_answer":
        return "The run ended without producing a final answer."
    return f"Run stopped: {stop_reason or 'unknown reason'}."


# -- helpers ---------------------------------------------------------------
def _sse(event: str, data: dict) -> str:
    """Format a dict as an SSE message."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=event in ('routing', 'rag_result'))}\n\n"


# ---------------------------------------------------------------------------
# Main (for ``python app/server.py``, run from the repo root)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.server:app", host="0.0.0.0", port=8000, reload=True)
