"""Loads ``config/agent.yaml`` — the tunable knobs for how the Leader and its
Workers run (step/token budgets, delegation limits, retry/loop-detection
behavior, session history windowing).

These used to be scattered hardcoded defaults inside ``app/server.py``
(``max_steps=10``, ``RunBudget(max_subagents=6, ...)``, etc.). This module
gives them one file to live in instead. Secrets and deployment-shaped
feature toggles (API keys, ``ENABLE_*``, DB paths) stay in ``.env`` — this is
only for numbers that shape one run's behavior, not what's enabled or how to
reach a service.

The YAML file is optional in every sense: the whole file, any section, or
any individual key can be missing, and the dataclass field default below
(the shipped default, mirrored in ``config/agent.yaml``'s comments) is used
instead. Nothing here is hot-reloaded — restart the process to pick up edits.
"""

from __future__ import annotations

import os
import math
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, TypeVar

import yaml

from agent.provider_gate import ProviderLimits
from agent.retry import RetryPolicy

_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = _REPO_ROOT / "config" / "agent.yaml"

T = TypeVar("T")


@dataclass(frozen=True)
class LeaderConfig:
    max_steps: int = 100
    max_tokens: int = 100_000
    tool_timeout_seconds: float = 120.0

    def __post_init__(self) -> None:
        value = self.tool_timeout_seconds
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("leader.tool_timeout_seconds must be a positive finite number.")


@dataclass(frozen=True)
class WorkerConfig:
    max_steps: int = 100


@dataclass(frozen=True)
class RunBudgetConfig:
    max_subagents: int = 6
    max_parallel_tasks: int = 3
    max_depth: int = 1
    max_repeated_task: int = 1
    subagent_timeout_seconds: float = 120.0
    max_total_tokens: Optional[int] = None

    def __post_init__(self) -> None:
        if self.max_total_tokens is not None and (
            isinstance(self.max_total_tokens, bool)
            or not isinstance(self.max_total_tokens, int)
            or self.max_total_tokens < 1
        ):
            raise ValueError("run_budget.max_total_tokens must be a positive integer or null.")


@dataclass(frozen=True)
class ReActLoopConfig:
    max_tool_retries: int = 1
    loop_same_call_limit: int = 3
    compress_at_fraction: float = 0.6
    source_failure_hint_threshold: int = 2


@dataclass(frozen=True)
class SessionConfig:
    recent_window: int = 12
    summarize_beyond: int = 24


@dataclass(frozen=True)
class SkillsConfig:
    """Bound the instruction and reference material one run may load."""

    max_selected: int = 3
    max_catalog_chars: int = 16384
    max_active_chars: int = 49152
    max_resource_reads: int = 8
    max_resource_chars: int = 131072

    def __post_init__(self) -> None:
        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"skills.{item.name} must be a positive integer.")


@dataclass(frozen=True)
class ProviderLimitsConfig:
    """Keep tier-specific YAML errors at the boundary to runtime admission."""

    rpm: Optional[int] = None
    tpm: Optional[int] = None
    max_inflight: Optional[int] = None
    max_wait_seconds: float = 30.0
    breaker_failures: int = 5
    breaker_open_seconds: float = 30.0
    max_retry_after_seconds: float = 60.0
    default_output_tokens: int = 1024

    def to_limits(self, tier: str) -> ProviderLimits:
        try:
            return ProviderLimits(**{item.name: getattr(self, item.name) for item in fields(self)})
        except ValueError as exc:
            raise ValueError(f"Invalid models.{tier}.limits: {exc}") from exc


@dataclass(frozen=True)
class ModelConfig:
    """One model tier: which endpoint, which model, whose key.

    ``provider: auto`` (the default for both tiers) means "keep the
    historical environment-variable chain" -- DeepSeek if ``DEEPSEEK_API_KEY``
    is set, else OpenAI if ``OPENAI_API_KEY`` and ``USE_OPENAI`` are, else
    ``MockLLM``. Nothing about model selection changes until a tier is
    explicitly configured.

    ``provider: openai_compatible`` is the general case: DeepSeek, Bailian,
    Ollama, vLLM and OpenAI itself all speak the same protocol, so a
    ``base_url`` + ``api_key_env`` + ``model`` triple reaches any of them
    without needing a class per vendor. At model construction, REACT_MODEL
    or FAST_MODEL overrides the respective YAML model name. Provider-specific
    model environment variables supply defaults when no name is configured.
    """

    provider: str = "auto"
    model: Optional[str] = None
    base_url: Optional[str] = None
    api_key_env: Optional[str] = None
    temperature: float = 0.0
    max_output_tokens: int = 4096
    limits: ProviderLimitsConfig = field(default_factory=ProviderLimitsConfig)

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_output_tokens, bool)
            or not isinstance(self.max_output_tokens, int)
            or self.max_output_tokens < 1
        ):
            raise ValueError("models.*.max_output_tokens must be a positive integer.")


@dataclass(frozen=True)
class ModelsConfig:
    """The two tiers a run draws from.

    Splitting them is a cost decision with a quality floor: the ReAct loop
    -- where a wrong token compounds across every later step -- keeps the
    strong model, while the short, structured, easily-verified calls
    (intent routing, query rewriting, conversation titles, history
    summarization) can run on a cheaper one.
    """

    react: ModelConfig = field(default_factory=ModelConfig)
    fast: ModelConfig = field(default_factory=ModelConfig)


@dataclass(frozen=True)
class RouterConfig:
    """Intent classification in front of the loop -- see
    :mod:`agent.trigger.router`. Off by default: it costs one extra
    fast-tier call per request, which only pays for itself once enough
    traffic is chit-chat that skipping the full run is a real saving.

    ``act_on_direct: false`` keeps the classification and its logging while
    still routing everything through the loop, so routing accuracy can be
    measured on real traffic *before* it is allowed to change behaviour.
    """

    enabled: bool = False
    act_on_direct: bool = True
    use_rewrite: bool = False
    direct_max_steps: int = 1


@dataclass(frozen=True)
class ToolRouterConfig:
    """Retrieval over tool descriptions -- see :mod:`agent.trigger.tool_router`.

    ``min_tools`` doubles as the on switch in practice: a registry that
    never exceeds it never goes through selection at all, so leaving this
    section alone changes nothing for a deployment with a handful of tools.
    """

    enabled: bool = False
    top_k: int = 8
    min_tools: int = 12
    #: Always offered regardless of score -- control-plane tools no task
    #: text will ever lexically match, but whose absence changes what the
    #: agent is structurally able to do.
    pinned: List[str] = field(
        default_factory=lambda: [
            "spawn_subagent",
            "get_subagent_status",
            "wait_subagents",
            "cancel_subagent",
        ]
    )


@dataclass(frozen=True)
class JobsConfig:
    """Long-running tool execution -- see :mod:`agent.jobs`.

    ``long_running`` names the tools whose calls should return a handle
    instead of blocking. It is a list rather than a per-tool flag because
    whether a tool is "long" depends on the deployment, not on the tool:
    the same ``fetch`` is milliseconds against a local mock and minutes
    against a slow site behind a rate limiter.
    """

    enabled: bool = False
    long_running: List[str] = field(default_factory=list)
    max_parallel_jobs: int = 4
    max_duration_seconds: float = 3600.0
    stall_timeout_seconds: float = 300.0
    dedupe_ttl_seconds: float = 900.0
    execution_mode: str = "process"
    max_queued_jobs: int = 64
    startup_timeout_seconds: float = 10.0
    max_result_bytes: int = 1000000
    #: How long ``await_jobs`` waits inline before suspending the run.
    #: Short on purpose: holding a request open is the thing this whole
    #: mechanism exists to avoid, so waiting is a convenience for jobs that
    #: happen to be quick, not the primary path.
    await_seconds: float = 30.0


@dataclass(frozen=True)
class RetryConfig:
    """Mirror of :class:`agent.retry.RetryPolicy`, minus its validation.

    Kept as its own dataclass rather than reusing ``RetryPolicy`` directly
    so a bad YAML value fails at :func:`app.config.retry_policy` -- one
    obvious place, with the field name in the message -- instead of inside
    the generic ``_build`` helper shared by every other section.
    """

    timeout_seconds: float = 60.0
    max_attempts: int = 3
    initial_backoff: float = 0.5
    backoff_multiplier: float = 2.0
    max_backoff: float = 8.0
    jitter: float = 0.25
    total_deadline_seconds: Optional[float] = 180.0


@dataclass(frozen=True)
class GatewayConfig:
    """Admission control for the process as a whole -- see
    :class:`agent.trigger.AgentGateway`. ``enabled: false`` restores the
    pre-gateway behaviour of admitting every request immediately."""

    enabled: bool = True
    rate_limit: int = 100
    rate_window_seconds: float = 1.0
    max_concurrency: int = 8
    queue_timeout_seconds: float = 30.0
    max_queue: Optional[int] = None
    per_user_max_inflight: Optional[int] = None
    per_user_rate_limit: Optional[int] = None
    per_user_rate_window_seconds: float = 60.0

    def __post_init__(self) -> None:
        if self.max_queue is not None and (
            type(self.max_queue) is not int or self.max_queue < 1
        ):
            raise ValueError("gateway.max_queue must be a positive integer or null.")
        for name in ("per_user_max_inflight", "per_user_rate_limit"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"gateway.{name} must be a positive integer or null.")
        value = self.per_user_rate_window_seconds
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("gateway.per_user_rate_window_seconds must be positive and finite.")


@dataclass(frozen=True)
class ServerConfig:
    """Size process-owned pools separately from each run's execution budgets."""

    io_threads: int = 32
    execution_threads: Optional[int] = None
    metrics_enabled: bool = False
    loop_lag_interval_seconds: float = 0.5

    def __post_init__(self) -> None:
        for name in ("io_threads", "execution_threads"):
            value = getattr(self, name)
            if name == "execution_threads" and value is None:
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"server.{name} must be a positive integer.")
        if type(self.metrics_enabled) is not bool:
            raise ValueError("server.metrics_enabled must be a boolean.")
        value = self.loop_lag_interval_seconds
        if (type(value) not in (int, float) or not math.isfinite(value) or value <= 0):
            raise ValueError("server.loop_lag_interval_seconds must be positive and finite.")


@dataclass(frozen=True)
class OCRConfig:
    """Bound image extraction independently of chat, PDF, and audio timeouts."""

    timeout_seconds: float = 180.0

    def __post_init__(self) -> None:
        value = self.timeout_seconds
        if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value <= 0):
            raise ValueError("ocr.timeout_seconds must be a positive finite number.")


@dataclass(frozen=True)
class AuthConfig:
    """Local accounts are enabled by default; credentials live outside YAML."""

    enabled: bool = True
    allow_registration: bool = False
    session_seconds: int = 43200
    max_parallel_hashes: int = 2
    cookie_secure: bool = False

    def __post_init__(self) -> None:
        for name in ("enabled", "allow_registration", "cookie_secure"):
            if type(getattr(self, name)) is not bool:
                raise ValueError("auth." + name + " must be a boolean.")
        if type(self.session_seconds) is not int or not 60 <= self.session_seconds <= 604800:
            raise ValueError("auth.session_seconds must be an integer between 60 and 604800.")
        if type(self.max_parallel_hashes) is not int or not 1 <= self.max_parallel_hashes <= 8:
            raise ValueError("auth.max_parallel_hashes must be an integer between 1 and 8.")


@dataclass(frozen=True)
class SandboxConfig:
    """Shared remote workspace ceilings; deployment credentials remain in .env."""

    max_active: int = 4
    execution_seconds: float = 60.0
    idle_seconds: int = 900
    request_timeout_seconds: float = 5.0
    max_cpu_count: int = 2
    max_memory_mb: int = 1024
    max_input_bytes: int = 65536
    max_output_bytes: int = 65536
    allow_internet_access: bool = False

    def __post_init__(self) -> None:
        for name in ("max_active", "idle_seconds", "max_cpu_count", "max_memory_mb",
                     "max_input_bytes", "max_output_bytes"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError("sandbox." + name + " must be a positive integer.")
        for name in ("execution_seconds", "request_timeout_seconds"):
            value = getattr(self, name)
            if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                raise ValueError("sandbox." + name + " must be positive and finite.")
        if type(self.allow_internet_access) is not bool:
            raise ValueError("sandbox.allow_internet_access must be a boolean.")


@dataclass(frozen=True)
class AgentConfig:
    leader: LeaderConfig = field(default_factory=LeaderConfig)
    worker: WorkerConfig = field(default_factory=WorkerConfig)
    run_budget: RunBudgetConfig = field(default_factory=RunBudgetConfig)
    react_loop: ReActLoopConfig = field(default_factory=ReActLoopConfig)
    session: SessionConfig = field(default_factory=SessionConfig)
    retry: RetryConfig = field(default_factory=RetryConfig)
    gateway: GatewayConfig = field(default_factory=GatewayConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)
    router: RouterConfig = field(default_factory=RouterConfig)
    tool_router: ToolRouterConfig = field(default_factory=ToolRouterConfig)
    jobs: JobsConfig = field(default_factory=JobsConfig)
    skills: SkillsConfig = field(default_factory=SkillsConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    auth: AuthConfig = field(default_factory=AuthConfig)
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    server: ServerConfig = field(default_factory=ServerConfig)


def _build(cls: Type[T], data: Optional[Dict[str, Any]]) -> T:
    """Build a dataclass from a dict, ignoring unknown keys and leaving
    anything missing at its field default — a partial or stale YAML file
    (an old key removed upstream, a typo'd new one) should still load
    instead of crashing the server on startup."""

    known = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    return cls(**{k: v for k, v in (data or {}).items() if k in known})


def load_agent_config(path: Optional[os.PathLike] = None) -> AgentConfig:
    """Load ``config/agent.yaml`` (or ``AGENT_CONFIG_PATH``, or an explicit
    ``path``). A missing or empty file is not an error — it just means every
    field above keeps its shipped default."""

    config_path = Path(path or os.getenv("AGENT_CONFIG_PATH") or DEFAULT_CONFIG_PATH)
    raw: Dict[str, Any] = {}
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh)
        if loaded:
            if not isinstance(loaded, dict):
                raise ValueError(
                    f"{config_path} must contain a YAML mapping at the top level, "
                    f"got {type(loaded).__name__}."
                )
            raw = loaded

    return AgentConfig(
        leader=_build(LeaderConfig, raw.get("leader")),
        worker=_build(WorkerConfig, raw.get("worker")),
        run_budget=_build(RunBudgetConfig, raw.get("run_budget")),
        react_loop=_build(ReActLoopConfig, raw.get("react_loop")),
        session=_build(SessionConfig, raw.get("session")),
        retry=_build(RetryConfig, raw.get("retry")),
        gateway=_build(GatewayConfig, raw.get("gateway")),
        models=_build_models(raw.get("models")),
        router=_build(RouterConfig, raw.get("router")),
        tool_router=_build(ToolRouterConfig, raw.get("tool_router")),
        jobs=_build(JobsConfig, raw.get("jobs")),
        skills=_build(SkillsConfig, raw.get("skills")),
        ocr=_build(OCRConfig, raw.get("ocr")),
        auth=_build(AuthConfig, raw.get("auth")),
        sandbox=_build(SandboxConfig, raw.get("sandbox")),
        server=_build(ServerConfig, raw.get("server")),
    )


def _build_models(data: Optional[Dict[str, Any]]) -> ModelsConfig:
    """``models:`` is the one nested section, so it needs its own builder."""

    data = data or {}
    models = {}
    for tier in ("react", "fast"):
        spec = dict(data.get(tier) or {})
        limits = _build(ProviderLimitsConfig, spec.get("limits"))
        limits.to_limits(tier)
        spec["limits"] = limits
        models[tier] = _build(ModelConfig, spec)
    return ModelsConfig(**models)


def retry_policy(config: RetryConfig) -> RetryPolicy:
    """Turn the YAML-shaped :class:`RetryConfig` into the runtime policy."""

    try:
        return RetryPolicy(
            timeout_seconds=float(config.timeout_seconds),
            max_attempts=int(config.max_attempts),
            initial_backoff=float(config.initial_backoff),
            backoff_multiplier=float(config.backoff_multiplier),
            max_backoff=float(config.max_backoff),
            jitter=float(config.jitter),
            total_deadline_seconds=(
                None
                if config.total_deadline_seconds is None
                else float(config.total_deadline_seconds)
            ),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid `retry:` section in agent.yaml: {exc}") from exc
