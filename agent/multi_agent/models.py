"""Data contracts for leader/subagent orchestration."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Dict, List, Optional

from ..trigger.dispatch import is_failure_observation


class TaskStatus(str, Enum):
    """Lifecycle states for one delegated task."""

    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"


class ExecutionState(str, Enum):
    """Whether a Worker's execution resources have actually stopped."""

    QUEUED = "queued"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"


TERMINAL_TASK_STATUSES = {
    TaskStatus.SUCCEEDED,
    TaskStatus.FAILED,
    TaskStatus.CANCELLED,
    TaskStatus.TIMED_OUT,
}


@dataclass(frozen=True)
class AgentSpec:
    """Description and factory key for one available worker role."""

    name: str
    description: str
    can_delegate: bool = False
    capabilities: List[str] = field(default_factory=list)
    aliases: List[str] = field(default_factory=list)
    tool_names: Optional[List[str]] = None
    output_formats: List[str] = field(default_factory=lambda: ["text", "json"])
    enabled: bool = True
    capability_tools: Dict[str, List[str]] = field(default_factory=dict)
    is_fallback: bool = False

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("AgentSpec.name must be non-empty.")
        if not self.description.strip():
            raise ValueError("AgentSpec.description must be non-empty.")
        if self.name == "auto":
            raise ValueError("AgentSpec.name 'auto' is reserved for capability selection.")
        for name in ("capabilities", "aliases", "output_formats", "tool_names"):
            values = getattr(self, name)
            if values is not None and (
                not isinstance(values, list)
                or any(not isinstance(value, str) or not value.strip() for value in values)
            ):
                raise ValueError(f"AgentSpec.{name} must contain non-empty strings.")
        if not self.output_formats or not set(self.output_formats) <= {"text", "json"}:
            raise ValueError("AgentSpec.output_formats must contain text and/or json.")
        if not isinstance(self.enabled, bool):
            raise ValueError("AgentSpec.enabled must be a boolean.")
        if not isinstance(self.is_fallback, bool):
            raise ValueError("AgentSpec.is_fallback must be a boolean.")
        if not isinstance(self.capability_tools, dict) or any(
            capability not in self.capabilities
            or not isinstance(tools, list)
            or any(not isinstance(tool, str) or not tool.strip() for tool in tools)
            for capability, tools in self.capability_tools.items()
        ):
            raise ValueError("AgentSpec.capability_tools must map declared capabilities to tool names.")
        if self.tool_names is not None and any(
            not set(tools) <= set(self.tool_names) for tools in self.capability_tools.values()
        ):
            raise ValueError("Capability dependencies must be included in tool_names.")


@dataclass(frozen=True)
class RunBudget:
    """Hard limits shared by all subagents beneath one leader run."""

    max_subagents: int = 8
    max_parallel_tasks: int = 3
    max_depth: int = 1
    max_repeated_task: int = 1
    subagent_timeout_seconds: float = 120.0
    max_total_tokens: Optional[int] = None

    def __post_init__(self) -> None:
        if self.max_subagents < 1:
            raise ValueError("max_subagents must be at least 1.")
        if self.max_parallel_tasks < 1:
            raise ValueError("max_parallel_tasks must be at least 1.")
        if self.max_depth < 1:
            raise ValueError("max_depth must be at least 1.")
        if self.max_repeated_task < 1:
            raise ValueError("max_repeated_task must be at least 1.")
        if (
            isinstance(self.subagent_timeout_seconds, bool)
            or not isinstance(self.subagent_timeout_seconds, (int, float))
            or not math.isfinite(self.subagent_timeout_seconds)
            or self.subagent_timeout_seconds <= 0
        ):
            raise ValueError("subagent_timeout_seconds must be finite and positive.")
        if self.max_total_tokens is not None and (
            isinstance(self.max_total_tokens, bool)
            or not isinstance(self.max_total_tokens, int)
            or self.max_total_tokens < 1
        ):
            raise ValueError("max_total_tokens must be a positive integer or None.")


@dataclass(frozen=True)
class SubagentTask:
    """Serializable snapshot of a delegated task."""

    task_id: str
    root_run_id: str
    parent_run_id: str
    agent_name: str
    instruction: str
    status: TaskStatus
    depth: int
    created_at: float
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    execution_state: ExecutionState = ExecutionState.QUEUED
    cancel_requested_at: Optional[float] = None
    stopped_at: Optional[float] = None
    selection_reason: str = ""
    instruction_version: int = 0

    def to_dict(self) -> Dict[str, Any]:
        data = dict(self.__dict__)
        data["status"] = self.status.value
        data["execution_state"] = self.execution_state.value
        return data


@dataclass(frozen=True)
class SubagentResult:
    """Normalized result returned from a Worker to its Leader."""

    task_id: str
    agent_name: str
    success: bool
    answer: str
    stop_reason: str
    error_type: Optional[str]
    trajectory: List[Dict[str, Any]] = field(default_factory=list)
    steps: int = 0
    tokens: int = 0
    data: Optional[Any] = None
    validation: Dict[str, Any] = field(default_factory=lambda: {
        "status": "not_requested", "errors": [], "unverified_criteria": [],
    })
    execution_success: Optional[bool] = None
    execution_state: ExecutionState = ExecutionState.STOPPED
    cancel_requested_at: Optional[float] = None
    stopped_at: Optional[float] = None
    selection_reason: str = ""
    rag_results: List[Dict[str, Any]] = field(default_factory=list)
    rag_trace_truncated: bool = False
    instruction_version: int = 0

    def to_dict(self, include_trajectory: bool = False) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "task_id": self.task_id,
            "agent_name": self.agent_name,
            "success": self.success,
            "answer": self.answer,
            "stop_reason": self.stop_reason,
            "error_type": self.error_type,
            "steps": self.steps,
            "tokens": self.tokens,
            "tool_calls": self.tool_call_summary(),
            "data": self.data,
            "validation": dict(self.validation),
            "execution_success": (
                self.success if self.execution_success is None else self.execution_success
            ),
            "execution_state": self.execution_state.value,
            "cancel_requested_at": self.cancel_requested_at,
            "stopped_at": self.stopped_at,
            "selection_reason": self.selection_reason,
            "instruction_version": self.instruction_version,
        }
        if include_trajectory:
            data["trajectory"] = list(self.trajectory)
            data["rag_results"] = copy.deepcopy(self.rag_results)
            data["rag_trace_truncated"] = self.rag_trace_truncated
        return data

    def tool_call_summary(self) -> List[Dict[str, Any]]:
        """One {tool, ok} entry per tool call.

        Cheap enough to always include -- unlike the full trajectory, whose
        observations can be large (a single fetch result can run to
        thousands of characters) -- so a Leader deciding what to do next,
        and a UI rendering a Worker's card, can both at least tell *that* a
        Worker chained multiple tool calls (e.g. several fetches, some
        failing) without paying for every call's full output text. Set
        ``include_trajectory=True`` on :meth:`to_dict` for the full detail.

        Reads ``step["tool_calls"]``, which has one entry per call. It used
        to read ``step["action"]``, the flattened first-call-only view, so a
        turn that called two tools reported one -- and if the *second* one
        failed, the step still read as a clean success, because the failure
        text had been concatenated onto the first call's observation. See
        BUGS.md #16.

        ``step["error"]`` is *not* the right signal for ``ok`` --
        ToolDispatcher (agent/trigger/dispatch.py) only ever sets it for a
        FatalToolError, which already aborts the run. A RecoverableToolError,
        an unknown tool, or malformed arguments all come back as a normal
        observation string the model is meant to read and react to --
        dispatch.py's own convention for all of those is to prefix the text
        with "ERROR", which is what the recorded ``ok`` flag reflects. One
        real limitation: a tool whose genuinely successful output happens to
        start with the literal word "ERROR" would be misclassified -- none of
        this kit's tools do, but a custom tool could.
        """
        summary: List[Dict[str, Any]] = []
        for step in self.trajectory:
            calls = step.get("tool_calls")
            if calls:
                for call in calls:
                    summary.append({"tool": call.get("name"), "ok": bool(call.get("ok"))})
                continue
            # A trajectory from before per-call records existed.
            action = step.get("action")
            if not action:
                continue
            ok = step.get("error") is None and not is_failure_observation(
                step.get("observation")
            )
            summary.append({"tool": action.get("name"), "ok": ok})
        return summary


@dataclass(frozen=True)
class MultiAgentRunResult:
    """Leader result plus the final snapshot of every delegated task."""

    root_run_id: str
    answer: str
    success: bool
    steps: int
    tokens: int
    stop_reason: str
    trajectory: List[Dict[str, Any]]
    subagents: List[SubagentResult]
    #: Set only when the Leader suspended on long-running jobs (see
    #: :mod:`agent.jobs`). Note the limitation: ``leader_scope`` closes the
    #: root on exit, so Workers already dispatched are cancelled rather
    #: than carried across the suspension. Delegation and long-running
    #: tools are independently useful today but do not yet compose.
    checkpoint: Optional[Dict[str, Any]] = None
    pending_job_ids: List[str] = field(default_factory=list)
    token_budget: Optional[Dict[str, Any]] = None
    usage_complete: bool = True
    preparation_failed: bool = False
    rag_results: List[Dict[str, Any]] = field(default_factory=list)
    rag_trace_truncated: bool = False

