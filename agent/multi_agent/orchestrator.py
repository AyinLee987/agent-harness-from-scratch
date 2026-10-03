"""Thread-safe lifecycle manager for Leader-dispatched Worker agents."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from contextlib import contextmanager
from contextvars import ContextVar
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Dict, Iterator, List, Optional, Sequence

from ..agent import ReActAgent
from ..errors import FatalToolError, RecoverableToolError
from ..execution_control import (
    DeadlineExceeded, ExecutionCancelled, ExecutionControl,
    get_execution_control, use_execution_control,
)
from ..observability import bind_log_context, get_logger, log_event, run_log_file
from ..state.steering import SteeringStatus, get_steering, use_steering
from ..token_budget import (
    TokenBudget, budget_scope, capture_budget_context, use_budget_context,
)
from ..tools import BaseTool
from ..tool_execution import ToolExecution
from .contracts import DelegationContract, apply_result_contract, parse_contract, render_instruction
from .models import (
    TERMINAL_TASK_STATUSES,
    ExecutionState,
    MultiAgentRunResult,
    RunBudget,
    SubagentResult,
    SubagentTask,
    TaskStatus,
)
from .registry import AgentRegistry

logger = get_logger(__name__)

#: Checkpoint key holding the root's shared token ledger. The Leader's own
#: context snapshot only records its local spend; Worker spend lives here.
ROOT_BUDGET_CHECKPOINT_KEY = "root_token_budget"


@dataclass
class _RootState:
    root_run_id: str
    token_budget: Optional[TokenBudget] = None
    budget_context: Sequence[TokenBudget] = field(default_factory=tuple)
    task_ids: List[str] = field(default_factory=list)
    fingerprints: Counter[str] = field(default_factory=Counter)
    closed: bool = False
    leader_usage_complete: bool = True


@dataclass
class _TaskRecord:
    task_id: str
    root_run_id: str
    parent_run_id: str
    agent_name: str
    instruction: str
    depth: int
    created_at: float
    status: TaskStatus = TaskStatus.PENDING
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    result: Optional[SubagentResult] = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    timed_out: bool = False
    future: Optional[Future[None]] = None
    execution_state: ExecutionState = ExecutionState.QUEUED
    cancel_requested_at: Optional[float] = None
    stopped_at: Optional[float] = None
    control: Optional[ExecutionControl] = None
    contract: Optional[DelegationContract] = None
    selection_reason: str = ""
    parent_control: Optional[ExecutionControl] = None
    capacity_acquired: bool = False
    execution_finished: bool = False
    execution_policy: Optional[ToolExecution] = None
    usage_complete: bool = True
    instruction_version: int = 0


class MultiAgentOrchestrator:
    """Runs Worker agents on behalf of a Leader through tool calls.

    Every registered factory must return a fresh :class:`ReActAgent`. A child
    fatal error only fails that child; it becomes structured data the Leader
    can reason about. Orchestrator invariant failures remain fatal to the root.
    """

    def __init__(
        self,
        registry: AgentRegistry,
        budget: Optional[RunBudget] = None,
        *,
        capacity: Optional[threading.BoundedSemaphore] = None,
    ) -> None:
        self.registry = registry
        self.budget = budget or RunBudget()
        self._capacity = capacity
        self._executor = ThreadPoolExecutor(
            max_workers=self.budget.max_parallel_tasks,
            thread_name_prefix="subagent",
        )
        self._roots: Dict[str, _RootState] = {}
        self._tasks: Dict[str, _TaskRecord] = {}
        self._condition = threading.Condition(threading.RLock())
        self._active_root: ContextVar[Optional[str]] = ContextVar(
            f"multi_agent_root_{id(self)}", default=None
        )
        self._closed = False

    def leader_tools(self) -> List[BaseTool]:
        """Return spawn/status/wait/cancel tools for a Leader registry."""

        from .tools import create_leader_tools

        return create_leader_tools(self)

    def run_leader(
        self,
        leader: ReActAgent,
        task: str,
        *,
        resume_from: Optional[Dict[str, object]] = None,
    ) -> MultiAgentRunResult:
        """Run a Leader with an isolated root id and clean up orphan Workers."""

        with self.leader_scope(resume_from=resume_from) as root_run_id:
            leader_result = leader.run(task, resume_from=resume_from)
            leader_accounting = getattr(leader_result, "token_budget", None)
            with self._condition:
                self._roots[root_run_id].leader_usage_complete = (
                    bool(leader_accounting.get("usage_complete", True)) if leader_accounting is not None else True
                )

        self.wait_for_stopped(root_run_id)
        subagents = self.results_for_run(root_run_id)
        with self._condition:
            token_budget = self._roots[root_run_id].token_budget
        accounting = token_budget.snapshot() if token_budget is not None else None
        return MultiAgentRunResult(
            root_run_id=root_run_id,
            answer=leader_result.answer,
            success=leader_result.success,
            steps=leader_result.steps,
            tokens=(
                accounting["total_tokens"] if accounting is not None
                else leader_result.tokens + sum(item.tokens for item in subagents)
            ),
            stop_reason=leader_result.stop_reason,
            trajectory=leader_result.trajectory,
            subagents=subagents,
            checkpoint=self.attach_root_budget(
                root_run_id, getattr(leader_result, "checkpoint", None)
            ),
            pending_job_ids=list(getattr(leader_result, "pending_job_ids", []) or []),
            token_budget=accounting,
            usage_complete=self.usage_complete(root_run_id),
            preparation_failed=getattr(leader_result, "preparation_failed", False),
            rag_results=list(getattr(leader_result, "rag_results", [])),
            rag_trace_truncated=getattr(leader_result, "rag_trace_truncated", False),
        )

    def attach_root_budget(
        self, root_run_id: str, checkpoint: Optional[Dict[str, object]],
    ) -> Optional[Dict[str, object]]:
        """Return ``checkpoint`` carrying the root ledger, so a resume keeps
        the whole run's spend (Leader and Workers) instead of starting over."""

        if checkpoint is None:
            return None
        accounting = self.token_budget_for_run(root_run_id)
        if accounting is None:
            return checkpoint
        return {**checkpoint, ROOT_BUDGET_CHECKPOINT_KEY: accounting}

    @contextmanager
    def leader_scope(
        self, *, resume_from: Optional[Dict[str, object]] = None,
    ) -> Iterator[str]:
        """Activate delegation tools for one Leader execution context."""

        if self._closed:
            raise FatalToolError("Multi-agent orchestrator is closed.")
        if self._active_root.get() is not None:
            raise FatalToolError("Nested leader runs are not supported.")

        root_run_id = uuid.uuid4().hex[:12]
        restored = (resume_from or {}).get(ROOT_BUDGET_CHECKPOINT_KEY)
        if isinstance(restored, dict):
            # The ledger records the run's own limit; a later config change
            # must not refund or re-grant allowance already committed to it.
            token_budget: Optional[TokenBudget] = TokenBudget.from_snapshot(restored)
        elif self.budget.max_total_tokens is not None:
            token_budget = TokenBudget(self.budget.max_total_tokens)
        else:
            token_budget = None
        with self._condition:
            self._roots[root_run_id] = _RootState(
                root_run_id=root_run_id, token_budget=token_budget
            )
        token = self._active_root.set(root_run_id)
        with bind_log_context(
            root_run_id=root_run_id, agent_name="leader"
        ), run_log_file(root_run_id, id_field="root_run_id"), budget_scope(token_budget):
            # Capture before leader.run creates its local budget. A Worker's
            # spend belongs to the root, not to the Leader's local allowance.
            with self._condition:
                self._roots[root_run_id].budget_context = capture_budget_context()
            log_event(logger, logging.INFO, "multi_agent.root.started")
            try:
                yield root_run_id
            finally:
                self._close_root(root_run_id)
                log_event(
                    logger,
                    logging.INFO,
                    "multi_agent.root.completed",
                    subagent_count=len(self.tasks_for_run(root_run_id)),
                )
                self._active_root.reset(token)

    def spawn_subagent(
        self, role: str, task: str, contract: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        """Start a Worker and return immediately with a task handle."""

        root_run_id = self._active_root_id()
        role = str(role or "").strip()
        instruction = str(task or "").strip()
        if not instruction:
            raise RecoverableToolError("Subagent task must be non-empty.")
        parsed_contract = parse_contract(contract)
        selection = self.registry.select(role, instruction, parsed_contract)
        role = selection.agent_name
        contract_key = "" if parsed_contract is None else json.dumps(
            parsed_contract.to_dict(), sort_keys=True, ensure_ascii=False,
        )
        # Case and whitespace inside JSON enum/const values are semantic.
        # Only the free-text instruction uses the historical normalization.
        fingerprint = hashlib.sha256(
            (self._fingerprint(role, instruction) + "\0" + contract_key).encode("utf-8")
        ).hexdigest()
        parent_control = get_execution_control()
        if parent_control is not None:
            parent_control.check()
        steering = get_steering()
        instruction_version = max((
            item["sequence"] for item in steering.store.pending(steering.request_run_id, 0)
            if item["status"] == SteeringStatus.SUBMITTED.value
        ), default=0) if steering is not None else 0
        with self._condition:
            root = self._roots.get(root_run_id)
            if root is None or root.closed:
                raise FatalToolError("Active multi-agent root is unavailable.")
            if len(root.task_ids) >= self.budget.max_subagents:
                raise RecoverableToolError(
                    f"Subagent budget exhausted ({self.budget.max_subagents})."
                )
            if 1 > self.budget.max_depth:
                raise RecoverableToolError(
                    f"Subagent depth limit reached ({self.budget.max_depth})."
                )
            if root.fingerprints[fingerprint] >= self.budget.max_repeated_task:
                raise RecoverableToolError(
                    "An equivalent subagent task was already dispatched; "
                    "reuse its task id or change the instruction."
                )

            capacity_acquired = False
            if self._capacity is not None:
                if not self._capacity.acquire(blocking=False):
                    raise RecoverableToolError(
                        "Worker capacity is occupied by running or stopping tasks; try again after they stop."
                    )
                capacity_acquired = True

            task_id = uuid.uuid4().hex[:12]
            record = _TaskRecord(
                task_id=task_id,
                root_run_id=root_run_id,
                parent_run_id=root_run_id,
                agent_name=role,
                instruction=instruction,
                depth=1,
                created_at=time.time(),
                contract=parsed_contract,
                selection_reason=selection.reason,
                parent_control=parent_control,
                capacity_acquired=capacity_acquired,
                instruction_version=instruction_version,
            )
            self._tasks[task_id] = record
            root.task_ids.append(task_id)
            root.fingerprints[fingerprint] += 1
            try:
                record.future = self._executor.submit(self._execute_task, task_id)
                record.future.add_done_callback(lambda future: self._task_stopped(task_id, future))
            except BaseException:
                del self._tasks[task_id]
                root.task_ids.remove(task_id)
                root.fingerprints[fingerprint] -= 1
                if capacity_acquired:
                    self._capacity.release()
                raise

        log_event(
            logger,
            logging.INFO,
            "subagent.dispatched",
            task_id=task_id,
            agent_name=role,
            instruction_chars=len(instruction),
            selection_reason=selection.reason,
            selection_scores=selection.scores,
        )

        return {
            "task_id": task_id,
            "agent_name": role,
            "status": TaskStatus.PENDING.value,
            "execution_state": ExecutionState.QUEUED.value,
            "selection_reason": selection.reason,
            "instruction_version": instruction_version,
        }

    def get_subagent_status(self, task_id: str) -> Dict[str, object]:
        root_run_id = self._active_root_id()
        with self._condition:
            record = self._owned_task(root_run_id, task_id)
            data = self._snapshot(record).to_dict()
            if record.result is not None:
                data["result"] = self._normalized_result(record).to_dict()
            return data

    def wait_subagents(
        self,
        task_ids: Sequence[str],
        timeout_seconds: float = 60.0,
    ) -> List[Dict[str, object]]:
        control = get_execution_control()
        steering = get_steering()
        if control is not None:
            control.check()
        root_run_id = self._active_root_id()
        if not isinstance(task_ids, (list, tuple)) or not task_ids:
            raise RecoverableToolError("task_ids must be a non-empty array.")
        if timeout_seconds <= 0:
            raise RecoverableToolError("timeout_seconds must be positive.")

        ids = [str(item) for item in task_ids]
        wait_started = time.monotonic()
        deadline = time.monotonic() + timeout_seconds
        with self._condition:
            for task_id in ids:
                self._owned_task(root_run_id, task_id)
            while True:
                if control is not None:
                    control.check()
                records = [self._owned_task(root_run_id, item) for item in ids]
                if all(item.status in TERMINAL_TASK_STATUSES for item in records):
                    log_event(
                        logger,
                        logging.INFO,
                        "subagent.wait.completed",
                        task_ids=ids,
                        elapsed_ms=round((time.monotonic() - wait_started) * 1000, 2),
                    )
                    return [self._result_payload(item) for item in records]
                if steering is not None and any(
                    item["status"] == SteeringStatus.QUEUED.value
                    for item in steering.store.pending(steering.request_run_id, 0)
                ):
                    # Waiting may yield progress; the Worker keeps its original
                    # instruction and execution state until the Leader decides.
                    return [self._wait_progress(item) for item in records]
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    pending = [
                        item.task_id
                        for item in records
                        if item.status not in TERMINAL_TASK_STATUSES
                    ]
                    log_event(
                        logger,
                        logging.WARNING,
                        "subagent.wait.timed_out",
                        task_ids=ids,
                        pending_task_ids=pending,
                        timeout_seconds=timeout_seconds,
                    )
                    raise RecoverableToolError(
                        f"Timed out waiting for subagents: {', '.join(pending)}."
                    )
                interval = min(remaining, 0.05) if steering is not None else remaining
                self._condition.wait(timeout=min(interval, 0.05, control.remaining())
                                     if control is not None else interval)

    def _wait_progress(self, record: _TaskRecord) -> Dict[str, object]:
        if record.status in TERMINAL_TASK_STATUSES:
            data = self._result_payload(record)
        else:
            data = self._snapshot(record).to_dict()
            data.update(success=None, error_type=None, stop_reason=None)
        data["wait_reason"] = "steering"
        return data

    def cancel_subagent(self, task_id: str) -> Dict[str, object]:
        root_run_id = self._active_root_id()
        with self._condition:
            record = self._owned_task(root_run_id, task_id)
            self._cancel_record(record, TaskStatus.CANCELLED)
            return self._snapshot(record).to_dict()

    def tasks_for_run(self, root_run_id: str) -> List[SubagentTask]:
        with self._condition:
            root = self._roots.get(root_run_id)
            if root is None:
                return []
            return [self._snapshot(self._tasks[item]) for item in root.task_ids]

    def results_for_run(self, root_run_id: str) -> List[SubagentResult]:
        with self._condition:
            root = self._roots.get(root_run_id)
            if root is None:
                return []
            return [self._normalized_result(self._tasks[item]) for item in root.task_ids]

    def token_budget_for_run(self, root_run_id: str) -> Optional[Dict[str, object]]:
        with self._condition:
            root = self._roots.get(root_run_id)
            budget = root.token_budget if root is not None else None
        return budget.snapshot() if budget is not None else None

    def usage_complete(self, root_run_id: str) -> bool:
        with self._condition:
            root = self._roots.get(root_run_id)
            if root is None:
                return True
            if not root.leader_usage_complete or any(
                not self._tasks[task_id].usage_complete for task_id in root.task_ids
            ):
                return False
            if any(self._tasks[task_id].execution_state != ExecutionState.STOPPED for task_id in root.task_ids):
                return False
            budgets = tuple(root.budget_context)
        return all(budget.snapshot()["usage_complete"] for budget in budgets)

    def result_payloads_for_run(
        self, root_run_id: str, *, include_trajectory: bool = False
    ) -> List[Dict[str, object]]:
        """Like :meth:`results_for_run`, but as JSON-ready dicts carrying each
        task's current ``status`` -- for HTTP/UI responses.

        ``SubagentResult`` (what :meth:`results_for_run` returns, and what a
        Leader sees from ``wait_subagents``/``get_subagent_status``) has no
        ``status`` field of its own; those two tools add it on top via
        :meth:`_result_payload`. The final summary a UI renders after a run
        (e.g. the ``/api/stream`` "done" event) needs the same treatment: a
        Worker the Leader dispatched but never checked on again (no
        ``wait_subagents``/``get_subagent_status`` call before finishing)
        would otherwise be reported with no status at all, which a client
        merging it onto its last-known "pending" card (from the
        ``spawn_subagent`` result) renders as stuck pending forever, even
        though the Worker actually succeeded, failed, or was cancelled when
        the root closed.
        """
        with self._condition:
            root = self._roots.get(root_run_id)
            if root is None:
                return []
            return [
                self._result_payload(self._tasks[item], include_trajectory=include_trajectory)
                for item in root.task_ids
            ]

    def close(self, timeout_seconds: float = 2.0) -> List[str]:
        """Request shutdown and return task ids whose execution has not stopped.

        Python cannot kill an arbitrary thread. Such a task stays STOPPING
        and retains shared capacity until its Future actually finishes.
        Calling close again may wait for those remaining executions.
        """

        self._validate_wait_timeout(timeout_seconds)
        deadline = time.monotonic() + timeout_seconds
        with self._condition:
            self._closed = True
            for record in self._tasks.values():
                if record.status not in TERMINAL_TASK_STATUSES:
                    self._cancel_record(record, TaskStatus.CANCELLED)
        self._executor.shutdown(wait=False, cancel_futures=True)
        remaining = self._wait_stopped(list(self._tasks), deadline)
        if remaining:
            log_event(logger, logging.WARNING, "multi_agent.close.incomplete", task_ids=remaining)
        return remaining

    def wait_for_stopped(self, root_run_id: str, timeout_seconds: float = 2.0) -> List[str]:
        """Bound cleanup independently of a task's logical result deadline."""

        self._validate_wait_timeout(timeout_seconds)
        with self._condition:
            root = self._roots.get(root_run_id)
            ids = list(root.task_ids) if root is not None else []
        return self._wait_stopped(ids, time.monotonic() + timeout_seconds)

    def retry_cleanup(self, timeout_seconds: float = 0.05) -> List[str]:
        """Retry retained resources after close without repeating cancellation logs."""

        self._validate_wait_timeout(timeout_seconds)
        with self._condition:
            task_ids = list(self._tasks)
        return self._wait_stopped(task_ids, time.monotonic() + timeout_seconds)

    @staticmethod
    def _validate_wait_timeout(timeout_seconds: float) -> None:
        if isinstance(timeout_seconds, bool) or not math.isfinite(timeout_seconds) or timeout_seconds < 0:
            raise ValueError("Cleanup timeout must be finite and non-negative.")

    def _wait_stopped(self, task_ids: Sequence[str], deadline: float) -> List[str]:
        while True:
            with self._condition:
                remaining = [task_id for task_id in task_ids
                             if self._tasks[task_id].execution_state != ExecutionState.STOPPED]
                wait = deadline - time.monotonic()
                if not remaining or wait <= 0:
                    return remaining
                cleanup = [self._tasks[task_id] for task_id in remaining
                           if self._tasks[task_id].execution_finished]
            # Killing/reaping is I/O. Never hold the task condition while
            # waiting on it, since other Workers need to finish independently.
            for record in cleanup:
                reap = getattr(record.execution_policy, "cleanup_pending", None)
                if reap is not None:
                    reap(max(0.0, min(0.05, deadline - time.monotonic())))
                with self._condition:
                    if not self._has_pending_cleanup(record):
                        self._mark_execution_stopped(record)
            with self._condition:
                self._condition.wait(timeout=max(0, min(0.05, deadline - time.monotonic())))

    def __enter__(self) -> "MultiAgentOrchestrator":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _execute_task(self, task_id: str) -> None:
        with self._condition:
            record = self._tasks[task_id]
            if record.status == TaskStatus.CANCELLED:
                return
            record.status = TaskStatus.RUNNING
            record.execution_state = ExecutionState.RUNNING
            record.started_at = time.time()
            timeout = self.budget.subagent_timeout_seconds
            if record.contract is not None and record.contract.timeout_seconds is not None:
                timeout = min(timeout, record.contract.timeout_seconds)
            deadline = time.monotonic() + timeout
            if record.parent_control is not None and record.parent_control.deadline is not None:
                deadline = min(deadline, record.parent_control.deadline)
            record.control = ExecutionControl(deadline, record.cancel_event, parent=record.parent_control)
            self._condition.notify_all()

        with bind_log_context(
            root_run_id=record.root_run_id,
            task_id=record.task_id,
            agent_name=record.agent_name,
        ), use_budget_context(self._roots[record.root_run_id].budget_context), use_execution_control(record.control), use_steering(None):
            self._execute_task_in_context(record)

    def _execute_task_in_context(self, record: _TaskRecord) -> None:
        """Execute a Worker with correlation context propagated into its thread."""

        log_event(logger, logging.INFO, "subagent.started")

        timer = threading.Timer(
            max(0.0, record.control.deadline - time.monotonic()),
            self._timeout_task,
            args=(record.task_id,),
        )
        timer.daemon = True
        timer.start()
        agent_started = False
        try:
            record.control.check()
            agent = self.registry.prepare(record.agent_name, record.contract)
            record.execution_policy = agent.tool_execution
            record.control.check()
            if record.contract is not None and record.contract.max_tokens is not None:
                agent.max_tokens = min(agent.max_tokens, record.contract.max_tokens)
            agent_started = True
            outcome = agent.run(
                render_instruction(record.instruction, record.contract),
                cancellation_event=record.cancel_event, execution_control=record.control,
            )
            accounting = getattr(outcome, "token_budget", None)
            record.usage_complete = (
                bool(accounting.get("usage_complete", True)) if accounting is not None else True
            )
            result = SubagentResult(
                task_id=record.task_id,
                agent_name=record.agent_name,
                success=outcome.success,
                answer=outcome.answer,
                stop_reason=outcome.stop_reason,
                error_type=None if outcome.success else outcome.stop_reason.split(":", 1)[0],
                trajectory=outcome.trajectory,
                steps=outcome.steps,
                tokens=outcome.tokens,
                rag_results=list(getattr(outcome, "rag_results", [])),
                rag_trace_truncated=getattr(outcome, "rag_trace_truncated", False),
                instruction_version=record.instruction_version,
            )
            result = apply_result_contract(result, record.contract)
        except (DeadlineExceeded, ExecutionCancelled) as exc:
            record.usage_complete = not agent_started
            reason = "timed_out" if isinstance(exc, DeadlineExceeded) else "cancelled"
            response = getattr(exc, "response", None)
            usage = getattr(response, "usage", None)
            result = SubagentResult(
                task_id=record.task_id, agent_name=record.agent_name, success=False,
                answer=str(exc), stop_reason=reason, error_type=reason,
                tokens=usage.total_tokens if usage is not None else 0,
            )
        except Exception as exc:
            record.usage_complete = not agent_started
            log_event(
                logger,
                logging.ERROR,
                "subagent.failed",
                error_type=type(exc).__name__,
                exc_info=True,
            )
            result = SubagentResult(
                task_id=record.task_id,
                agent_name=record.agent_name,
                success=False,
                answer=f"Subagent failed: {exc}",
                stop_reason="subagent_internal_error",
                error_type=type(exc).__name__,
            )
        finally:
            timer.cancel()

        with self._condition:
            record = self._tasks[record.task_id]
            # The timer may be delayed by scheduling. The absolute deadline
            # still prevents accepting a result that arrived too late.
            if record.status not in TERMINAL_TASK_STATUSES:
                if time.monotonic() >= record.control.deadline or result.stop_reason in ("timed_out", "tool_timeout"):
                    self._cancel_record(record, TaskStatus.TIMED_OUT)
                elif record.cancel_event.is_set() or result.stop_reason == "cancelled":
                    self._cancel_record(record, TaskStatus.CANCELLED)
            if record.status in (TaskStatus.CANCELLED, TaskStatus.TIMED_OUT):
                record.result = replace(
                    result, success=False, execution_success=False, data=None,
                    answer=("Subagent exceeded its execution timeout." if record.status == TaskStatus.TIMED_OUT
                            else "Subagent task cancelled."),
                    stop_reason=record.status.value,
                    error_type="timeout" if record.status == TaskStatus.TIMED_OUT else "cancelled",
                )
            else:
                record.result = result
                record.status = (
                    TaskStatus.SUCCEEDED if result.success else TaskStatus.FAILED
                )
            if record.finished_at is None:
                record.finished_at = time.time()
            self._condition.notify_all()
            log_event(
                logger,
                logging.INFO if record.status == TaskStatus.SUCCEEDED else logging.WARNING,
                "subagent.completed",
                status=record.status.value,
                success=record.result.success if record.result else False,
                steps=record.result.steps if record.result else 0,
                tokens=record.result.tokens if record.result else 0,
                elapsed_ms=round(
                    ((record.finished_at or time.time()) - (record.started_at or record.created_at))
                    * 1000,
                    2,
                ),
            )

    def _task_stopped(self, task_id: str, future: Future[None]) -> None:
        """Release capacity only after the submitted callable has exited."""

        with self._condition:
            record = self._tasks[task_id]
            if record.execution_state == ExecutionState.STOPPED:
                return
            if not future.cancelled() and future.exception() is not None:
                if record.status not in TERMINAL_TASK_STATUSES:
                    record.status = TaskStatus.FAILED
                    record.finished_at = time.time()
            record.execution_finished = True
            record.future = None
            record.control = None
            record.parent_control = None
            if self._has_pending_cleanup(record):
                record.execution_state = ExecutionState.STOPPING
                record.cancel_requested_at = record.cancel_requested_at or time.time()
            else:
                self._mark_execution_stopped(record)
            self._condition.notify_all()

    @staticmethod
    def _has_pending_cleanup(record: _TaskRecord) -> bool:
        pending = getattr(record.execution_policy, "has_pending_cleanup", None)
        return bool(pending is not None and pending())

    def _mark_execution_stopped(self, record: _TaskRecord) -> None:
        if record.execution_state == ExecutionState.STOPPED:
            return
        record.execution_state = ExecutionState.STOPPED
        record.stopped_at = time.time()
        record.execution_policy = None
        if record.capacity_acquired:
            record.capacity_acquired = False
            self._capacity.release()
        self._condition.notify_all()

    def _timeout_task(self, task_id: str) -> None:
        with self._condition:
            record = self._tasks.get(task_id)
            if record is None or record.status in TERMINAL_TASK_STATUSES:
                return
            self._cancel_record(record, TaskStatus.TIMED_OUT)
            log_event(
                logger,
                logging.WARNING,
                "subagent.timed_out",
                task_id=record.task_id,
                agent_name=record.agent_name,
            )

    def _close_root(self, root_run_id: str) -> None:
        with self._condition:
            root = self._roots.get(root_run_id)
            if root is None:
                return
            root.closed = True
            for task_id in root.task_ids:
                record = self._tasks[task_id]
                if record.status not in TERMINAL_TASK_STATUSES:
                    self._cancel_record(record, TaskStatus.CANCELLED)
            self._condition.notify_all()

    def _cancel_record(self, record: _TaskRecord, status: TaskStatus) -> None:
        if record.status in TERMINAL_TASK_STATUSES:
            return
        record.cancel_event.set()
        record.status = status
        record.timed_out = status == TaskStatus.TIMED_OUT
        record.cancel_requested_at = time.time()
        record.execution_state = ExecutionState.STOPPING
        record.finished_at = time.time()
        record.result = self._normalized_result(record)
        if record.future is not None:
            record.future.cancel()
        self._condition.notify_all()
        log_event(
            logger,
            logging.INFO,
            "subagent.cancelled",
            task_id=record.task_id,
            agent_name=record.agent_name,
            status=status.value,
        )

    def _active_root_id(self) -> str:
        if self._closed:
            raise FatalToolError("Multi-agent orchestrator is closed.")
        root_run_id = self._active_root.get()
        if not root_run_id:
            raise FatalToolError(
                "Subagent tools must be called inside an active Leader run."
            )
        return str(root_run_id)

    def _owned_task(self, root_run_id: str, task_id: str) -> _TaskRecord:
        record = self._tasks.get(str(task_id))
        if record is None or record.root_run_id != root_run_id:
            raise RecoverableToolError(
                f"Unknown subagent task id {task_id!r} for this leader run."
            )
        return record

    @staticmethod
    def _fingerprint(role: str, instruction: str) -> str:
        normalized = " ".join(instruction.lower().split())
        return hashlib.sha256(f"{role}\0{normalized}".encode("utf-8")).hexdigest()

    @staticmethod
    def _snapshot(record: _TaskRecord) -> SubagentTask:
        return SubagentTask(
            task_id=record.task_id,
            root_run_id=record.root_run_id,
            parent_run_id=record.parent_run_id,
            agent_name=record.agent_name,
            instruction=record.instruction,
            status=record.status,
            depth=record.depth,
            created_at=record.created_at,
            started_at=record.started_at,
            finished_at=record.finished_at,
            execution_state=record.execution_state,
            cancel_requested_at=record.cancel_requested_at,
            stopped_at=record.stopped_at,
            selection_reason=record.selection_reason,
            instruction_version=record.instruction_version,
        )

    @staticmethod
    def _normalized_result(record: _TaskRecord) -> SubagentResult:
        if record.result is not None:
            return replace(
                record.result, execution_state=record.execution_state,
                cancel_requested_at=record.cancel_requested_at, stopped_at=record.stopped_at,
                selection_reason=record.selection_reason,
                instruction_version=record.instruction_version,
            )
        reason = record.status.value
        return SubagentResult(
            task_id=record.task_id,
            agent_name=record.agent_name,
            success=False,
            answer=f"Subagent task {reason}.",
            stop_reason=reason,
            error_type=reason,
            execution_state=record.execution_state,
            cancel_requested_at=record.cancel_requested_at,
            stopped_at=record.stopped_at,
            selection_reason=record.selection_reason,
            instruction_version=record.instruction_version,
        )

    def _result_payload(
        self, record: _TaskRecord, *, include_trajectory: bool = False
    ) -> Dict[str, object]:
        data: Dict[str, object] = self._normalized_result(record).to_dict(
            include_trajectory=include_trajectory
        )
        data["status"] = record.status.value
        return data
