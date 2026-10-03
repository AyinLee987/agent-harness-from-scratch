"""ReAct loop — the think → act → observe cycle.

Extracted from :class:`~agent.ReActAgent`.  The :class:`ReActLoop` owns the
graph construction, the think/act node implementations, and the main ``run()``
entry point.  It is wired together with a :class:`StateGraph` from
:mod:`.graph` and a :class:`ToolDispatcher` from :mod:`.dispatch`.

Guardrails included: a hard step/token budget, a finish check, and
retry-once-then-fail handling of malformed tool calls.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from ..async_utils import run_in_thread
from ..compression import ContextCompressor
from ..context import ContextProvider
from ..errors import FatalToolError, RecoverableToolError
from ..execution_control import (
    DeadlineExceeded, ExecutionCancelled, ExecutionControl,
    get_execution_control, use_execution_control,
)
from ..jobs.models import SuspendRun
from ..jobs.runner import JobCancelled
from ..llm import BaseLLM, LLMResponse, ToolCall, Usage, estimate_tokens, parse_tool_arguments
from ..memory import MemoryManager, RunCompletedEvent
from ..memory.integrity import ContextIntegrityError
from ..progress import ObservationProgress
from ..observability import bind_log_context, get_logger, log_event, run_log_file
from ..retry import TransientLLMError
from ..safety import ToolOutputGuard
from ..state.context import ExecutionContext, Step
from ..state.steering import get_steering
from ..state.memory import LongTermMemory, ShortTermMemory
from ..tools import ToolRegistry
from ..tool_execution import (
    ProcessToolExecution, ToolExecution, TOOL_CANCELLATION_EVENT_KEY, TOOL_DEADLINE_KEY,
)
from ..tool_outputs import OUTPUT_SCHEMA, READ_OUTPUT_TOOL, bounded_observation, fit_tool_context, read_output
from ..token_budget import BudgetExceeded, TokenBudget, budget_scope, budgeted_chat, reserve_model_call
from .dispatch import ToolDispatcher, is_failure_observation
from .events import (
    ANSWER_SUPERSEDED,
    ERROR,
    REFLECTION,
    RUN_COMPLETED,
    RUN_STARTED,
    SUSPENDED,
    STEER_APPLIED,
    STEER_SUBMITTED,
    TEXT,
    THINK_COMPLETED,
    THINK_STARTED,
    TOOL_COMPLETED,
    TOOL_STARTED,
    CallModel,
    CallTool,
    CommitAnswer,
    ManageContext,
    ReadSteering,
    RunEvent,
)
from .graph import StateGraph
from .retrieval_trace import (
    capture_run_retrievals, drain_retrieval_events, retrieval_records, retrieval_trace_truncated,
)
from .tool_router import ToolSelector, filtered_schemas

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful ReAct agent. Reason step by step. Use the provided tools "
    "when they help answer the user's request. If a memory_search tool is available "
    "and the user asks about something you might have stored from past conversations "
    "or domain knowledge, call it proactively. When you have enough information, "
    "respond with a final answer and do not call any more tools."
)

# Set on ctx.state after a step where at least one tool call failed (see
# is_failure_observation). The *next* think call is forced to run with no
# tool schemas offered, so the model must respond in plain text instead of
# immediately firing off another tool call -- a soft "try a different
# source" hint appended to the observation text turned out not to be enough
# on its own (a model mid-retry-spiral kept issuing tool calls straight
# through it); withholding tools for one turn makes reflection mandatory
# rather than hoped-for. See FORCED_REFLECTION_PROMPT and its use in
# _act_node / _think_node below.
REFLECT_AFTER_FAILURE_STATE_KEY = "__reflect_after_failure__"

# The batch and cursor belong in the checkpoint, not the driver's transient
# state: SuspendRun ends that driver while the tool step is still unfinished.
PENDING_TOOLS_STATE_KEY = "__pending_tools__"

FORCED_REFLECTION_PROMPT = (
    "Your last tool call failed. Before doing anything else, briefly explain "
    "(1) why you think it failed and (2) what you will try differently -- a "
    "different source or approach, or stopping here and reporting what you "
    "already have. Do not call a tool in this reply; you will get to act "
    "again right after."
)

logger = get_logger(__name__)


#: ``stop_reason`` for a run that stopped because it is waiting on
#: long-running jobs. Distinct from every other stop reason in that it is
#: not a failure and not an ending: the run is expected to continue, via
#: ``ReActLoop.run(resume_from=result.checkpoint)``.
SUSPENDED_STOP_REASON = "suspended_on_jobs"


@dataclass
class AgentResult:
    """The outcome of an agent run.

    ``checkpoint``/``pending_job_ids`` are populated only when
    ``stop_reason`` is :data:`SUSPENDED_STOP_REASON`; for every other
    outcome they stay ``None``/empty, so nothing that does not use jobs
    pays any attention to them.
    """

    answer: str
    success: bool
    steps: int
    tokens: int
    stop_reason: str
    trajectory: List[Dict[str, Any]]
    checkpoint: Optional[Dict[str, Any]] = None
    pending_job_ids: List[str] = field(default_factory=list)
    token_budget: Dict[str, Any] = field(default_factory=dict)
    #: No model/tool action in this invocation ran after context preparation failed.
    preparation_failed: bool = False
    rag_results: List[Dict[str, Any]] = field(default_factory=list)
    rag_trace_truncated: bool = False

    @property
    def suspended(self) -> bool:
        return self.stop_reason == SUSPENDED_STOP_REASON


class ReActLoop:
    """A minimal but production-shaped ReAct agent loop.

    The loop is powered by a :class:`~.graph.StateGraph` that encodes the ReAct
    state machine.  Nodes are ``think`` (LLM call) and ``act`` (tool dispatch).
    The graph is built once at construction time and reused across runs.
    """

    def __init__(
        self,
        llm: BaseLLM,
        tools: ToolRegistry,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_steps: int = 10,
        max_tokens: int = 100_000,
        short_term: Optional[ShortTermMemory] = None,
        long_term: Optional[LongTermMemory] = None,
        compressor: Optional[ContextCompressor] = None,
        output_guard: Optional[ToolOutputGuard] = None,
        compress_at_fraction: float = 0.6,
        max_tool_retries: int = 1,
        loop_detection: bool = True,
        loop_same_call_limit: int = 3,
        source_failure_hint_threshold: int = 2,
        agent_name: str = "agent",
        memory_manager: Optional[MemoryManager] = None,
        memory_namespace: str = "default",
        memory_subject_id: str = "anonymous",
        context_providers: Optional[Sequence[ContextProvider]] = None,
        tool_selector: Optional[ToolSelector] = None,
        token_budget: Optional[TokenBudget] = None,
        output_reserve_tokens: int = 256,
        tool_execution: Optional[ToolExecution] = None,
        tool_timeout_seconds: Optional[float] = None,
        process_safe_tools: Sequence[str] = (),
        progress_policy: Optional[ObservationProgress] = None,
        max_tool_output_chars: int = 8192,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.max_tokens = max_tokens
        self.short_term = short_term or ShortTermMemory(llm)
        self.long_term = long_term
        self.compressor = compressor
        self.compress_at_fraction = compress_at_fraction
        self.output_guard = output_guard
        self.max_tool_retries = max_tool_retries
        self.loop_detection = loop_detection
        self.loop_same_call_limit = loop_same_call_limit
        self.agent_name = agent_name
        self.memory_manager = memory_manager
        self.memory_namespace = memory_namespace
        self.memory_subject_id = memory_subject_id
        self.context_providers = list(context_providers or [])
        # None keeps every tool's schema in every prompt -- the behaviour
        # before tool routing existed, and still the right one for a
        # handful of tools. See agent/trigger/tool_router.py.
        self.tool_selector = tool_selector
        if isinstance(output_reserve_tokens, bool) or not isinstance(output_reserve_tokens, int) or output_reserve_tokens < 1:
            raise ValueError("output_reserve_tokens must be a positive integer")
        if isinstance(max_tool_output_chars, bool) or not isinstance(max_tool_output_chars, int) or max_tool_output_chars < 256:
            raise ValueError("max_tool_output_chars must be an integer of at least 256")
        if tool_execution is not None and tool_timeout_seconds is not None:
            raise ValueError("Choose tool_execution or tool_timeout_seconds")
        if READ_OUTPUT_TOOL in tools:
            raise ValueError(f"{READ_OUTPUT_TOOL} is reserved for retained observations")
        self.token_budget = token_budget
        self.output_reserve_tokens = output_reserve_tokens
        self.progress_policy = progress_policy
        self.max_tool_output_chars = max_tool_output_chars
        self.answer_requires_handoff: Optional[Callable[[str], bool]] = None
        self.handoff_on_steer = False
        if tool_timeout_seconds is not None:
            tool_execution = ProcessToolExecution(tool_timeout_seconds, process_safe_tools)
        self._dispatcher = ToolDispatcher(
            tools,
            max_retries=max_tool_retries,
            source_failure_hint_threshold=source_failure_hint_threshold,
            execution=tool_execution,
        )
        self._graph = self._build_graph()

    # -- graph construction -------------------------------------------------
    def _build_graph(self) -> StateGraph:
        """Build the ReAct state graph.

        ::

            [think] ──(tool_calls)──▶ [act] ──(fixed)──▶ [think]
               │             │
               │             └──(forced reflection)──▶ [think]
               └──(answer)──▶ __end__

        The ``think`` → ``think`` self-edge is for a forced-reflection turn
        (see REFLECT_AFTER_FAILURE_STATE_KEY): that branch of _think_node
        never dispatches a tool and never finishes, it just needs to loop
        straight back to a normal think call.
        """
        g = StateGraph()
        g.add_node("think", self._think_node)
        g.add_node("act", self._act_node)
        g.set_entry_point("think")
        g.add_conditional_edges(
            "think",
            _route_by_next,
            {"tools": "act", "finish": "__end__", "think": "think"},
        )
        g.add_conditional_edges(
            "act",
            _route_by_next,
            {"think": "think", "finish": "__end__"},
        )
        return g

    @property
    def tools(self) -> ToolRegistry:
        return self._tools

    @tools.setter
    def tools(self, value: ToolRegistry) -> None:
        self._tools = value
        dispatcher = getattr(self, "_dispatcher", None)
        if dispatcher is not None:
            dispatcher.registry = value

    @property
    def tool_execution(self) -> ToolExecution:
        return self._dispatcher.execution

    @tool_execution.setter
    def tool_execution(self, value: ToolExecution) -> None:
        self._dispatcher.execution = value

    # -- public API ---------------------------------------------------------
    def run(
        self,
        task: str,
        cancellation_event: Optional[threading.Event] = None,
        resume_from: Optional[Dict[str, Any]] = None,
        execution_control: Optional[ExecutionControl] = None,
    ) -> AgentResult:
        """Run the agent to completion on ``task`` and return an :class:`AgentResult`.

        Args:
            task: The task text. Ignored when ``resume_from`` is given --
                a resumed run continues the transcript it already has.
            cancellation_event: Checked at step boundaries and around each
                tool call.
            resume_from: A checkpoint from a previously suspended run (see
                :attr:`AgentResult.checkpoint`). The transcript, trajectory
                and consumed budget are restored, and the context providers
                are **not** re-run: they prepared this conversation once
                already, and replaying them would inject a second copy of
                the same retrieved evidence.
        """
        generator = self.iter_run(
            task, cancellation_event=cancellation_event, resume_from=resume_from,
            execution_control=execution_control,
        )
        while True:
            try:
                next(generator)
            except StopIteration as done:
                return done.value

    def iter_run(
        self,
        task: str,
        cancellation_event: Optional[threading.Event] = None,
        resume_from: Optional[Dict[str, Any]] = None,
        execution_control: Optional[ExecutionControl] = None,
    ) -> Iterator[RunEvent]:
        """Run the agent, yielding a :class:`RunEvent` as each thing happens.

        Returns the :class:`AgentResult` as the generator's value, so
        :meth:`run` is exactly ``drain this and take the result``.

        This exists because ``/api/stream`` needs to observe a run *while*
        it happens, and the only previous way to do that was to
        re-implement the loop inline in the HTTP layer. The two copies then
        drifted apart -- see BUGS.md #22. Emitting events is the smallest
        thing that makes one implementation serve both, and it keeps the
        difference between the endpoints where it belongs: in transport.

        Nodes are executed here rather than by the graph, because a node
        does not perform its own I/O any more -- it yields a description of
        the call it needs (see :mod:`.events`) and this driver makes it.
        :meth:`aiter_run` is the same loop with an awaiting driver.
        """

        control = execution_control or get_execution_control()
        ctx = self._prepare_context(task, resume_from, control)
        started = time.perf_counter()
        with bind_log_context(run_id=ctx.run_id, agent_name=self.agent_name), run_log_file(
            ctx.run_id
        ):
            self._log_started(task)
            try:
                state = self._initial_state(ctx, cancellation_event)
                yield RunEvent(RUN_STARTED, {"run_id": ctx.run_id, "task": task})
                yield from drain_retrieval_events(ctx)

                traversal = self._graph.iter_steps(self._max_transitions())
                try:
                    _name, node = next(traversal)
                    while True:
                        state = yield from self._drive(node, state, ctx)
                        try:
                            _name, node = traversal.send(state)
                        except StopIteration:
                            break
                finally:
                    traversal.close()

                result = self._assemble(task, state, ctx)
                yield RunEvent(RUN_COMPLETED, self._completion_payload(result))
                self._log_completed(result, started)
                return result
            except Exception:
                if ctx.steering is not None:
                    ctx.steering.store.close(ctx.steering.request_run_id, "failed")
                log_event(
                    logger,
                    logging.ERROR,
                    "agent.run.failed",
                    elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
                    exc_info=True,
                )
                raise

    async def aiter_run(
        self,
        task: str,
        cancellation_event: Optional[threading.Event] = None,
        resume_from: Optional[Dict[str, Any]] = None,
        execution_control: Optional[ExecutionControl] = None,
    ) -> AsyncIterator[RunEvent]:
        """:meth:`iter_run` for a caller that owns an event loop.

        Identical traversal, identical nodes; the only difference is the
        driver. Tool dispatch runs in a worker thread, so a slow tool cannot
        stall every other request sharing the process (measured before this
        existed: a 300ms tool delayed a 30ms coroutine to 342ms), and a
        provider with real streaming produces :data:`TEXT` events as tokens
        arrive.

        The final :class:`AgentResult` cannot be returned -- an async
        generator may not return a value -- so it rides on the terminating
        :data:`RUN_COMPLETED` event's ``result`` key.
        """

        # Context providers retrieve (RAG) and summarize (session history);
        # _assemble writes durable memory, which can embed. Both are provider
        # I/O, and neither belongs on the event loop.
        control = execution_control or get_execution_control()
        ctx = await run_in_thread(self._prepare_context, task, resume_from, control)
        started = time.perf_counter()
        with bind_log_context(run_id=ctx.run_id, agent_name=self.agent_name), run_log_file(
            ctx.run_id
        ):
            self._log_started(task)
            try:
                state = self._initial_state(ctx, cancellation_event)
                yield RunEvent(RUN_STARTED, {"run_id": ctx.run_id, "task": task})
                for event in drain_retrieval_events(ctx):
                    yield event

                traversal = self._graph.iter_steps(self._max_transitions())
                try:
                    _name, node = next(traversal)
                    while True:
                        finished: List[Dict[str, Any]] = []
                        async for event in self._adrive(node, state, ctx, finished):
                            yield event
                        state = finished[0]
                        try:
                            _name, node = traversal.send(state)
                        except StopIteration:
                            break
                finally:
                    traversal.close()

                result = await run_in_thread(self._assemble, task, state, ctx)
                payload = self._completion_payload(result)
                payload["result"] = result
                yield RunEvent(RUN_COMPLETED, payload)
                self._log_completed(result, started)
            except Exception:
                if ctx.steering is not None:
                    await run_in_thread(ctx.steering.store.close, ctx.steering.request_run_id, "failed")
                log_event(
                    logger,
                    logging.ERROR,
                    "agent.run.failed",
                    elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
                    exc_info=True,
                )
                raise

    # -- drivers ------------------------------------------------------------
    def _drive(
        self, node: Any, state: Dict[str, Any], ctx: ExecutionContext
    ) -> Iterator[RunEvent]:
        """Run one generator node on this thread, satisfying its effects.

        Yields the node's events straight through; performs anything else it
        yields and sends the result back in. Exceptions from an effect are
        thrown *into* the node rather than propagated, so a node's own
        ``try/except`` around its I/O keeps working exactly as it read when
        the call was inline -- that is where ``TransientLLMError`` becomes a
        graceful stop and ``SuspendRun`` becomes a checkpoint.
        """

        generator = node(state)
        to_send: Any = None
        to_throw: Optional[BaseException] = None
        while True:
            try:
                with use_execution_control(ctx.state.get("__execution_control__")):
                    if to_throw is not None:
                        request = generator.throw(to_throw)
                        to_throw = None
                    else:
                        request = generator.send(to_send)
            except StopIteration as done:
                return done.value if done.value is not None else state
            except (DeadlineExceeded, ExecutionCancelled) as signal:
                return self._stop_for_control(state, ctx, signal)
            to_send = None
            if isinstance(request, RunEvent):
                yield request
                continue
            try:
                to_send = self._perform(request, ctx)
            except Exception as exc:  # noqa: BLE001 - handed to the node
                to_throw = exc
            yield from self._drain_steer_events(ctx)
            yield from drain_retrieval_events(ctx)

    async def _adrive(
        self,
        node: Any,
        state: Dict[str, Any],
        ctx: ExecutionContext,
        finished: List[Dict[str, Any]],
    ) -> AsyncIterator[RunEvent]:
        """:meth:`_drive` with an awaiting effect performer.

        The finished state is appended to ``finished`` rather than returned,
        because an async generator cannot return a value.
        """

        generator = node(state)
        to_send: Any = None
        to_throw: Optional[BaseException] = None
        while True:
            try:
                with use_execution_control(ctx.state.get("__execution_control__")):
                    if to_throw is not None:
                        request = generator.throw(to_throw)
                        to_throw = None
                    else:
                        request = generator.send(to_send)
            except StopIteration as done:
                finished.append(done.value if done.value is not None else state)
                return
            except (DeadlineExceeded, ExecutionCancelled) as signal:
                finished.append(self._stop_for_control(state, ctx, signal))
                return
            to_send = None
            if isinstance(request, RunEvent):
                yield request
                continue
            produced: List[Any] = []
            try:
                async for event in self._aperform(request, ctx, produced):
                    yield event
            except Exception as exc:  # noqa: BLE001 - handed to the node
                to_throw = exc
            else:
                to_send = produced[0] if produced else None
            for event in self._drain_steer_events(ctx):
                yield event
            for event in drain_retrieval_events(ctx):
                yield event

    def _perform(self, effect: Any, ctx: ExecutionContext) -> Any:
        """Satisfy one effect by blocking on it."""

        control = ctx.state.get("__execution_control__")
        with use_execution_control(control), capture_run_retrievals(ctx, self.agent_name):
            if control is not None:
                control.check()
            result = self._perform_effect(effect, ctx)
            if control is not None:
                try:
                    control.check()
                except (DeadlineExceeded, ExecutionCancelled) as signal:
                    if isinstance(result, LLMResponse):
                        signal.response = result
                    raise
            return result

    def _perform_effect(self, effect: Any, ctx: ExecutionContext) -> Any:

        if isinstance(effect, ReadSteering):
            return ([] if ctx.steering is None else
                    ctx.steering.store.pending(ctx.steering.request_run_id, ctx.steer_cursor))
        if isinstance(effect, CommitAnswer):
            return (ctx.steering is None or
                    ctx.steering.store.try_finish(ctx.steering.request_run_id, ctx.steer_cursor))
        if isinstance(effect, ManageContext):
            with self._model_budget(ctx):
                return self._manage_context(ctx)
        if isinstance(effect, CallModel):
            self._validate_model_context(ctx, effect.messages)
            with self._model_budget(ctx):
                return budgeted_chat(self.llm, _wire_messages(effect.messages), tools=effect.tools,
                                     on_start=lambda: self._mark_steer_submitted(ctx))
        if isinstance(effect, CallTool):
            if effect.name == READ_OUTPUT_TOOL:
                try:
                    return read_output(ctx, effect.arguments)
                except (RecoverableToolError, AttributeError) as exc:
                    return f"ERROR: {exc}"
            if self.progress_policy is not None:
                cached = self.progress_policy.cached(ctx, effect.name, effect.arguments)
                if cached is not None:
                    return cached
            return self._dispatcher.dispatch(ctx, effect.name, effect.arguments)
        raise TypeError(f"A node yielded something that is not an effect: {effect!r}")

    @contextmanager
    def _model_budget(self, ctx: ExecutionContext) -> Iterator[None]:
        with budget_scope(self.token_budget), budget_scope(ctx.token_budget):
            try:
                yield
            finally:
                ctx.tokens_used = ctx.token_budget.snapshot()["spent_tokens"]

    def _manage_context(
        self, ctx: ExecutionContext
    ) -> Tuple[List[Dict[str, Any]], int]:
        """The prompt for the next call, plus how many tokens compression saved.

        Both halves can call the model (summarizing the overflow window,
        compressing tool output), which is why this is reached through an
        effect rather than run inline in the node.
        """

        for provider in self.context_providers:
            refresh = getattr(provider, "refresh_context", None)
            if refresh is not None:
                refresh(ctx)
        managed = self.short_term.manage(ctx.messages)
        saved = 0
        if self.compressor is not None and self._near_budget(managed):
            managed, saved = self.compressor.compress_messages(
                managed, ctx.effective_requirements()
            )
        self._validate_model_context(ctx, managed)
        return managed, saved

    def _validate_model_context(
        self, ctx: ExecutionContext, messages: Sequence[Dict[str, Any]],
    ) -> None:
        # THINK_STARTED yields to callers after context management. A reviewed
        # provider can be withdrawn in that gap, before the model actually runs.
        for provider in self.context_providers:
            validate = getattr(provider, "validate_context", None)
            if validate is not None:
                validate(ctx, messages)

    async def _aperform(
        self, effect: Any, ctx: ExecutionContext, produced: List[Any]
    ) -> AsyncIterator[RunEvent]:
        """Satisfy one effect from an event loop, appending the result.

        An async generator rather than a coroutine so a streamed model call
        can emit :data:`TEXT` events as tokens arrive instead of after.
        """

        if isinstance(effect, (ManageContext, ReadSteering, CommitAnswer)):
            produced.append(await run_in_thread(self._perform, effect, ctx))
            return

        if isinstance(effect, CallTool):
            produced.append(
                await run_in_thread(
                    self._perform, effect, ctx
                )
            )
            return

        if not isinstance(effect, CallModel):
            raise TypeError(f"A node yielded something that is not an effect: {effect!r}")

        if not _streams(self.llm):
            # BaseLLM.astream's default just wraps chat(), so calling it here
            # would block the loop while pretending to stream. Be honest and
            # put the blocking call in a thread.
            produced.append(
                await run_in_thread(self._perform, effect, ctx)
            )
            return

        # Provider validation may read storage; keep it off the loop (BUGS.md #99).
        await run_in_thread(self._validate_model_context, ctx, effect.messages)
        messages = _wire_messages(effect.messages)
        control = ctx.state.get("__execution_control__")
        if control is not None:
            control.check()
        bounded_stream = getattr(self.llm, "astream_with_budget", None)
        with self._model_budget(ctx), use_execution_control(control):
            pending_call = reserve_model_call(self.llm, messages, effect.tools,
                allow_output_shrink=callable(bounded_stream))
        content = ""
        tool_calls: List[ToolCall] = []
        stream = (bounded_stream(messages, tools=effect.tools, max_output_tokens=pending_call.output_tokens)
                  if bounded_stream is not None else self.llm.astream(messages, tools=effect.tools))
        measured_usage = None
        finish_reason = None
        model_started = False
        try:
            if control is not None:
                control.check()
            # SQLite steering writes can wait on a lock. Mark before starting
            # the reservation so cancellation can still release it (BUGS.md #99).
            await run_in_thread(self._mark_steer_submitted, ctx)
            model_started = True
            while True:
                try:
                    # Keep the request's accounting context inside anext;
                    # caller code consuming a UI event may start another run.
                    with pending_call.iteration_scope(), use_execution_control(control):
                        if control is not None:
                            control.check()
                        chunk = await self._next_stream_chunk(stream, control)
                except StopAsyncIteration:
                    break
                if chunk.get("type") == "usage":
                    measured_usage = Usage(**chunk["data"])
                for event in self._drain_steer_events(ctx):
                    yield event
                if control is not None:
                    control.check()
                if chunk.get("type") == "text":
                    content += chunk["data"]
                    yield RunEvent(TEXT, {"step": effect.step_index, "token": chunk["data"]})
                elif chunk.get("type") == "finish":
                    finish_reason = chunk["data"].get("reason")
                elif chunk.get("type") == "tool_call":
                    data = chunk["data"]
                    tool_calls.append(ToolCall(
                        id=data.get("id", ""), name=data.get("name", ""), arguments=data.get("arguments"),
                    ))
            usage = measured_usage or Usage(
                prompt_tokens=pending_call.prompt_tokens,
                completion_tokens=estimate_tokens(content + json.dumps([vars(call) for call in tool_calls])),
                estimated=True,
            )
            pending_call.settle(usage)
            response = LLMResponse(
                content=content, tool_calls=tool_calls, usage=usage,
                finish_reason=finish_reason,
            )
            if control is not None:
                try:
                    control.check()
                except (DeadlineExceeded, ExecutionCancelled) as signal:
                    signal.response = response
                    raise
            produced.append(response)
        except BaseException as exc:
            if pending_call.active:
                if not model_started or getattr(exc, "dispatched", True) is False:
                    pending_call.release(dispatched=False)
                elif measured_usage is not None:
                    pending_call.settle(measured_usage)
                else:
                    pending_call.mark_unknown()
            raise
        finally:
            try:
                await asyncio.wait_for(stream.aclose(), timeout=0.25)
            finally:
                ctx.tokens_used = ctx.token_budget.snapshot()["spent_tokens"]

    @staticmethod
    async def _next_stream_chunk(stream: Any, control: Optional[ExecutionControl]) -> Any:
        if control is None:
            return await anext(stream)
        pending = asyncio.ensure_future(anext(stream))
        try:
            while True:
                control.check()
                done, _ = await asyncio.wait((pending,), timeout=min(0.02, control.remaining()))
                if done:
                    # Deliver a received usage block to accounting before
                    # checking cancellation; text is gated by the caller.
                    return pending.result()
        finally:
            if not pending.done():
                pending.cancel()
                # Async transports, like synchronous timeout-aware clients,
                # must cooperate with cancellation. Never leave an unowned
                # anext running while closing its generator.
                try:
                    await pending
                except (asyncio.CancelledError, StopAsyncIteration):
                    pass

    # -- run scaffolding ----------------------------------------------------
    def _prepare_context(
        self, task: str, resume_from: Optional[Dict[str, Any]],
        execution_control: Optional[ExecutionControl] = None,
    ) -> ExecutionContext:
        handoff_messages = None
        if resume_from is not None:
            ctx = ExecutionContext.restore(copy.deepcopy(resume_from))
            ctx.resume_attempt = True
            ctx.steering = get_steering()
            ctx.original_task = ctx.original_task or task
            self._restore_pending_tools(ctx)
            ctx.token_budget = TokenBudget(max(1, ctx.max_tokens), output_reserve_tokens=self.output_reserve_tokens,
                                           initial_tokens=ctx.tokens_used)
            self._attach_control(ctx, execution_control)
            if ctx.state.pop("__direct_handoff__", False):
                handoff_messages = [message for message in ctx.messages if message.get("role") != "system"]
                ctx.messages = []
                ctx.state.pop("__preparation_error__", None)
            else:
                self._restore_providers(ctx)
                return ctx
        else:
            ctx = ExecutionContext(max_steps=self.max_steps, max_tokens=self.max_tokens,
                                   original_task=task, steering=get_steering())
            ctx.token_budget = TokenBudget(max(1, ctx.max_tokens), output_reserve_tokens=self.output_reserve_tokens)
            self._attach_control(ctx, execution_control)
        ctx.add_message("system", self.system_prompt)
        self._prepare_providers(task, ctx, execution_control)
        if handoff_messages is not None:
            ctx.messages.extend(handoff_messages)
        else:
            ctx.add_message("user", task, _protected_context=True)
        return ctx

    def _restore_providers(self, ctx: ExecutionContext) -> None:
        try:
            required = ctx.state.get("__context_provider_keys__", [])
            available = {getattr(provider, "state_key", None): provider
                         for provider in self.context_providers}
            if not isinstance(required, list) or not all(isinstance(key, str) for key in required):
                raise ContextIntegrityError("Checkpoint context provider manifest is malformed.")
            if len(required) != len(set(required)):
                raise ContextIntegrityError("Checkpoint context provider manifest contains duplicates.")
            for message in ctx.messages:
                if "_context_key" in message:
                    owner = message.get("_context_provider")
                    if not isinstance(owner, str) or owner not in required:
                        raise ContextIntegrityError("Checkpoint context lost its required provider manifest.")
            for key in available:
                if key is not None and key in ctx.state and key not in required:
                    raise ContextIntegrityError("Checkpoint run context is absent from its provider manifest.")
            for key in required:
                provider = available.get(key)
                restore = getattr(provider, "restore_run", None)
                if restore is None or key not in ctx.state:
                    raise ContextIntegrityError("Checkpoint requires an unavailable context provider: " + key)
                restore(ctx)
        except (ContextIntegrityError, BudgetExceeded) as exc:
            ctx.state["__preparation_error__"] = {
                "reason": "context_integrity" if isinstance(exc, ContextIntegrityError) else "budget",
                "message": str(exc),
            }

    def _prepare_providers(
        self, task: str, ctx: ExecutionContext, execution_control: Optional[ExecutionControl],
    ) -> None:
        try:
            with self._model_budget(ctx), use_execution_control(execution_control), capture_run_retrievals(ctx, self.agent_name):
                if execution_control is not None:
                    execution_control.check()
                for provider in self.context_providers:
                    prepare_run = getattr(provider, "prepare_run", None)
                    if prepare_run is not None:
                        key = getattr(provider, "state_key", None)
                        if not isinstance(key, str) or not key or key in ctx.state:
                            raise ContextIntegrityError("Run context providers require unique state keys.")
                        prepared = list(prepare_run(task, ctx))
                        if key not in ctx.state:
                            raise ContextIntegrityError("Run context provider did not initialize its state.")
                        ctx.state.setdefault("__context_provider_keys__", []).append(key)
                    else:
                        prepared = list(provider.prepare(task))
                    if execution_control is not None:
                        execution_control.check()
                    validate = getattr(provider, "validate_prepared", None)
                    if validate is not None:
                        validate(task, prepared)
                    for message in prepared:
                        role = str(message.get("role", "system"))
                        content = str(message.get("content", ""))
                        if content:
                            metadata = {key: message[key] for key in ("_protected_context", "_context_key", "_context_provider")
                                        if key in message}
                            ctx.add_message(role, content, **metadata)
        except (DeadlineExceeded, ExecutionCancelled) as exc:
            ctx.state["__preparation_error__"] = {
                "reason": "timed_out" if isinstance(exc, DeadlineExceeded) else "cancelled",
                "message": str(exc),
            }
        except (ContextIntegrityError, BudgetExceeded) as exc:
            ctx.state["__preparation_error__"] = {
                "reason": "context_integrity" if isinstance(exc, ContextIntegrityError) else "budget",
                "message": str(exc),
            }

    @staticmethod
    def _restore_pending_tools(ctx: ExecutionContext) -> None:
        """Recover the unfinished batch in checkpoints written before cursors.

        The old loop already wrote the assistant's entire batch and each
        completed observation. Only its trailing unanswered calls need to
        run again; a recorded result must never be replayed for its effect.
        """
        if PENDING_TOOLS_STATE_KEY in ctx.state:
            return
        index = len(ctx.messages) - 1
        while index >= 0 and ctx.messages[index].get("role") == "tool":
            index -= 1
        if index < 0:
            return
        message = ctx.messages[index]
        if message.get("role") != "assistant" or not message.get("tool_calls"):
            return
        calls = [
            {
                "id": item["id"],
                "name": item["function"]["name"],
                "arguments": parse_tool_arguments(item["function"]["arguments"]),
            }
            for item in message["tool_calls"]
        ]
        observations = {
            item["tool_call_id"]: item.get("content")
            for item in ctx.messages[index + 1 :]
        }
        cursor = 0
        while cursor < len(calls) and calls[cursor]["id"] in observations:
            cursor += 1
        if cursor == len(calls):
            return
        if any(call["id"] in observations for call in calls[cursor:]):
            raise ValueError("Checkpoint tool observations are not a completed prefix.")
        step = ctx.current_step
        if step is None:
            raise ValueError("Checkpoint has unfinished tool calls without a step.")
        # Old suspended steps sometimes contain only an action placeholder,
        # which Step.from_dict upgrades into a result with no observation.
        # Rebuild from actual tool replies so that placeholder is not counted.
        step.tool_calls = []
        step.action = None
        step.observation = None
        for call in calls[:cursor]:
            observation = observations[call["id"]]
            step.record_tool_call(
                **call, observation=observation,
                ok=not is_failure_observation(observation),
            )
        ctx.state[PENDING_TOOLS_STATE_KEY] = {
            "node": "act",
            "step_index": step.index,
            "tool_calls": calls,
            "next_call": cursor,
            "assistant_recorded": True,
        }

    def _initial_state(
        self, ctx: ExecutionContext, cancellation_event: Optional[threading.Event]
    ) -> Dict[str, Any]:
        control = ctx.state.get("__execution_control__")
        if control is not None:
            if cancellation_event is not None and cancellation_event is not control.cancel_event:
                raise ValueError("execution_control and cancellation_event must share one cancellation event.")
            cancellation_event = control.cancel_event
        ctx.state[TOOL_CANCELLATION_EVENT_KEY] = cancellation_event
        return {
            "ctx": ctx,
            "loop": self,
            "__cancellation_event__": cancellation_event,
        }

    @staticmethod
    def _attach_control(ctx: ExecutionContext, control: Optional[ExecutionControl]) -> None:
        # Monotonic timestamps are process-local runtime state, not a resume policy.
        ctx.state.pop(TOOL_DEADLINE_KEY, None)
        ctx.state["__execution_control__"] = control
        if control is not None:
            if control.deadline is not None:
                ctx.state[TOOL_DEADLINE_KEY] = control.deadline
            ctx.state[TOOL_CANCELLATION_EVENT_KEY] = control.cancel_event

    @staticmethod
    def _stop_for_control(
        state: Dict[str, Any], ctx: ExecutionContext,
        signal: Exception,
    ) -> Dict[str, Any]:
        reason = "timed_out" if isinstance(signal, DeadlineExceeded) else "cancelled"
        response = getattr(signal, "response", None)
        if ctx.current_step is not None:
            ctx.current_step.error = str(signal)
            if response is not None:
                ctx.current_step.thought = response.content or ""
        # The budget adapter already settled known usage before raising.
        ctx.tokens_used = ctx.token_budget.snapshot()["spent_tokens"]
        state.update(__next__="finish", __answer__=None, __stop_reason__=reason)
        return state

    def _assemble(
        self, task: str, state: Dict[str, Any], ctx: ExecutionContext
    ) -> AgentResult:
        answer: Optional[str] = state.get("__answer__")
        stop_reason: str = state.get("__stop_reason__", "finished")

        control = ctx.state.get("__execution_control__")
        if control is not None and stop_reason not in ("cancelled", "timed_out"):
            try:
                control.check()
            except (DeadlineExceeded, ExecutionCancelled) as signal:
                self._stop_for_control(state, ctx, signal)
                stop_reason = state["__stop_reason__"]
                answer = None

        if answer is None:
            answer = self._force_finish(ctx)
            if stop_reason == "finished":
                stop_reason = "no_answer"

        suspended = stop_reason == SUSPENDED_STOP_REASON
        handoff = bool(state.get("__handoff__"))
        retryable_preparation = ctx.resume_attempt and bool(ctx.state.get("__preparation_error__"))
        if ctx.steering is not None and not suspended and not handoff and not retryable_preparation:
            ctx.steering.store.close(ctx.steering.request_run_id, stop_reason)
        result = AgentResult(
            answer=answer,
            success=stop_reason in ("finished",),
            steps=len(ctx.steps),
            tokens=ctx.tokens_used,
            stop_reason=stop_reason,
            trajectory=ctx.trajectory(),
            checkpoint=ctx.checkpoint() if suspended or handoff else None,
            pending_job_ids=list(state.get("__pending_job_ids__", [])),
            token_budget=ctx.token_budget.snapshot(),
            preparation_failed=bool(ctx.state.get("__preparation_error__")),
            rag_results=retrieval_records(ctx),
            rag_trace_truncated=retrieval_trace_truncated(ctx),
        )
        if not suspended and not handoff and stop_reason not in ("cancelled", "timed_out"):
            # A suspended run has not completed, so it has nothing to offer
            # durable memory yet -- writing now would record a half-finished
            # conclusion as a fact.
            with use_execution_control(control):
                self._record_memory_event(task, result, ctx)
        return result

    def _max_transitions(self) -> int:
        """The graph's safety net -- deliberately far above any real budget.

        ``StateGraph``'s own default is 200, which is a fine number for
        "this graph cannot terminate" and a bad one for this graph: a step
        costs two transitions (think, act) and three when a tool failure
        forces a reflection turn, so 200 fires at roughly 66 steps. The
        shipped ``leader.max_steps`` is **100**, so a long run hit the graph
        cap first and reported ``max_transitions (200)`` -- a number about
        the engine, not about the run -- instead of its real stop reason.
        See BUGS.md #23.

        Computed per run rather than at construction because ``max_steps``
        is writable (see ``ReActAgent``'s delegating properties).
        ``ExecutionContext.over_budget()`` remains the authoritative guard;
        this only catches a graph that cannot terminate at all.
        """

        return max(200, self.max_steps * 4 + 20)

    def _log_started(self, task: str) -> None:
        log_event(
            logger,
            logging.INFO,
            "agent.run.started",
            task_chars=len(task),
            max_steps=self.max_steps,
            max_tokens=self.max_tokens,
            tool_count=len(self.tools),
        )

    def _log_completed(self, result: AgentResult, started: float) -> None:
        log_event(
            logger,
            logging.INFO,
            "agent.run.completed",
            success=result.success,
            stop_reason=result.stop_reason,
            steps=result.steps,
            tokens=result.tokens,
            answer_chars=len(result.answer),
            elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
        )

    @staticmethod
    def _completion_payload(result: AgentResult) -> Dict[str, Any]:
        return {
            "answer": result.answer,
            "success": result.success,
            "stop_reason": result.stop_reason,
            "steps": result.steps,
            "tokens": result.tokens,
            "pending_job_ids": list(result.pending_job_ids),
        }

    def _record_memory_event(
        self,
        task: str,
        result: AgentResult,
        ctx: ExecutionContext,
    ) -> None:
        """Offer a completed run to policy-controlled memory without risking the run."""

        if self.memory_manager is None:
            return
        try:
            stored = self.memory_manager.on_run_completed(
                RunCompletedEvent(
                    run_id=ctx.run_id,
                    task=task,
                    answer=result.answer,
                    success=result.success,
                    stop_reason=result.stop_reason,
                    messages=list(ctx.messages),
                    trajectory=result.trajectory,
                    namespace=self.memory_namespace,
                    subject_id=self.memory_subject_id,
                )
            )
            log_event(
                logger,
                logging.INFO,
                "memory.run.processed",
                candidate_stored_count=len(stored),
            )
        except Exception:
            # Durable memory is best-effort here. Critical business writes should
            # use an application outbox rather than making answer delivery depend
            # on an embedding service or vector index.
            log_event(
                logger,
                logging.WARNING,
                "memory.run.failed",
                exc_info=True,
            )

    # -- graph nodes --------------------------------------------------------
    # Both nodes are generators. Everything they do is pure except the one
    # call in the middle, which they ``yield`` as an effect and get the
    # result of back (see :mod:`.events`). That is what lets a blocking
    # driver and an awaiting driver share one node body: a ``def`` cannot
    # ``await``, but it can ``yield``. They also ``yield`` RunEvents, which
    # the driver forwards without sending anything back.
    def _think_node(self, state: Dict[str, Any]) -> Iterator[Any]:
        """Graph node: one LLM call with memory management and compression."""
        ctx: ExecutionContext = state["ctx"]

        preparation_error = ctx.state.get("__preparation_error__")
        if preparation_error:
            state.update(__next__="finish", __answer__="Stopped before executing actions: " + preparation_error["message"],
                         __stop_reason__=preparation_error["reason"])
            return state

        cancellation_event = state.get("__cancellation_event__")
        if cancellation_event is not None and cancellation_event.is_set():
            state["__next__"] = "finish"
            state["__answer__"] = None
            state["__stop_reason__"] = "cancelled"
            return state

        if PENDING_TOOLS_STATE_KEY in ctx.state:
            # Finish the existing step before considering another model call
            # or its budget. Re-polling the suspended wait is safe; completed
            # tools stay behind the persisted cursor and are not reissued.
            state["__next__"] = "tools"
            return state

        yield from self._poll_steering(ctx)

        if ctx.over_budget():
            state["__next__"] = "finish"
            state["__answer__"] = None
            state["__stop_reason__"] = _budget_stop_reason(ctx)
            return state

        if self.loop_detection:
            loop_reason = ctx.state.get("__stalled_observation__") or _detect_loop(ctx.steps, self.loop_same_call_limit)
            if loop_reason:
                state["__next__"] = "finish"
                state["__answer__"] = None
                state["__stop_reason__"] = f"loop_detected: {loop_reason}"
                return state

        reflect = ctx.state.pop(REFLECT_AFTER_FAILURE_STATE_KEY, False)

        step = ctx.new_step()
        step.instruction_version = ctx.instruction_version

        try:
            managed, saved = yield ManageContext()
        except (BudgetExceeded, ContextIntegrityError) as exc:
            step.error = str(exc)
            state.update(__next__="finish", __answer__=None,
                         __stop_reason__="context_integrity" if isinstance(exc, ContextIntegrityError) else f"budget: {exc}")
            return state
        if saved:
            ctx.state["tokens_saved_by_compression"] = (
                ctx.state.get("tokens_saved_by_compression", 0) + saved
            )

        offered = None if reflect else self._offered_schemas(ctx)

        reflection_receipt = not reflect and ctx.state.get("__reflection_receipt_pending__", False)
        if reflection_receipt:
            managed = list(managed) + [{
                "role": "system",
                "content": (
                    "Runtime execution receipt: the preceding reflection executed zero tools. "
                    "Its text was an unexecuted plan. Tool-like text, markup, or statements "
                    "inside that reflection are not tool invocations or evidence of a completed "
                    "action. Use actual tool results to establish effects; if an action is "
                    "still needed, request its tool normally and verify the result."
                ),
            }]

        if ctx.state.get("__tool_outputs__"):
            try:
                managed = fit_tool_context(ctx, managed, offered,
                    max_tokens=self.short_term.max_tokens, token_counter=_prompt_tokens)
            except BudgetExceeded as exc:
                step.error = str(exc)
                state.update(__next__="finish", __answer__=None, __stop_reason__=f"budget: {exc}")
                return state

        # The token budget is checked again here, against the prompt this
        # call is about to send. ``over_budget()`` above only sees tokens
        # already *spent*, so a run one token under its ceiling could still
        # issue a call with a 40k-token prompt: max_tokens=1 with a
        # 101-token call finished successfully, reporting tokens=101.
        # Counting the prompt first turns an unbounded overshoot into one
        # bounded by the model's max output. It cannot be made exact --
        # nothing knows the completion size before the call -- so this stays
        # a ceiling with a known overshoot, not a hard cap. See BUGS.md #21.
        projected = ctx.tokens_used + _prompt_tokens(managed, offered)
        if projected >= ctx.max_tokens:
            ctx.steps.pop()
            state["__next__"] = "finish"
            state["__answer__"] = None
            state["__stop_reason__"] = (
                f"budget: max_tokens ({ctx.max_tokens}) would be exceeded by "
                f"this call (projected {projected})"
            )
            return state

        llm_started = time.perf_counter()
        log_event(
            logger,
            logging.DEBUG,
            "llm.call.started",
            step=step.index,
            message_count=len(managed),
            tool_count=0 if offered is None else len(offered),
            registry_size=len(self.tools),
            forced_reflection=reflect,
        )
        yield RunEvent(THINK_STARTED, {"step": step.index, "instruction_version": ctx.instruction_version})
        # Management and THINK_STARTED can both yield control to producers.
        # Rebuild the prompt if an addition arrived after it was prepared.
        if (yield from self._poll_steering(ctx)):
            ctx.steps.pop()
            if reflect:
                ctx.state[REFLECT_AFTER_FAILURE_STATE_KEY] = True
            state["__next__"] = "think"
            return state
        if reflection_receipt:
            ctx.state.pop("__reflection_receipt_pending__", None)
        try:
            response = yield CallModel(managed, offered, step.index)
        except (DeadlineExceeded, ExecutionCancelled):
            raise
        except ContextIntegrityError as exc:
            step.error = str(exc)
            state.update(__next__="finish", __answer__=None, __stop_reason__="context_integrity")
            return state
        except BudgetExceeded as exc:
            step.error = str(exc)
            state.update(__next__="finish", __answer__=None, __stop_reason__=f"budget: {exc}")
            return state
        except TransientLLMError as exc:
            # The provider was unreachable/overloaded and
            # agent.retry.call_with_retry already spent its attempt budget.
            # Ending the run here rather than re-raising keeps the work done
            # so far -- the trajectory, the tool observations already
            # collected, the token accounting -- which an exception
            # propagating out of run() would discard entirely. The caller
            # still sees failure via stop_reason; it just also gets the
            # partial result. A PermanentLLMError deliberately keeps
            # propagating: a request the provider rejects outright is a bug
            # to fix (see BUGS.md #1), not a condition to degrade around.
            log_event(
                logger,
                logging.ERROR,
                "llm.call.unavailable",
                step=step.index,
                elapsed_ms=round((time.perf_counter() - llm_started) * 1000, 2),
                exc_info=True,
            )
            step.error = str(exc)
            yield RunEvent(
                ERROR,
                {
                    "step": step.index,
                    "type": "llm_unavailable",
                    "message": str(exc),
                },
            )
            state["__next__"] = "finish"
            state["__answer__"] = None
            state["__stop_reason__"] = "llm_unavailable"
            return state
        except Exception:
            log_event(
                logger,
                logging.ERROR,
                "llm.call.failed",
                step=step.index,
                elapsed_ms=round((time.perf_counter() - llm_started) * 1000, 2),
                exc_info=True,
            )
            raise
        log_event(
            logger,
            logging.INFO,
            "llm.call.completed",
            step=step.index,
            wants_tool=response.wants_tool,
            tool_call_count=len(response.tool_calls),
            finish_reason=response.finish_reason,
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            total_tokens=response.usage.total_tokens,
            estimated_usage=response.usage.estimated,
            elapsed_ms=round((time.perf_counter() - llm_started) * 1000, 2),
        )
        # Main calls and context summaries already settle into the run ledger.
        step.thought = response.content or ""
        step.proposed_tool_calls = [
            {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
            for tc in response.tool_calls
        ]
        yield RunEvent(
            THINK_COMPLETED,
            {
                "step": step.index,
                "thought": response.content or "",
                "finish_reason": response.finish_reason,
                "tool_calls": [
                    {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                    for tc in response.tool_calls
                ],
                "tokens": response.usage.total_tokens,
                "estimated_usage": response.usage.estimated,
                "instruction_version": step.instruction_version,
            },
        )

        if response.finish_reason not in (None, "stop", "tool_calls") or (
            response.finish_reason == "tool_calls" and not response.tool_calls
        ):
            reason = {
                "length": "llm_output_truncated",
                "content_filter": "llm_content_filtered",
            }.get(response.finish_reason, "llm_incomplete_response")
            message = (
                "Model output reached its token limit before completing. No tools from "
                "this response were executed. Increase models.react.max_output_tokens "
                "(or the relevant model tier limit) and check the remaining run budget."
                if reason == "llm_output_truncated" else
                "The model response did not complete normally. No tools from this response were executed."
            )
            step.thought = response.content or ""
            step.error = message
            yield RunEvent(ERROR, {"step": step.index, "type": reason, "message": message})
            state.update(__next__="finish", __answer__=None, __stop_reason__=reason)
            return state

        if (yield from self._poll_steering(ctx)):
            if reflect:
                ctx.state[REFLECT_AFTER_FAILURE_STATE_KEY] = True
            yield from self._supersede_answer(state, ctx, step)
            return state

        if reflect:
            # No tools were offered, so this response can only be text --
            # never a final answer and never a tool call, regardless of what
            # response.wants_tool/content look like. Record it as a plain
            # reasoning step and go straight back to a normal think step
            # (tools available again) rather than finishing the run.
            content = response.content or ""
            if not content.strip():
                content = "(no reasoning provided)"
            step.thought = content
            step.observation = "reflection"
            ctx.messages = [message for message in ctx.messages if not message.get("_reflection_prompt")]
            preview = "Unexecuted reflection plan (no tools were executed):\n" + content
            if len(preview) > 1024:
                suffix = "\n[Truncated; full reflection remains in the execution trace.]"
                preview = preview[:1024 - len(suffix)] + suffix
            ctx.add_message("assistant", preview)
            ctx.state["__reflection_receipt_pending__"] = True
            yield RunEvent(REFLECTION, {"step": step.index, "text": content})
            state["__next__"] = "think"
            return state

        if response.wants_tool:
            step.thought = response.content or "(calling tool)"
            ctx.state[PENDING_TOOLS_STATE_KEY] = {
                "node": "act",
                "step_index": step.index,
                "tool_calls": [
                    {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                    for tc in response.tool_calls
                ],
                "next_call": 0,
                "assistant_recorded": False,
            }
            state["__next__"] = "tools"
        else:
            answer = (response.content or "").strip()
            step.thought = answer
            pagination_feedback = (
                self.progress_policy.completion_feedback(ctx)
                if self.progress_policy is not None else None
            )
            if pagination_feedback is not None:
                step.observation = pagination_feedback
                ctx.add_message("assistant", answer)
                ctx.add_message("user", pagination_feedback)
                ctx.state["__pagination_completion_rejections__"] = (
                    ctx.state.get("__pagination_completion_rejections__", 0) + 1
                )
                state["__next__"] = "think"
                return state
            handoff = self.answer_requires_handoff is not None and self.answer_requires_handoff(answer)
            if handoff:
                ctx.state["__direct_handoff__"] = True
                state["__handoff__"] = True
            elif not (yield CommitAnswer()):
                yield from self._poll_steering(ctx)
                yield from self._supersede_answer(state, ctx, step)
                return state
            step.observation = "final_answer"
            ctx.add_message("assistant", answer)
            state["__answer__"] = answer
            state["__next__"] = "finish"

        return state

    def _act_node(self, state: Dict[str, Any]) -> Iterator[Any]:
        """Graph node: dispatch tool calls and record observations."""
        ctx: ExecutionContext = state["ctx"]

        pending = ctx.state.get(PENDING_TOOLS_STATE_KEY)
        if pending is None:
            state["__next__"] = "think"
            return state

        tool_calls = [ToolCall(**call) for call in pending["tool_calls"]]
        step = ctx.steps[pending["step_index"]]

        if not pending["assistant_recorded"]:
            if (yield from self._poll_steering(ctx)):
                ctx.state.pop(PENDING_TOOLS_STATE_KEY)
                yield from self._supersede_answer(state, ctx, step)
                return state
            thought_preview = step.thought
            if len(thought_preview) > 1024:
                thought_preview = thought_preview[:1024] + "\n[Intermediate reasoning shortened; the full text remains in the execution trace.]"
            ctx.add_message(
                "assistant",
                thought_preview,
                tool_calls=[
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in tool_calls
                ],
            )
            pending["assistant_recorded"] = True

        cancellation_event = state.get("__cancellation_event__")
        failed = [call["name"] for call in step.tool_calls if not call["ok"]]
        for call_index in range(pending["next_call"], len(tool_calls)):
            tc = tool_calls[call_index]
            # Checked here as well as at the top of _think_node: a run
            # cancelled while a long tool call is in flight would otherwise
            # go on to dispatch every *remaining* call in the same step
            # before the loop next looked at the event.
            if cancellation_event is not None and cancellation_event.is_set():
                state["__next__"] = "finish"
                state["__answer__"] = None
                state["__stop_reason__"] = "cancelled"
                return state
            yield RunEvent(
                TOOL_STARTED,
                {
                    "step": step.index,
                    "id": tc.id,
                    "name": tc.name,
                    "arguments": tc.arguments,
                },
            )
            try:
                observation = yield CallTool(tc.name, tc.arguments)
            except JobCancelled:
                state.update(__next__="finish", __answer__=None, __stop_reason__="cancelled")
                return state
            except SuspendRun as signal:
                # Not a failure: the run is waiting on work that is
                # deliberately not on this call stack. Record what has been
                # observed so far and hand the caller a resumable
                # checkpoint -- see agent/jobs/.
                if step.action is None:
                    step.action = {"name": tc.name, "arguments": tc.arguments}
                log_event(
                    logger,
                    logging.INFO,
                    "agent.run.suspended",
                    pending_job_ids=signal.job_ids,
                    step=step.index,
                )
                state["__pending_job_ids__"] = signal.job_ids
                state["__answer__"] = None
                state["__stop_reason__"] = SUSPENDED_STOP_REASON
                state["__next__"] = "finish"
                yield RunEvent(
                    SUSPENDED,
                    {"step": step.index, "pending_job_ids": list(signal.job_ids)},
                )
                return state
            except FatalToolError as exc:
                message = str(exc)
                step.record_tool_call(
                    id=tc.id,
                    name=tc.name,
                    arguments=tc.arguments,
                    observation=None,
                    ok=False,
                )
                step.error = message
                step.observation = None
                state["__answer__"] = f"Fatal tool error: {message}"
                state["__stop_reason__"] = "tool_timeout" if ctx.state.get("__tool_timed_out__") else "fatal_tool_error"
                state["__next__"] = "finish"
                yield RunEvent(
                    ERROR,
                    {
                        "step": step.index,
                        "type": "fatal_tool_error",
                        "message": message,
                    },
                )
                return state
            if self.output_guard is not None:
                scan = self.output_guard.scan(observation)
                if scan.suspicious:
                    observation = scan.sanitized
                    ctx.state["injection_flags"] = (
                        ctx.state.get("injection_flags", 0) + len(scan.matches)
                    )
            if self.progress_policy is not None:
                self.progress_policy.observe(ctx, tc.name, tc.arguments, observation)
            raw_observation = observation
            observation = bounded_observation(ctx, observation,
                max_chars=min(self.max_tool_output_chars, max(256, self.short_term.max_tokens * 2)))
            ok = not (is_failure_observation(raw_observation) or is_failure_observation(observation))
            if not ok:
                failed.append(tc.name)
            # Recorded per call, not per step: a turn that issues several
            # calls used to collapse into the first one's name plus every
            # observation concatenated. See Step's docstring and BUGS.md #16.
            step.record_tool_call(
                id=tc.id,
                name=tc.name,
                arguments=tc.arguments,
                observation=raw_observation,
                ok=ok,
            )
            ctx.add_message("tool", observation, tool_call_id=tc.id, name=tc.name)
            pending["next_call"] = call_index + 1
            yield RunEvent(
                TOOL_COMPLETED,
                {
                    "step": step.index,
                    "id": tc.id,
                    "name": tc.name,
                    "observation": raw_observation,
                    "ok": ok,
                },
            )

        ctx.state.pop(PENDING_TOOLS_STATE_KEY)
        if failed:
            # Force the *next* think call to run with no tools offered (see
            # REFLECT_AFTER_FAILURE_STATE_KEY) instead of letting the model
            # go straight from a failed call to another tool call.
            ctx.add_message("user", self._reflection_prompt(ctx), _reflection_prompt=True)
            ctx.state[REFLECT_AFTER_FAILURE_STATE_KEY] = True
            log_event(
                logger,
                logging.INFO,
                "reflection.forced",
                tool_name=failed[0],
                failed_tools=failed,
            )

        state["__next__"] = "think"
        return state

    # -- helpers ------------------------------------------------------------
    def _poll_steering(self, ctx: ExecutionContext) -> Iterator[Any]:
        if ctx.steering is None:
            return False
        items = yield ReadSteering()
        for item in items:
            ctx.add_message("user", item["text"], _protected_context=True,
                            _steer_sequence=item["sequence"], _submission_id=item["submission_id"])
            ctx.steer_cursor = item["sequence"]
            ctx.instruction_version = item["sequence"]
        if items:
            yield RunEvent(STEER_APPLIED, {"items": items, "instruction_version": ctx.instruction_version,
                                          "request_run_id": ctx.steering.request_run_id})
        return bool(items)

    def _supersede_answer(
        self, state: Dict[str, Any], ctx: ExecutionContext, step: Step,
    ) -> Iterator[Any]:
        # Preserve the full reply in the trajectory, without putting unexecuted
        # tool_calls into the transcript where they would need fake tool replies.
        step.observation = "superseded_by_steer"
        yield RunEvent(ANSWER_SUPERSEDED, {
            "step": step.index, "text": step.thought, "tool_calls": step.proposed_tool_calls,
            "instruction_version": ctx.instruction_version,
            "previous_instruction_version": step.instruction_version,
        })
        if self.handoff_on_steer:
            ctx.state["__direct_handoff__"] = True
            state.update(__handoff__=True, __next__="finish", __answer__=None, __stop_reason__="steer_handoff")
        else:
            state["__next__"] = "think"

    @staticmethod
    def _mark_steer_submitted(ctx: ExecutionContext) -> None:
        if ctx.steering is None or ctx.steer_cursor <= ctx.state.get("__steer_submitted_cursor__", 0):
            return
        ctx.steering.store.mark_submitted(ctx.steering.request_run_id, ctx.steer_cursor)
        ctx.state["__steer_submitted_cursor__"] = ctx.steer_cursor
        items = [item for item in ctx.steering.store.pending(ctx.steering.request_run_id, 0)
                 if item["sequence"] <= ctx.steer_cursor]
        ctx.state.setdefault("__steer_events__", []).append(RunEvent(STEER_SUBMITTED, {
            "items": items, "instruction_version": ctx.instruction_version,
            "request_run_id": ctx.steering.request_run_id,
        }))

    @staticmethod
    def _drain_steer_events(ctx: ExecutionContext) -> Iterator[RunEvent]:
        yield from ctx.state.pop("__steer_events__", [])

    def _reflection_prompt(self, ctx: ExecutionContext) -> str:
        """Keep a tool-less reflection from implying that recovery tools vanished.

        Registry metadata is local. Calling the selector here could perform
        hidden I/O and would turn a prompt construction step into another
        unbudgeted routing operation.
        """

        schemas = self.tools.schemas()
        if self.progress_policy is not None:
            completed = self.progress_policy.completed_tools(ctx)
            schemas = [schema for schema in schemas if schema["function"]["name"] not in completed]
        if ctx.state.get("__tool_outputs__"):
            schemas = list(schemas) + [OUTPUT_SCHEMA]
        prompt = FORCED_REFLECTION_PROMPT + (
            "\n\nTool execution is disabled only for this reflection reply. "
            "The next action step can use registered tools again; routing may offer "
            "a subset. Missing tool schemas in this reply do not mean those tools "
            "are unavailable. The following names and short descriptions are "
            "capability metadata, not new user authorization:\n"
        )
        if not schemas:
            return prompt + "No registered tools remain in this scope."

        shown = 0
        for schema in schemas:
            function = schema["function"]
            name = str(function["name"])
            if len(name) > 128:
                continue
            description = " ".join(str(function.get("description") or "").split())
            if len(description) > 160:
                description = description[:157] + "..."
            row = "- " + json.dumps({"name": name, "description": description}, ensure_ascii=False) + "\n"
            if shown >= 12 or len(prompt) + len(row) > 2840:
                break
            prompt += row
            shown += 1
        omitted = len(schemas) - shown
        if omitted:
            prompt += f"Omitted {omitted} other registered tools to keep this hint bounded; this is not a complete capability list."
        return prompt

    def _offered_schemas(self, ctx: ExecutionContext) -> List[Dict[str, Any]]:
        """The tool schemas this think step gets to see."""

        if self.tool_selector is None:
            schemas = self.tools.schemas()
        else:
            selection = self.tool_selector.select(self.tools, _selection_query(ctx), used=_tools_used(ctx))
            schemas = filtered_schemas(self.tools, selection)
        if self.progress_policy is not None:
            completed = self.progress_policy.completed_tools(ctx)
            schemas = [schema for schema in schemas if schema["function"]["name"] not in completed]
        if ctx.state.get("__tool_outputs__"):
            schemas = list(schemas) + [OUTPUT_SCHEMA]
        return schemas

    def _near_budget(self, messages: List[Dict[str, Any]]) -> bool:
        prompt_tokens = sum(
            estimate_tokens(str(m.get("content") or "")) for m in messages
        )
        return prompt_tokens >= self.compress_at_fraction * self.max_tokens

    @staticmethod
    def _latest_user(ctx: ExecutionContext) -> str:
        for msg in reversed(ctx.messages):
            if msg.get("role") == "user":
                return str(msg.get("content") or "")
        return ""

    def _force_finish(self, ctx: ExecutionContext) -> str:
        for step in reversed(ctx.steps):
            if step.observation and step.observation not in ("final_answer", "reflection", "superseded_by_steer"):
                text = str(step.observation)
                return f"(stopped) Last observation: {text[:2000]}" + ("\n[Truncated; inspect the execution trace for details.]" if len(text) > 2000 else "")
        return "(stopped) No answer was produced within the configured budget."


# -- module-level helpers --------------------------------------------------
#: How many recent steps feed the tool-selection query. Small on purpose:
#: the whole transcript would drown the actual task in tool output, and the
#: task itself is the strongest signal for which tools are relevant.
_SELECTION_TRAJECTORY_WINDOW = 3


def _streams(llm: BaseLLM) -> bool:
    """Whether this provider actually streams, or just looks like it does.

    ``BaseLLM.astream`` has a default implementation that calls ``chat()``
    and yields the finished reply in one piece. That is the right fallback
    for a caller that only wants one interface, but the async driver has to
    tell the two apart: driving the default would block the event loop for
    the whole call while emitting a single "token" at the end -- the worst
    of both. Providers that genuinely stream override the method.
    """

    return getattr(type(llm), "astream", None) not in (None, BaseLLM.astream)


def _wire_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep trusted local context metadata out of provider wire messages."""
    return [{key: value for key, value in message.items() if not key.startswith("_")} for message in messages]


def _prompt_tokens(
    messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]]
) -> int:
    """Estimated input size of one call: the transcript plus the tool schemas.

    The schemas are not free -- a 56-tool registry is thousands of tokens of
    prompt on every step -- so a budget check that ignores them
    systematically under-counts exactly the runs most at risk of blowing it.
    """

    total = sum(estimate_tokens(str(m.get("content") or "")) for m in messages)
    if tools:
        total += sum(estimate_tokens(json.dumps(schema)) for schema in tools)
    return total


def _selection_query(ctx: ExecutionContext) -> str:
    """Text the tool selector matches against: the task plus recent progress.

    The task alone is not enough for a chain whose later steps need a tool
    the original question never mentions (fetch a page, *then* summarize
    it), so the last few thoughts and observations are appended.
    """

    parts: List[str] = [ctx.effective_requirements()]
    for step in ctx.steps[-_SELECTION_TRAJECTORY_WINDOW:]:
        if step.thought:
            parts.append(step.thought)
        if step.observation and step.observation not in ("final_answer", "reflection", "superseded_by_steer"):
            parts.append(step.observation[:500])
    return "\n".join(part for part in parts if part)


def _tools_used(ctx: ExecutionContext) -> List[str]:
    """Tool names already called in this run; never hidden from later steps.

    Reads every recorded call, not just the step's flattened ``action``:
    the second tool of a parallel turn is exactly the kind the selector
    would otherwise be free to hide from the next step.
    """

    names: List[str] = []
    for step in ctx.steps:
        for call in step.tool_calls:
            name = call.get("name")
            if name and name not in names:
                names.append(str(name))
    return names


def _detect_loop(steps: List[Step], same_call_limit: int = 3) -> Optional[str]:
    """Return a reason if the trajectory is looping, else ``None``.

    Distinct from the budget guardrail: the step/token budget is a hard ceiling
    that stops the run no matter what, while this inspects the *content* of the
    trajectory to decide whether the agent is re-issuing work instead of making
    progress. Two deterministic signals, both read from the recorded steps (no
    extra LLM calls, no dependencies):

    * **repeated call** — the most recent ``(tool, arguments)`` has been issued
      ``same_call_limit`` times in total (this also catches N-cycles);
    * **oscillation** — the last four calls alternate ``A -> B -> A -> B``.

    Arguments are canonicalized (JSON, sorted keys, lowercased) so equivalent
    spellings of a call count as the same call.

    A known blind spot: a loop that *varies* its arguments each time (e.g.
    ``page=1``, ``page=2``, ...) is not caught here; that needs an
    observation-novelty signal, not a call-identity one.
    """

    calls: List[Tuple[str, str]] = []
    for s in steps:
        action = s.action
        if not action:
            continue
        name = action.get("name")
        args = action.get("arguments") or {}
        try:
            canon = json.dumps(args, sort_keys=True).lower()
        except (TypeError, ValueError):
            canon = str(args).lower()
        calls.append((name, canon))

    if not calls:
        return None

    name, canon = calls[-1]
    if sum(1 for c in calls if c == (name, canon)) >= same_call_limit:
        return f"repeated call '{name}' x{same_call_limit}"

    if len(calls) >= 4 and calls[-1] == calls[-3] and calls[-2] == calls[-4]:
        return f"oscillating '{calls[-2][0]}' <-> '{calls[-1][0]}'"

    return None


def _route_by_next(state: Dict[str, Any]) -> str:
    return state.get("__next__", "finish")


def _budget_stop_reason(ctx: ExecutionContext) -> str:
    reason = ctx.budget_reason()
    return f"budget: {reason}" if reason else "budget"
