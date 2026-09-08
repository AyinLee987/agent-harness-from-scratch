"""Compare sequential, single-action, and macro speculation in one executor.

This opt-in research runner shares the harness's LLM, context, tool and budget
contracts. It deliberately requires a forkable environment and does not change
the application's ReAct loop or speculate on arbitrary production tools.
"""

from __future__ import annotations

import copy
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from ..llm import BaseLLM, LLMResponse, ToolCall
from ..state.context import ExecutionContext
from ..token_budget import BudgetExceeded, TokenBudget, budget_scope, budgeted_chat
from .environment import SpeculativeEnvironment
from .mining import MacroLibrary


class ExecutionMode(str, Enum):
    SEQUENTIAL = "sequential"
    SA = "sa"
    SMC = "smc"


def action_dict(call: ToolCall) -> Dict[str, Any]:
    return {"name": call.name, "arguments": copy.deepcopy(call.arguments)}


def append_observation(messages: List[Dict[str, Any]], call: ToolCall, observation: str) -> None:
    import json
    messages.extend([
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": call.id, "type": "function", "function": {
                "name": call.name, "arguments": json.dumps(call.arguments, ensure_ascii=False),
            },
        }]},
        {"role": "tool", "tool_call_id": call.id, "name": call.name, "content": observation},
    ])


@dataclass
class DraftStep:
    call: ToolCall
    observation: str
    before: str
    after: SpeculativeEnvironment
    request_id: str
    tool_seconds: float


@dataclass
class DraftBranch:
    queue: List[DraftStep] = field(default_factory=list)
    stopped: bool = False
    done: bool = False
    condition: threading.Condition = field(default_factory=threading.Condition)


@dataclass
class RunState:
    started: float
    deadline: float
    calls: List[Dict[str, Any]] = field(default_factory=list)
    actions: List[Dict[str, Any]] = field(default_factory=list)
    events: List[Dict[str, Any]] = field(default_factory=list)
    lock: threading.RLock = field(default_factory=threading.RLock)


class SpeculativeRunner:
    def __init__(
        self, actor: BaseLLM, drafter: Optional[BaseLLM] = None, *,
        library: Optional[MacroLibrary] = None, draft_depth: int = 4,
        min_skipped: int = 1, max_steps: int = 20, max_tokens: int = 150_000,
        max_seconds: float = 180.0, max_model_calls: int = 60,
    ) -> None:
        if min(draft_depth, min_skipped, max_steps, max_tokens, max_model_calls) < 1 or max_seconds <= 0:
            raise ValueError("Execution limits must be positive")
        self.actor, self.drafter = actor, drafter
        self.library = library or MacroLibrary()
        self.draft_depth, self.min_skipped = draft_depth, min_skipped
        self.max_steps, self.max_tokens = max_steps, max_tokens
        self.max_seconds, self.max_model_calls = max_seconds, max_model_calls

    def run(
        self, messages: List[Dict[str, Any]], environment: SpeculativeEnvironment, *,
        mode: ExecutionMode = ExecutionMode.SEQUENTIAL, references: str = "",
    ) -> Dict[str, Any]:
        mode = ExecutionMode(mode)
        if mode != ExecutionMode.SEQUENTIAL and self.drafter is None:
            raise ValueError("Speculation requires a drafter")
        started = time.perf_counter()
        state = RunState(started, started + self.max_seconds)
        budget = TokenBudget(self.max_tokens, output_reserve_tokens=256)
        ctx = ExecutionContext(messages=copy.deepcopy(messages), max_steps=self.max_steps,
                               max_tokens=self.max_tokens, token_budget=budget)
        ctx.state["speculation"] = state
        schemas = environment.schemas()
        branches: List[DraftBranch] = []
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="smc-drafter")

        def call_model(llm: BaseLLM, history: List[Dict[str, Any]], role: str) -> Tuple[LLMResponse, str]:
            with state.lock:
                if time.perf_counter() >= state.deadline or len(state.calls) >= self.max_model_calls:
                    raise BudgetExceeded("Model call or wall-time limit reached")
                request_id = f"{ctx.run_id}-{len(state.calls)}"
                entry = {"request_id": request_id, "role": role,
                         "started_seconds": time.perf_counter() - started,
                         "messages": copy.deepcopy(history)}
                state.calls.append(entry)
            call_started = time.perf_counter()
            try:
                with budget_scope(budget):
                    response = budgeted_chat(llm, history, tools=schemas)
                entry.update(prompt_tokens=response.usage.prompt_tokens,
                             completion_tokens=response.usage.completion_tokens,
                             estimated=response.usage.estimated,
                             cached_tokens=getattr(response.usage, "cached_tokens", 0),
                             response={"content": response.content,
                                       "actions": [action_dict(c) for c in response.tool_calls]})
                return response, request_id
            except Exception as exc:
                usage = getattr(exc, "usage", None)
                entry.update(error=type(exc).__name__, usage_unknown=usage is None)
                if usage is not None:
                    entry.update(prompt_tokens=usage.prompt_tokens,
                                 completion_tokens=usage.completion_tokens, estimated=usage.estimated)
                raise
            finally:
                entry["seconds"] = time.perf_counter() - call_started

        def draft_worker(branch: DraftBranch, history: List[Dict[str, Any]], sandbox: SpeculativeEnvironment) -> None:
            if references:
                history[0]["content"] += "\n\nReference trajectories from other tasks (adapt IDs; follow actual observations):\n" + references
            produced = 0
            try:
                while produced < self.max_steps:
                    with branch.condition:
                        branch.condition.wait_for(
                            lambda: branch.stopped or len(branch.queue) < self.draft_depth,
                            timeout=max(0, state.deadline - time.perf_counter()),
                        )
                        if branch.stopped or time.perf_counter() >= state.deadline:
                            return
                    response, request_id = call_model(self.drafter, history, "drafter")
                    if not response.tool_calls:
                        return
                    for call in response.tool_calls:
                        with branch.condition:
                            branch.condition.wait_for(
                                lambda: branch.stopped or len(branch.queue) < self.draft_depth,
                                timeout=max(0, state.deadline - time.perf_counter()),
                            )
                            if branch.stopped or produced >= self.max_steps or time.perf_counter() >= state.deadline:
                                return
                        if not sandbox.can_speculate(call):
                            return
                        before = sandbox.fingerprint()
                        tick = time.perf_counter()
                        observation = sandbox.execute(call)
                        duration = time.perf_counter() - tick
                        if observation.startswith("ERROR"):
                            return
                        step = DraftStep(call, observation, before, sandbox.fork(), request_id, duration)
                        append_observation(history, call, observation)
                        with branch.condition:
                            if branch.stopped:
                                return
                            branch.queue.append(step)
                        produced += 1
            except Exception as exc:
                with state.lock:
                    state.events.append({"event": "draft.failed", "error": type(exc).__name__})
            finally:
                with branch.condition:
                    branch.done = True
                    branch.condition.notify_all()

        def launch() -> DraftBranch:
            branch = DraftBranch()
            branches.append(branch)
            pool.submit(draft_worker, branch, copy.deepcopy(ctx.messages), environment.fork())
            return branch

        def stop(branch: Optional[DraftBranch]) -> None:
            if branch is not None:
                with branch.condition:
                    branch.stopped = True
                    branch.condition.notify_all()

        def commit(call: ToolCall, observation: str, source: str, request_id: str,
                   tool_seconds: float, macro_id: Optional[str] = None) -> None:
            append_observation(ctx.messages, call, observation)
            step = ctx.new_step()
            step.record_tool_call(id=call.id, name=call.name, arguments=call.arguments,
                                  observation=observation, ok=not observation.startswith("ERROR"))
            state.actions.append({**action_dict(call), "observation": observation, "source": source,
                                  "request_id": request_id, "macro_id": macro_id,
                                  "committed_seconds": time.perf_counter() - started,
                                  "tool_seconds": tool_seconds, "state_hash": environment.fingerprint()})

        branch: Optional[DraftBranch] = None
        answer, error = "", None
        answer_seconds = 0.0
        try:
            if mode != ExecutionMode.SEQUENTIAL:
                branch = launch()
            while len(state.actions) < self.max_steps:
                response, actor_request = call_model(self.actor, copy.deepcopy(ctx.messages), "actor")
                if time.perf_counter() >= state.deadline:
                    raise BudgetExceeded("Wall-time limit reached after model response")
                if not response.tool_calls:
                    answer = response.content or ""
                    ctx.add_message("assistant", answer)
                    break
                call = response.tool_calls[0]
                reused = False
                if branch is not None and len(response.tool_calls) == 1:
                    with branch.condition:
                        queue = list(branch.queue)
                        if queue and action_dict(call) == action_dict(queue[0].call):
                            count, macro_id = 1, None
                            if mode == ExecutionMode.SMC:
                                count, macro_id = self.library.select(
                                    state.actions, [action_dict(q.call) for q in queue], self.min_skipped,
                                )
                            count = min(count, self.max_steps - len(state.actions))
                            if count - 1 < self.min_skipped:
                                count, macro_id = 1, None
                            accepted = 0
                            for index, candidate in enumerate(queue[:count]):
                                if not environment.can_speculate(candidate.call):
                                    break
                                if not environment.adopt(candidate.after, candidate.before):
                                    state.events.append({"event": "draft.stale"})
                                    break
                                official = call if index == 0 else candidate.call
                                commit(official, candidate.observation,
                                       "anchor" if index == 0 else "macro", candidate.request_id,
                                       candidate.tool_seconds, macro_id)
                                accepted += 1
                            if accepted:
                                del branch.queue[:accepted]
                                branch.condition.notify_all()
                                reused = True
                                if accepted > 1:
                                    state.events.append({"event": "macro.committed", "macro_id": macro_id,
                                                         "skipped": accepted - 1})
                            if accepted < count:
                                stop(branch)
                                branch = None
                if not reused:
                    stop(branch)
                    branch = None
                    for official in response.tool_calls:
                        if len(state.actions) >= self.max_steps:
                            break
                        tick = time.perf_counter()
                        observation = environment.execute(official)
                        commit(official, observation, "actor", actor_request, time.perf_counter() - tick)
                    if mode != ExecutionMode.SEQUENTIAL:
                        state.events.append({"event": "draft.restarted"})
                if branch is None and mode != ExecutionMode.SEQUENTIAL and len(state.actions) < self.max_steps:
                    branch = launch()
            if not answer:
                error = "No final answer before the step limit"
        except Exception as exc:
            error = type(exc).__name__
        finally:
            answer_seconds = time.perf_counter() - started
            for active in branches:
                stop(active)
            # An in-flight synchronous request cannot be refunded or forgotten.
            # Provider request deadlines bound this drain; both timings are saved.
            pool.shutdown(wait=True, cancel_futures=True)
        elapsed = time.perf_counter() - started
        used_draft = {a["request_id"] for a in state.actions if a["source"] != "actor"}
        usage: Dict[str, Any] = {}
        for role in ("actor", "drafter"):
            calls = [c for c in state.calls if c["role"] == role]
            usage[role] = {"calls": len(calls), "prompt_tokens": sum(c.get("prompt_tokens", 0) for c in calls),
                           "completion_tokens": sum(c.get("completion_tokens", 0) for c in calls),
                           "model_seconds": sum(c["seconds"] for c in calls)}
            usage[role]["total_tokens"] = usage[role]["prompt_tokens"] + usage[role]["completion_tokens"]
        usage["total_tokens"] = sum(usage[r]["total_tokens"] for r in ("actor", "drafter"))
        usage["discarded_draft_tokens"] = sum(c.get("prompt_tokens", 0) + c.get("completion_tokens", 0)
                                               for c in state.calls if c["role"] == "drafter" and c["request_id"] not in used_draft)
        usage["estimated"] = any(c.get("estimated", False) for c in state.calls)
        usage["unknown_calls"] = sum(c.get("usage_unknown", False) for c in state.calls)
        ctx.tokens_used = budget.total_tokens
        return {"run_id": ctx.run_id, "mode": mode.value, "answer": answer, "error": error,
                "wall_seconds": elapsed, "answer_seconds": answer_seconds,
                "drain_seconds": elapsed - answer_seconds, "usage": usage,
                "budget": budget.snapshot(), "actions": state.actions, "calls": state.calls,
                "events": state.events, "messages": ctx.messages,
                "skipped_actor_calls": sum(a["source"] == "macro" for a in state.actions),
                "anchor_hits": sum(a["source"] == "anchor" for a in state.actions)}
