"""Run real model decisions on a virtual tool timeline without sleeping.

This is a research simulator, not the production threaded executor. API calls
are sampled serially in wall time; their measured latencies are placed on two
independent virtual model lanes. Only COMPLETED draft tools may be reused,
matching the existing ready-only speculation policy. No future observation
or sandbox mutation is exposed before its virtual completion event.
"""

from __future__ import annotations

import copy
import heapq
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from agent.llm import BaseLLM, LLMResponse, ToolCall
from agent.speculation import ExecutionMode, MacroLibrary
from agent.speculation.environment import SpeculativeEnvironment
from agent.speculation.runtime import action_dict, append_observation
from agent.token_budget import BudgetExceeded, TokenBudget, budget_scope, budgeted_chat


@dataclass(frozen=True)
class VirtualToolCost:
    seconds: float = 30.0
    tokens: int = 10_000

    def __post_init__(self) -> None:
        if not math.isfinite(self.seconds) or self.seconds < 0:
            raise ValueError("Tool seconds must be finite and nonnegative")
        if isinstance(self.tokens, bool) or not isinstance(self.tokens, int) or self.tokens < 0:
            raise ValueError("Tool tokens must be a nonnegative integer")


@dataclass
class _Step:
    call: ToolCall
    observation: str
    before: str
    after: SpeculativeEnvironment
    ledger: Dict[str, Any]


@dataclass
class _Branch:
    environment: SpeculativeEnvironment
    messages: List[Dict[str, Any]]
    queue: List[_Step] = field(default_factory=list)
    pending: List[ToolCall] = field(default_factory=list)
    request_id: str = ""
    busy: bool = False
    stopped: bool = False
    done: bool = False
    produced: int = 0


class VirtualRunner:
    def __init__(
        self, actor: BaseLLM, drafter: Optional[BaseLLM] = None, *,
        cost: VirtualToolCost = VirtualToolCost(), library: Optional[MacroLibrary] = None,
        draft_depth: int = 4, max_steps: int = 90, max_model_calls: int = 200,
        max_tokens: int = 1_500_000, max_wall_seconds: float = 600,
        model_seconds: Optional[Callable[[str, int, float], float]] = None,
    ) -> None:
        if min(draft_depth, max_steps, max_model_calls, max_tokens) < 1 or not math.isfinite(max_wall_seconds) or max_wall_seconds <= 0:
            raise ValueError("Execution limits must be positive and finite")
        self.actor, self.drafter, self.cost = actor, drafter, cost
        self.library, self.draft_depth = library or MacroLibrary(), draft_depth
        self.max_steps, self.max_model_calls = max_steps, max_model_calls
        self.max_tokens, self.max_wall_seconds = max_tokens, max_wall_seconds
        self.model_seconds = model_seconds  # Deterministic timing injection for offline unit tests only.

    def run(self, messages: List[Dict[str, Any]], environment: SpeculativeEnvironment, *,
            mode: ExecutionMode = ExecutionMode.SEQUENTIAL, references: str = "") -> Dict[str, Any]:
        mode = ExecutionMode(mode)
        if mode != ExecutionMode.SEQUENTIAL and self.drafter is None:
            raise ValueError("Speculation requires a drafter")
        return _Simulation(self, messages, environment, mode, references).run()


class _Simulation:
    """One run owns its event queue, sandbox branches, budgets and ledgers."""

    def __init__(self, config: VirtualRunner, messages: List[Dict[str, Any]], environment: SpeculativeEnvironment,
                 mode: ExecutionMode, references: str) -> None:
        self.config, self.environment, self.mode, self.references = config, environment, mode, references
        self.messages = copy.deepcopy(messages)
        self.started, self.now = time.perf_counter(), 0.0
        self.budget = TokenBudget(config.max_tokens, output_reserve_tokens=512)
        self.events: List[Tuple[float, int, Callable[[], None]]] = []
        self.sequence = 0
        self.branch: Optional[_Branch] = None
        self.actions: List[Dict[str, Any]] = []
        self.calls: List[Dict[str, Any]] = []
        self.model_available = {"actor": 0.0, "drafter": 0.0}
        self.tools: List[Dict[str, Any]] = []
        self.answer, self.error, self.finished = "", None, False

    def _schedule(self, seconds: float, callback: Callable[[], None]) -> None:
        self.sequence += 1
        heapq.heappush(self.events, (self.now + seconds, self.sequence, callback))

    def _model(self, role: str, history: List[Dict[str, Any]], receive: Callable[[LLMResponse, str], None],
               branch: Optional[_Branch] = None) -> None:
        if branch and branch.stopped:
            return
        if self.now < self.model_available[role]:
            self._schedule(self.model_available[role] - self.now,
                           lambda: self._model(role, history, receive, branch))
            return
        if len(self.calls) >= self.config.max_model_calls:
            raise BudgetExceeded("Maximum model calls reached")
        self._check_deadline()
        request_id = f"model-{len(self.calls) + 1}"
        entry: Dict[str, Any] = {"request_id": request_id, "role": role, "virtual_start": self.now,
                                 "messages": copy.deepcopy(history), "wall_start": time.perf_counter() - self.started}
        self.calls.append(entry)
        started = time.perf_counter()
        try:
            with budget_scope(self.budget):
                response = budgeted_chat(self.config.actor if role == "actor" else self.config.drafter,
                                         history, tools=self.environment.schemas())
            entry.update(prompt_tokens=response.usage.prompt_tokens, completion_tokens=response.usage.completion_tokens,
                         cached_tokens=getattr(response.usage, "cached_tokens", 0), estimated=response.usage.estimated,
                         response={"content": response.content, "actions": [action_dict(c) for c in response.tool_calls]})
        except Exception as exc:
            usage = getattr(exc, "usage", None)
            entry.update(error=type(exc).__name__, usage_unknown=usage is None)
            if usage is not None:
                entry.update(prompt_tokens=usage.prompt_tokens, completion_tokens=usage.completion_tokens,
                             estimated=usage.estimated)
            raise
        finally:
            entry["wall_seconds"] = time.perf_counter() - started
        duration = entry["wall_seconds"]
        if self.config.model_seconds is not None:
            duration = self.config.model_seconds(role, sum(c["role"] == role for c in self.calls), duration)
        if not math.isfinite(duration) or duration < 0:
            raise ValueError("Virtual model duration must be finite and nonnegative")
        entry["virtual_end"] = self.now + duration
        self.model_available[role] = entry["virtual_end"]

        def complete() -> None:
            if branch is None or not branch.stopped:
                receive(response, request_id)
        self._schedule(duration, complete)

    def _tool(self, call: ToolCall, environment: SpeculativeEnvironment, role: str, request_id: str,
              receive: Callable[[_Step], None]) -> None:
        before = environment.fingerprint()
        snapshot = environment.fork()
        started = time.perf_counter()
        observation = snapshot.execute(call)
        entry = {"tool_id": f"tool-{len(self.tools) + 1}", "request_id": request_id, "role": role,
                 **action_dict(call), "observation": observation, "virtual_start": self.now,
                 "virtual_end": self.now + self.config.cost.seconds,
                 "simulated_seconds": self.config.cost.seconds, "simulated_tokens": self.config.cost.tokens,
                 "stub_wall_seconds": time.perf_counter() - started, "committed": False}
        self.tools.append(entry)
        step = _Step(call, observation, before, snapshot, entry)
        self._schedule(self.config.cost.seconds, lambda: receive(step))

    def _commit(self, step: _Step, source: str, macro_id: Optional[str] = None) -> bool:
        if len(self.actions) >= self.config.max_steps:
            raise BudgetExceeded("Maximum committed tool steps reached")
        if step.ledger["virtual_end"] > self.now:
            raise RuntimeError("Cannot commit a future tool result")
        if not self.environment.adopt(step.after, step.before):
            return False
        append_observation(self.messages, step.call, step.observation)
        step.ledger["committed"] = True
        self.actions.append({**action_dict(step.call), "observation": step.observation, "source": source,
                             "macro_id": macro_id, "tool_id": step.ledger["tool_id"],
                             "request_id": step.ledger["request_id"], "virtual_committed": self.now,
                             "state_hash": self.environment.fingerprint()})
        return True

    def _launch(self) -> None:
        if self.mode == ExecutionMode.SEQUENTIAL:
            return
        history = copy.deepcopy(self.messages)
        if self.references:
            history.insert(0, {"role": "system", "content":
                              "Reference trajectories from other tasks (adapt IDs; use actual observations):\n" + self.references})
        branch = _Branch(self.environment.fork(), history)
        self.branch = branch
        self._schedule(0, lambda: self._pump(branch))

    def _pump(self, branch: _Branch) -> None:
        if (branch.stopped or branch.done or branch.busy or len(branch.queue) >= self.config.draft_depth
                or branch.produced >= self.config.max_steps):
            return
        branch.busy = True
        if branch.pending:
            call = branch.pending.pop(0)
            if not branch.environment.can_speculate(call):
                branch.done, branch.busy = True, False
                return

            def complete(step: _Step) -> None:
                branch.busy = False
                if branch.stopped:
                    return
                if step.observation.startswith("ERROR"):
                    branch.done = True
                    return
                branch.environment = step.after
                branch.queue.append(step)
                branch.produced += 1
                append_observation(branch.messages, step.call, step.observation)
                self._pump(branch)
            self._tool(call, branch.environment, "drafter", branch.request_id, complete)
        else:
            def receive(response: LLMResponse, request_id: str) -> None:
                branch.busy = False
                branch.request_id, branch.pending = request_id, list(response.tool_calls)
                branch.done = not branch.pending
                self._pump(branch)
            self._model("drafter", branch.messages, receive, branch)

    def _actor(self) -> None:
        self._model("actor", self.messages, self._actor_response)

    def _actor_response(self, response: LLMResponse, request_id: str) -> None:
        if not response.tool_calls:
            self.answer, self.finished = response.content or "", True
            return
        branch = self.branch
        if (len(response.tool_calls) == 1 and branch and branch.queue
                and action_dict(response.tool_calls[0]) == action_dict(branch.queue[0].call)):
            count, macro_id = 1, None
            if self.mode == ExecutionMode.SMC:
                count, macro_id = self.config.library.select(self.actions, [action_dict(s.call) for s in branch.queue])
            count = min(count, self.config.max_steps - len(self.actions))
            if count == 1:
                macro_id = None
            accepted = 0
            for step in list(branch.queue[:count]):
                if not self.environment.can_speculate(step.call) or not self._commit(step, "anchor" if accepted == 0 else "macro", macro_id):
                    break
                branch.queue.pop(0)
                accepted += 1
            if accepted:
                self._schedule(0, lambda: self._pump(branch))
                self._schedule(0, self._actor)
                return
        if branch:
            branch.stopped = True
        self._actor_tools(list(response.tool_calls), request_id)

    def _actor_tools(self, pending: List[ToolCall], request_id: str) -> None:
        if not pending:
            self._launch()
            self._schedule(0, self._actor)
            return
        if len(self.actions) >= self.config.max_steps:
            raise BudgetExceeded("Maximum committed tool steps reached")
        call = pending.pop(0)

        def complete(step: _Step) -> None:
            if not self._commit(step, "actor"):
                raise RuntimeError("Actor sandbox changed before tool completion")
            self._actor_tools(pending, request_id)
        self._tool(call, self.environment, "actor", request_id, complete)

    def _check_deadline(self) -> None:
        # Like the original adapter, a dispatched request may overrun by its
        # configured network timeout (30s); no further call starts afterwards.
        if time.perf_counter() - self.started >= self.config.max_wall_seconds:
            raise BudgetExceeded("Real wall-time limit reached")

    def run(self) -> Dict[str, Any]:
        self._launch()
        self._schedule(0, self._actor)
        try:
            while self.events and not self.finished:
                self._check_deadline()
                self.now, _, callback = heapq.heappop(self.events)
                callback()
        except Exception as exc:
            self.error = type(exc).__name__ + ": " + str(exc)
        if self.branch:
            self.branch.stopped = True
        by_role = {}
        for role in ("actor", "drafter"):
            calls = [c for c in self.calls if c["role"] == role]
            by_role[role] = {"calls": len(calls),
                             "prompt_tokens": sum(c.get("prompt_tokens", 0) for c in calls),
                             "completion_tokens": sum(c.get("completion_tokens", 0) for c in calls),
                             "cached_tokens": sum(c.get("cached_tokens", 0) for c in calls),
                             "wall_seconds": sum(c["wall_seconds"] for c in calls)}
            by_role[role]["total_tokens"] = by_role[role]["prompt_tokens"] + by_role[role]["completion_tokens"]
        committed_requests = {a["request_id"] for a in self.actions}
        usage = {**by_role, "total_tokens": sum(r["total_tokens"] for r in by_role.values()),
                 "estimated": any(c.get("estimated", False) for c in self.calls),
                 "unknown_calls": sum(c.get("usage_unknown", False) for c in self.calls),
                 "unreused_draft_tokens": sum(c.get("prompt_tokens", 0) + c.get("completion_tokens", 0)
                                               for c in self.calls if c["role"] == "drafter" and c["request_id"] not in committed_requests)}
        # Started work is billed in full, including discarded branches; adopting
        # its result never bills it a second time. Work sum is NOT elapsed time.
        simulated = {"elapsed_seconds": self.now,
                     "drained_seconds": max([self.now] + [t["virtual_end"] for t in self.tools]
                                            + [c.get("virtual_end", self.now) for c in self.calls]),
                     "tool_invocations": len(self.tools),
                     "tool_work_seconds": sum(t["simulated_seconds"] for t in self.tools),
                     "tool_tokens": sum(t["simulated_tokens"] for t in self.tools),
                     "committed_tool_tokens": sum(t["simulated_tokens"] for t in self.tools if t["committed"]),
                     "discarded_tool_tokens": sum(t["simulated_tokens"] for t in self.tools if not t["committed"])}
        return {"mode": self.mode.value, "answer": self.answer, "error": self.error,
                "wall_seconds": time.perf_counter() - self.started, "usage": usage, "simulated": simulated,
                "budget": self.budget.snapshot(), "calls": self.calls, "tools": self.tools, "actions": self.actions,
                "messages": self.messages, "anchor_hits": sum(a["source"] == "anchor" for a in self.actions),
                "macro_actions": sum(a["source"] == "macro" for a in self.actions)}
