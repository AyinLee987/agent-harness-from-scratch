"""Measure real concurrent model lanes while delaying only actor availability.

The sandbox and acceptance policy are unchanged. Historical ``virtual_*``
ledger fields now use monotonic wall-clock offsets; tools execute instantly
but their observations are withheld until the configured timer expires.
"""

from __future__ import annotations

import copy
import heapq
import math
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from agent.llm import LLMResponse
from agent.speculation import ExecutionMode
from agent.speculation.environment import SpeculativeEnvironment
from agent.speculation.runtime import action_dict
from agent.token_budget import BudgetExceeded, budget_scope, budgeted_chat
from .smc_inflight import GainPolicy, InflightRunner
from .smc_readiness import _ReadinessSimulation
from .smc_virtual import _Branch


@dataclass
class _Outcome:
    response: Optional[LLMResponse]
    error: Optional[Exception]
    fields: Dict[str, Any]


@dataclass
class _Pending:
    future: Future
    entry: Dict[str, Any]
    receive: Callable[[LLMResponse, str], None]
    branch: Optional[_Branch]


class RealtimeRunner(InflightRunner):
    def __init__(self, *args: Any, actor_sleep_seconds: float = 5.0,
                 progress: Optional[Callable[[Dict[str, Any]], None]] = None, **kwargs: Any) -> None:
        if not math.isfinite(actor_sleep_seconds) or actor_sleep_seconds < 0:
            raise ValueError("Actor sleep must be finite and nonnegative")
        super().__init__(*args, gain_policy=GainPolicy(enabled=False), **kwargs)
        if self.model_seconds is not None:
            raise ValueError("Realtime execution cannot inject virtual model durations")
        self.actor_sleep_seconds, self.progress = actor_sleep_seconds, progress

    def run(self, messages: List[Dict[str, Any]], environment: SpeculativeEnvironment, *,
            mode: ExecutionMode = ExecutionMode.SEQUENTIAL, references: str = "") -> Dict[str, Any]:
        mode = ExecutionMode(mode)
        if mode != ExecutionMode.SEQUENTIAL and self.drafter is None:
            raise ValueError("Speculation requires a drafter")
        return _RealtimeSimulation(self, messages, environment, mode, references).run()


class _RealtimeSimulation(_ReadinessSimulation):
    def __init__(self, config: RealtimeRunner, *args: Any) -> None:
        super().__init__(config, *args)
        self.config: RealtimeRunner = config
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="smc-model")
        self.pending: Dict[str, _Pending] = {}
        self.draining = False
        self.next_progress = 15.0

    def _launch(self) -> None:
        if not self.draining:
            super()._launch()

    def _schedule(self, seconds: float, callback: Callable[[], None]) -> None:
        if not self.draining:
            super()._schedule(seconds, callback)

    def _request(self, role: str, history: List[Dict[str, Any]], schemas: List[Dict[str, Any]]) -> _Outcome:
        started = time.perf_counter()
        fields: Dict[str, Any] = {"api_start": started - self.started}
        response, error = None, None
        try:
            with budget_scope(self.budget):
                response = budgeted_chat(self.config.actor if role == "actor" else self.config.drafter,
                                         history, tools=schemas)
            fields.update(prompt_tokens=response.usage.prompt_tokens, completion_tokens=response.usage.completion_tokens,
                          cached_tokens=getattr(response.usage, "cached_tokens", 0), estimated=response.usage.estimated,
                          response={"content": response.content, "actions": [action_dict(c) for c in response.tool_calls]})
        except Exception as exc:
            error = exc
            usage = getattr(exc, "usage", None)
            fields.update(error=type(exc).__name__, usage_unknown=usage is None)
            if usage is not None:
                fields.update(prompt_tokens=usage.prompt_tokens, completion_tokens=usage.completion_tokens,
                              estimated=usage.estimated)
        returned = time.perf_counter()
        fields.update(api_returned=returned - self.started, api_seconds=returned - started, sleep_seconds=0.0)
        if error is None and role == "actor":
            # The event loop and the drafter worker continue during this sleep.
            time.sleep(self.config.actor_sleep_seconds)
            fields["sleep_seconds"] = time.perf_counter() - returned
        ended = time.perf_counter()
        fields.update(virtual_end=ended - self.started, wall_seconds=ended - started)
        return _Outcome(response, error, fields)

    def _model(self, role: str, history: List[Dict[str, Any]], receive: Callable[[LLMResponse, str], None],
               branch: Optional[_Branch] = None) -> None:
        if self.draining or (branch and branch.stopped):
            return
        if role in self.pending:
            self._schedule(.01, lambda: self._model(role, history, receive, branch))
            return
        self._check_deadline()
        if len(self.calls) >= self.config.max_model_calls:
            raise BudgetExceeded("Maximum model calls reached")
        request_id = f"model-{len(self.calls) + 1}"
        history = copy.deepcopy(history)
        entry: Dict[str, Any] = {"request_id": request_id, "role": role, "messages": history,
                                "virtual_start": self.now, "wall_start": self.now,
                                "input_state_hash": (branch.environment if branch else self.environment).fingerprint(),
                                "branch_id": getattr(branch, "branch_id", None), "delivered": False}
        self.calls.append(entry)
        future = self.pool.submit(self._request, role, history, self.environment.schemas())
        self.pending[role] = _Pending(future, entry, receive, branch)

    def _harvest(self, deliver: bool = True) -> None:
        for role, pending in list(self.pending.items()):
            if not pending.future.done():
                continue
            del self.pending[role]
            outcome = pending.future.result()
            pending.entry.update(outcome.fields)
            self.model_available[role] = outcome.fields["virtual_end"]
            if not deliver:
                continue

            def complete(item: _Pending = pending, value: _Outcome = outcome) -> None:
                if value.error is not None:
                    raise value.error
                if not self.finished and (item.branch is None or not item.branch.stopped):
                    item.entry.update(delivered=True, delivered_at=self.now)
                    item.receive(value.response, item.entry["request_id"])
            self.sequence += 1
            heapq.heappush(self.events, (outcome.fields["virtual_end"], self.sequence, complete))

    def run(self) -> Dict[str, Any]:
        self._launch()
        self._schedule(0, self._actor)
        try:
            while (self.events or self.pending) and not self.finished:
                self._check_deadline()
                self.now = time.perf_counter() - self.started
                self._harvest()
                if self.config.progress and self.now >= self.next_progress:
                    self.config.progress({"mode": self.mode.value, "elapsed_seconds": round(self.now, 2),
                                          "steps": len(self.actions), "model_calls": len(self.calls),
                                          "known_model_tokens": self.budget.snapshot()["spent_tokens"],
                                          "macro_actions": sum(a["source"] == "macro" for a in self.actions)})
                    self.next_progress = self.now + 15
                if self.events and self.events[0][0] <= self.now:
                    _, _, callback = heapq.heappop(self.events)
                    callback()
                else:
                    time.sleep(min(.01, max(0, self.events[0][0] - self.now)) if self.events else .01)
            if not self.finished:
                raise RuntimeError("Realtime event queue exhausted without an answer")
        except Exception as exc:
            # Exception type is sufficient for the ledger; provider error text
            # can contain request details and must not leak credentials.
            self.error = type(exc).__name__ + ": realtime run stopped"
        finally:
            answer_seconds = time.perf_counter() - self.started
            self.draining, self.finished = True, True
            if self.branch:
                self.branch.stopped = True
            self.pool.shutdown(wait=True)
            self._harvest(deliver=False)
            self.events.clear()
        # The frozen base finalizer also calls launch/schedule. Teardown guards
        # above make those no-ops, so it only assembles the existing ledgers.
        self.now = answer_seconds
        result = super().run()
        result.update(probe="realtime-sleep-v5", clock="monotonic_wall_seconds",
                      actor_sleep_seconds=self.config.actor_sleep_seconds,
                      answer_wall_seconds=answer_seconds, drained_wall_seconds=result["wall_seconds"],
                      actor_sleep_total_seconds=sum(c.get("sleep_seconds", 0) for c in self.calls if c["role"] == "actor"))
        return result
