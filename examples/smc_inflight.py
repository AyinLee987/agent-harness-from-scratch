"""Separate in-flight reuse from macro skipping, leaving the v1 runner frozen.

Only tool execution that has already STARTED can be awaited. Pending model
predictions are not treated as known, and observations stay hidden until the
virtual completion event. This opt-in research variant shares v1's measured
model calls, isolated environments, budgets and event clock.
"""

from __future__ import annotations

import copy
import json
import math
import statistics
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from agent.llm import LLMResponse, ToolCall
from agent.speculation import ExecutionMode, normalize_actions
from agent.speculation.environment import SpeculativeEnvironment
from agent.speculation.runtime import action_dict, append_observation
from .smc_virtual import VirtualRunner, _Branch, _Simulation, _Step


class ToolPhase(str, Enum):
    RUNNING = "running"
    READY = "ready"
    COMMITTED = "committed"
    DISCARDED = "discarded"


@dataclass(frozen=True)
class GainPolicy:
    enabled: bool = True
    warmup_decisions: int = 6
    minimum_saved_fraction: float = 0.05
    overhead_ratio: float = 0.75

    def __post_init__(self) -> None:
        if isinstance(self.warmup_decisions, bool) or not isinstance(self.warmup_decisions, int) or self.warmup_decisions < 1:
            raise ValueError("warmup_decisions must be a positive integer")
        if not math.isfinite(self.minimum_saved_fraction) or not 0 <= self.minimum_saved_fraction <= 1:
            raise ValueError("minimum_saved_fraction must be between zero and one")
        if not math.isfinite(self.overhead_ratio) or self.overhead_ratio < 0:
            raise ValueError("overhead_ratio must be finite and nonnegative")


@dataclass
class _InflightBranch(_Branch):
    branch_id: str = ""
    inflight: Optional[_Step] = None
    on_ready: Optional[Callable[[], None]] = None


def compact_references(traces: List[Dict[str, Any]]) -> str:
    """Examples retain action structure, not old observations or concrete IDs."""
    return json.dumps([{"reference_id": t["task_id"], "family": t["family"],
                        "action_templates": normalize_actions(t["actions"])} for t in traces],
                      ensure_ascii=False, separators=(",", ":"))


class InflightRunner(VirtualRunner):
    def __init__(self, *args: Any, gain_policy: GainPolicy = GainPolicy(),
                 max_wait_seconds: float = 30.0, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if not math.isfinite(max_wait_seconds) or max_wait_seconds < 0:
            raise ValueError("max_wait_seconds must be finite and nonnegative")
        self.gain_policy, self.max_wait_seconds = gain_policy, max_wait_seconds

    def run(self, messages: List[Dict[str, Any]], environment: SpeculativeEnvironment, *,
            mode: ExecutionMode = ExecutionMode.SEQUENTIAL, references: str = "") -> Dict[str, Any]:
        mode = ExecutionMode(mode)
        if mode != ExecutionMode.SEQUENTIAL and self.drafter is None:
            raise ValueError("Speculation requires a drafter")
        return _InflightSimulation(self, messages, environment, mode, references).run()


class _InflightSimulation(_Simulation):
    def __init__(self, config: InflightRunner, *args: Any) -> None:
        super().__init__(config, *args)
        self.config: InflightRunner = config
        self.speculation_enabled = self.mode != ExecutionMode.SEQUENTIAL
        self.branch_count = 0
        self.waiting: Optional[Dict[str, Any]] = None
        self.decisions: List[Dict[str, Any]] = []
        self.gate_events: List[Dict[str, Any]] = []
        self.estimated_saved_seconds = 0.0
        self.counterfactual_work_seconds = 0.0
        self.current_actor_request = ""

    def _model(self, role: str, history: List[Dict[str, Any]], receive: Callable[[LLMResponse, str], None],
               branch: Optional[_Branch] = None) -> None:
        if role == "drafter" and not self.speculation_enabled:
            if branch:
                branch.busy, branch.done = False, True
            return
        count = len(self.calls)
        state_hash = (branch.environment if branch else self.environment).fingerprint()
        try:
            super()._model(role, history, receive, branch)
        finally:
            for entry in self.calls[count:]:
                entry["input_state_hash"] = state_hash
                entry["branch_id"] = getattr(branch, "branch_id", None)

    def _launch(self) -> None:
        if not self.speculation_enabled:
            return
        self.branch_count += 1
        history = copy.deepcopy(self.messages)
        guidance = ("Return exactly one tool call and no explanatory prose until ALL requests are done. "
                    "Use concrete IDs from current observations. Reference templates are hints, not facts; "
                    "never send slot placeholders as arguments. Follow the system's inspection requirements.")
        if self.references:
            guidance += "\nReference templates from training tasks:\n" + self.references
        history.append({"role": "system", "content": guidance})
        branch = _InflightBranch(self.environment.fork(), history, branch_id=f"branch-{self.branch_count}")
        self.branch = branch
        self._schedule(0, lambda: self._pump(branch))

    def _start_tool(self, call: ToolCall, environment: SpeculativeEnvironment, role: str, request_id: str,
                    receive: Callable[[_Step], None]) -> _Step:
        # Retain a handle to the isolated result, but publish it only when ready.
        before, snapshot = environment.fingerprint(), environment.fork()
        started = time.perf_counter()
        entry: Dict[str, Any] = {"tool_id": f"tool-{len(self.tools) + 1}", "request_id": request_id, "role": role,
                                 **action_dict(call), "virtual_start": self.now,
                                 "virtual_end": self.now + self.config.cost.seconds,
                                 "simulated_seconds": self.config.cost.seconds,
                                 "simulated_tokens": self.config.cost.tokens, "committed": False,
                                 "before_state_hash": before, "phase": ToolPhase.RUNNING.value}
        self.tools.append(entry)
        try:
            observation = snapshot.execute(call)
        except Exception as exc:
            entry.update(observation="FATAL: " + type(exc).__name__, phase=ToolPhase.DISCARDED.value)
            raise
        finally:
            entry["stub_wall_seconds"] = time.perf_counter() - started
        entry.update(observation=observation, after_state_hash=snapshot.fingerprint())
        step = _Step(call, observation, before, snapshot, entry)

        def complete() -> None:
            entry["phase"] = ToolPhase.READY.value
            receive(step)
        self._schedule(self.config.cost.seconds, complete)
        return step

    def _tool(self, call: ToolCall, environment: SpeculativeEnvironment, role: str, request_id: str,
              receive: Callable[[_Step], None]) -> None:
        self._start_tool(call, environment, role, request_id, receive)

    def _pump(self, branch: _InflightBranch) -> None:
        if (not self.speculation_enabled or branch.stopped or branch.done or branch.busy
                or len(branch.queue) >= self.config.draft_depth or branch.produced >= self.config.max_steps):
            return
        branch.busy = True
        if not branch.pending:
            def receive(response: LLMResponse, request_id: str) -> None:
                branch.busy = False
                branch.request_id, branch.pending = request_id, list(response.tool_calls)
                branch.done = not branch.pending
                self._pump(branch)
            self._model("drafter", branch.messages, receive, branch)
            return
        call = branch.pending.pop(0)
        if not branch.environment.can_speculate(call):
            branch.done, branch.busy = True, False
            return

        def complete(step: _Step) -> None:
            branch.inflight, branch.busy = None, False
            if branch.stopped:
                step.ledger["phase"] = ToolPhase.DISCARDED.value
                return
            if step.observation.startswith("ERROR"):
                branch.done = True
            else:
                branch.environment = step.after
                branch.queue.append(step)
                branch.produced += 1
                append_observation(branch.messages, step.call, step.observation)
            callback, branch.on_ready = branch.on_ready, None
            if callback:
                callback()
            self._pump(branch)
        branch.inflight = self._start_tool(call, branch.environment, "drafter", branch.request_id, complete)
        branch.inflight.ledger["branch_id"] = branch.branch_id

    def _actor(self) -> None:
        self._consider_gate()
        super()._actor()

    def _consider_gate(self) -> None:
        policy = self.config.gain_policy
        if not policy.enabled or not self.speculation_enabled or len(self.decisions) < policy.warmup_decisions:
            return
        # Only responses whose virtual completion has occurred may guide policy.
        completed = [c for c in self.calls if c.get("virtual_end", math.inf) <= self.now]
        costs = {role: sum(c.get("prompt_tokens", 0) + c.get("completion_tokens", 0)
                           for c in completed if c["role"] == role) for role in ("actor", "drafter")}
        saved_fraction = self.estimated_saved_seconds / max(self.counterfactual_work_seconds, 1e-9)
        ratio = costs["drafter"] / max(costs["actor"], 1)
        if saved_fraction < policy.minimum_saved_fraction and ratio > policy.overhead_ratio:
            self.speculation_enabled = False
            self.gate_events.append({"event": "speculation.disabled", "virtual_time": self.now,
                                     "reason": "small_latency_gain_and_high_model_overhead", "decisions": len(self.decisions),
                                     "estimated_saved_fraction": saved_fraction, "observed_draft_actor_token_ratio": ratio,
                                     "completed_tokens": costs})

    def _actor_response(self, response: LLMResponse, request_id: str) -> None:
        self.current_actor_request = request_id
        if not response.tool_calls:
            super()._actor_response(response, request_id)
            return
        entry = next(c for c in self.calls if c["request_id"] == request_id)
        self.counterfactual_work_seconds += entry["virtual_end"] - entry["virtual_start"] + len(response.tool_calls) * self.config.cost.seconds
        branch = self.branch
        decision: Dict[str, Any] = {"actor_request_id": request_id, "virtual_time": self.now,
                                    "actions": [action_dict(c) for c in response.tool_calls],
                                    "speculation_enabled": self.speculation_enabled, "status": "no_prediction"}
        self.decisions.append(decision)
        if len(response.tool_calls) != 1:
            decision["status"] = "actor_batch"
        elif isinstance(branch, _InflightBranch) and not branch.stopped:
            candidate = branch.queue[0] if branch.queue else branch.inflight
            if candidate:
                decision.update(draft_request_id=candidate.ledger["request_id"], tool_id=candidate.ledger["tool_id"])
                if action_dict(response.tool_calls[0]) != action_dict(candidate.call):
                    decision["status"] = "different_action"
                elif candidate.before != self.environment.fingerprint():
                    decision["status"] = "stale_state"
                elif not self.environment.can_speculate(candidate.call):
                    decision["status"] = "unsafe"
                elif branch.queue:
                    decision["status"] = "ready_reuse"
                else:
                    remaining = candidate.ledger["virtual_end"] - self.now
                    if remaining <= self.config.max_wait_seconds:
                        decision.update(status="wait_started", remaining_seconds=remaining)
                        self.waiting = decision

                        def resume() -> None:
                            if self.waiting is not decision:
                                return
                            self.waiting = None
                            valid = (not branch.stopped and branch.queue and branch.queue[0] is candidate
                                     and candidate.before == self.environment.fingerprint()
                                     and self.environment.can_speculate(candidate.call))
                            decision.update(status="wait_reused" if valid else "wait_failed", resumed_at=self.now)
                            if not valid:
                                branch.stopped = True
                                branch.queue.clear()
                            self._proceed(response, request_id)

                        def timeout() -> None:
                            if self.waiting is not decision:
                                return
                            self.waiting, branch.on_ready, branch.stopped = None, None, True
                            decision.update(status="wait_timeout", resumed_at=self.now)
                            self._proceed(response, request_id)
                        branch.on_ready = resume
                        self._schedule(self.config.max_wait_seconds, timeout)
                        return
                    decision["status"] = "wait_limit"
        self._proceed(response, request_id)

    def _proceed(self, response: LLMResponse, request_id: str) -> None:
        self.current_actor_request = request_id
        # The v1 matcher checks action equality and state adoption again. It
        # still permits macros only from completed steps, never in-flight ones.
        if self.branch and self.branch.stopped:
            self.branch = None
        super()._actor_response(response, request_id)

    def _commit(self, step: _Step, source: str, macro_id: Optional[str] = None) -> bool:
        if not super()._commit(step, source, macro_id):
            return False
        step.ledger["phase"] = ToolPhase.COMMITTED.value
        if source in ("actor", "anchor"):
            step.ledger["confirmed_by_actor_request_id"] = self.current_actor_request
        if source == "anchor":
            actor = next(c for c in self.calls if c["request_id"] == self.current_actor_request)
            saved = max(0.0, actor["virtual_end"] + self.config.cost.seconds - self.now)
            self.estimated_saved_seconds += saved
            step.ledger["estimated_saved_seconds"] = saved
        elif source == "macro":
            samples = [c["virtual_end"] - c["virtual_start"] for c in self.calls
                       if c["role"] == "actor" and c.get("virtual_end", math.inf) <= self.now]
            saved = self.config.cost.seconds + (statistics.mean(samples) if samples else 0.0)
            self.estimated_saved_seconds += saved
            self.counterfactual_work_seconds += saved
            step.ledger["estimated_saved_seconds"] = saved
        return True

    def run(self) -> Dict[str, Any]:
        result = super().run()
        for record in result["tools"]:
            if not record["committed"]:
                record["phase"] = ToolPhase.DISCARDED.value
        result.update(policy="inflight-v2", decisions=self.decisions, gate_events=self.gate_events,
                      wait_reuses=sum(d["status"] == "wait_reused" for d in self.decisions),
                      ready_reuses=sum(d["status"] == "ready_reuse" for d in self.decisions),
                      estimated_saved_seconds=self.estimated_saved_seconds,
                      estimated_saved_fraction=self.estimated_saved_seconds / max(self.counterfactual_work_seconds, 1e-9))
        return result
