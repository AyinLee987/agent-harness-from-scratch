"""Replay recorded decisions under changed latency without inventing responses.

Only role, state and canonical prompt matches may supply an answer. Tool-call
IDs and the position of unchanged system messages are ignored; all content is
retained. Missing contexts stop the counterfactual, never call a live model.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from typing import Any, Callable, Dict, List, Optional

from agent.llm import BaseLLM, LLMResponse, ToolCall, Usage
from agent.speculation import ExecutionMode
from agent.speculation.environment import SpeculativeEnvironment
from .smc_inflight import GainPolicy, InflightRunner
from .smc_inflight_report import decision_context
from .smc_readiness import _ReadinessSimulation
from .smc_virtual import _Branch


class ReplayGap(RuntimeError):
    """The recorded policy has no answer for this counterfactual context."""


def prompt_key(messages: List[Dict[str, Any]], state_hash: str) -> str:
    canonical = [json.loads(decision_context({"messages": messages, "input_state_hash": state_hash})),
                 [{k: v for k, v in m.items()} for m in messages if m["role"] == "system"]]
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()


class RecordedModel(BaseLLM):
    def __init__(self, source: Dict[str, Any], role: str) -> None:
        self.role = role
        self.max_output_tokens = 512 if role == "actor" else 128
        self.records: Dict[str, Dict[str, Any]] = {}
        self.pending: Optional[Dict[str, Any]] = None
        self.last_record: Optional[Dict[str, Any]] = None
        for record in source["calls"]:
            if record["role"] != role or "response" not in record:
                continue
            key = prompt_key(record["messages"], record["input_state_hash"])
            if key in self.records:
                raise ValueError("Repeated canonical context is ambiguous; an explicit sampling policy is required")
            self.records[key] = copy.deepcopy(record)

    def prepare(self, messages: List[Dict[str, Any]], state_hash: str) -> Dict[str, Any]:
        key = prompt_key(messages, state_hash)
        if key not in self.records:
            raise ReplayGap(f"Missing recorded {self.role} response for context {key}")
        self.pending = self.records[key]
        return self.pending

    def chat(self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None) -> LLMResponse:
        if self.pending is None:
            raise ReplayGap("Recorded model must be bound to the current state before use")
        record, self.pending = self.pending, None
        if prompt_key(messages, record["input_state_hash"]) != prompt_key(record["messages"], record["input_state_hash"]):
            raise ReplayGap("Prompt changed after replay lookup")
        self.last_record = record
        response = record["response"]
        usage = Usage(record["prompt_tokens"], record["completion_tokens"], estimated=True)
        usage.cached_tokens = record.get("cached_tokens", 0)
        return LLMResponse(content=response["content"], usage=usage,
                           tool_calls=[ToolCall(f"replay-{record['request_id']}-{i}", a["name"], copy.deepcopy(a["arguments"]))
                                       for i, a in enumerate(response["actions"])])

    def embed(self, text: str) -> List[float]:
        raise NotImplementedError("Replay has no network or embedding backend")


class DelayReplayRunner(InflightRunner):
    def __init__(self, source: Dict[str, Any], *, actor_delay: float = 0.0, **kwargs: Any) -> None:
        if not math.isfinite(actor_delay) or actor_delay < 0:
            raise ValueError("Actor delay must be finite and nonnegative")
        self.models = {role: RecordedModel(source, role) for role in ("actor", "drafter")}
        self.actor_delay = actor_delay
        super().__init__(self.models["actor"], self.models["drafter"], gain_policy=GainPolicy(enabled=False),
                         model_seconds=self._duration, **kwargs)

    def _duration(self, role: str, index: int, measured: float) -> float:
        record = self.models[role].last_record
        if record is None:
            raise ReplayGap("No source latency for the recorded response")
        return record["wall_seconds"] + (self.actor_delay if role == "actor" else 0.0)

    def run(self, messages: List[Dict[str, Any]], environment: SpeculativeEnvironment, *,
            mode: ExecutionMode = ExecutionMode.SEQUENTIAL, references: str = "") -> Dict[str, Any]:
        return _ReplaySimulation(self, messages, environment, ExecutionMode(mode), references).run()


class _ReplaySimulation(_ReadinessSimulation):
    def __init__(self, config: DelayReplayRunner, *args: Any) -> None:
        super().__init__(config, *args)
        self.config: DelayReplayRunner = config
        self.replay_gap: Optional[Dict[str, Any]] = None

    def _model(self, role: str, history: List[Dict[str, Any]], receive: Callable[[LLMResponse, str], None],
               branch: Optional[_Branch] = None) -> None:
        count = len(self.calls)
        record = None
        if not (branch and branch.stopped) and self.now >= self.model_available[role]:
            state = (branch.environment if branch else self.environment).fingerprint()
            try:
                record = self.config.models[role].prepare(history, state)
            except ReplayGap:
                self.replay_gap = {"role": role, "virtual_time": self.now,
                                   "state_hash": state, "prompt_key": prompt_key(history, state)}
                raise
        try:
            super()._model(role, history, receive, branch)
        finally:
            if record is not None:
                for entry in self.calls[count:]:
                    entry.update(source_request_id=record["request_id"],
                                 source_prompt_key=prompt_key(record["messages"], record["input_state_hash"]),
                                 recorded_model_seconds=record["wall_seconds"],
                                 added_actor_seconds=self.config.actor_delay if role == "actor" else 0.0,
                                 offline_replay=True)

    def run(self) -> Dict[str, Any]:
        result = super().run()
        result.update(probe="delay-replay-v4", replay_gap=self.replay_gap, actor_delay=self.config.actor_delay,
                      new_api_calls=0, new_real_model_tokens=0,
                      token_accounting="Counterfactual sum of recorded token usage; not new provider charges")
        return result


def source_references(source: Dict[str, Any]) -> str:
    marker = "Reference templates from training tasks:\n"
    for call in source["calls"]:
        if call["role"] == "drafter":
            for message in call["messages"]:
                if message["role"] == "system" and marker in (message.get("content") or ""):
                    return message["content"].split(marker, 1)[1]
            return ""
    return ""


def zero_delay_matches(result: Dict[str, Any], source: Dict[str, Any]) -> bool:
    def actions(run: Dict[str, Any]) -> List[Any]:
        return [(a["name"], a["arguments"], a["observation"], a["source"], a["virtual_committed"]) for a in run["actions"]]
    def calls(run: Dict[str, Any]) -> List[Any]:
        return [(c["role"], c["virtual_start"], c["virtual_end"], c["response"]) for c in run["calls"]]
    return (result["error"] is None and source["error"] is None and result["simulated"] == source["simulated"]
            and result["usage"]["total_tokens"] == source["usage"]["total_tokens"]
            and actions(result) == actions(source) and calls(result) == calls(source))
