"""Measure lead before spending on macro calibration or accepting old macros.

The probe observes v2's existing event clock without changing scheduling.
Macro candidates are recorded, never committed: later actor-confirmed actions
provide an offline check instead of letting a macro validate its own output.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List

from agent.llm import LLMResponse
from agent.speculation import ExecutionMode
from agent.speculation.environment import SpeculativeEnvironment
from agent.speculation.runtime import action_dict
from .smc_inflight import InflightRunner, _InflightBranch, _InflightSimulation
from .smc_inflight_report import action_key


class ReadinessRunner(InflightRunner):
    def run(self, messages: List[Dict[str, Any]], environment: SpeculativeEnvironment, *,
            mode: ExecutionMode = ExecutionMode.SEQUENTIAL, references: str = "") -> Dict[str, Any]:
        mode = ExecutionMode(mode)
        if mode == ExecutionMode.SMC:
            raise ValueError("Readiness probing must not commit uncalibrated macros; use SA")
        if mode != ExecutionMode.SEQUENTIAL and self.drafter is None:
            raise ValueError("SA requires a real drafter")
        if self.gain_policy.enabled:
            raise ValueError("Readiness probing requires the low-gain gate to be disabled")
        return _ReadinessSimulation(self, messages, environment, mode, references).run()


class _ReadinessSimulation(_InflightSimulation):
    def __init__(self, *args: Any) -> None:
        super().__init__(*args)
        self.readiness: List[Dict[str, Any]] = []

    def _actor_response(self, response: LLMResponse, request_id: str) -> None:
        branch = self.branch
        active = isinstance(branch, _InflightBranch) and not branch.stopped
        ready = list(branch.queue) if active else []
        expected = self.environment.fingerprint()
        valid = []
        for step in ready:
            if (step.ledger["virtual_end"] > self.now or step.before != expected
                    or not self.environment.can_speculate(step.call)):
                break
            valid.append(step)
            expected = step.after.fingerprint()
        anchor = bool(len(response.tool_calls) == 1 and valid and
                      action_dict(response.tool_calls[0]) == action_dict(valid[0].call))
        count, macro_id = self.config.library.select(self.actions, [action_dict(s.call) for s in valid])
        candidate = count if anchor and macro_id else 0
        inflight = branch.inflight if active else None
        self.readiness.append({
            "actor_request_id": request_id, "virtual_time": self.now,
            "actor_actions": [action_dict(c) for c in response.tool_calls],
            "committed_action_count": len(self.actions), "live_state_hash": self.environment.fingerprint(),
            "branch_id": branch.branch_id if active else None,
            "ready_tool_ids": [s.ledger["tool_id"] for s in ready],
            "valid_ready_tool_ids": [s.ledger["tool_id"] for s in valid],
            "ready_depth": len(ready), "valid_ready_depth": len(valid),
            "inflight_tool_id": inflight.ledger["tool_id"] if inflight else None,
            "anchor_match": anchor, "usable_two_step_lead": anchor and len(valid) >= 2,
            "candidate_macro_id": macro_id if candidate else None,
            "candidate_length": candidate,
        })
        super()._actor_response(response, request_id)

    def run(self) -> Dict[str, Any]:
        result = super().run()
        tools = {t["tool_id"]: t for t in result["tools"]}
        for event in self.readiness:
            event["future_checks"] = {}
            if not event["anchor_match"]:
                continue
            for depth in range(2, len(event["valid_ready_tool_ids"]) + 1):
                predicted = [tools[key] for key in event["valid_ready_tool_ids"][:depth]]
                start = event["committed_action_count"]
                actual = result["actions"][start:start + depth]
                complete = len(actual) == depth and all(tools[a["tool_id"]].get("confirmed_by_actor_request_id") for a in actual)
                event["future_checks"][str(depth)] = {
                    "actor_confirmed": bool(complete),
                    "exact_actions": bool(complete and [action_key(t) for t in predicted] == [action_key(a) for a in actual]),
                    "exact_observations": bool(complete and [t["observation"] for t in predicted] == [a["observation"] for a in actual]),
                }
        result["readiness"] = copy.deepcopy(self.readiness)
        result["probe"] = "readiness-v3-shadow-only"
        return result


def readiness_metrics(run: Dict[str, Any]) -> Dict[str, Any]:
    events = [e for e in run["readiness"] if e["actor_actions"]]
    candidates = [e for e in events if e["candidate_length"] >= 2]
    exact = [e for e in candidates if e["future_checks"].get(str(e["candidate_length"]), {}).get("exact_actions")]
    return {
        "actor_tool_decisions": len(events),
        "raw_two_step_events": sum(e["ready_depth"] >= 2 for e in events),
        "valid_two_step_events": sum(e["valid_ready_depth"] >= 2 for e in events),
        "usable_two_step_events": sum(e["usable_two_step_lead"] for e in events),
        "max_ready_depth": max([0] + [e["ready_depth"] for e in events]),
        "max_valid_ready_depth": max([0] + [e["valid_ready_depth"] for e in events]),
        "usable_fraction": sum(e["usable_two_step_lead"] for e in events) / max(len(events), 1),
        "shadow_macro_candidates": len(candidates), "shadow_exact_candidates": len(exact),
    }


def readiness_audit(run: Dict[str, Any]) -> Dict[str, bool]:
    tools = {t["tool_id"]: t for t in run["tools"]}
    actions = {a["tool_id"]: a for a in run["actions"]}
    events = run["readiness"]
    lineage = True
    for event in events:
        state = event["live_state_hash"]
        for key in event["valid_ready_tool_ids"]:
            lineage &= tools[key]["before_state_hash"] == state
            state = tools[key]["after_state_hash"]
    return {
        "no_gate_or_macro_commits": not run["gate_events"] and run["macro_actions"] == 0,
        "one_snapshot_per_actor_response": len(events) == sum(c["role"] == "actor" and "response" in c for c in run["calls"]),
        "queued_results_already_completed": all(tools[key]["virtual_end"] <= e["virtual_time"] for e in events for key in e["ready_tool_ids"]),
        "queued_tools_on_current_branch": all(tools[key]["branch_id"] == e["branch_id"] for e in events for key in e["ready_tool_ids"]),
        "no_already_consumed_queue_entries": all(key not in actions or actions[key]["virtual_committed"] >= e["virtual_time"]
                                                for e in events for key in e["ready_tool_ids"]),
        "valid_queue_state_lineage": bool(lineage),
        "inflight_excluded_from_ready": all(e["inflight_tool_id"] not in e["ready_tool_ids"] for e in events),
    }
