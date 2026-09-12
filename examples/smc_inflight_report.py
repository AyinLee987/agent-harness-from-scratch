"""Audit full v2 traces without mistaking actor agreement for ground truth."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from .smc_experiment import ROOT, read_json, write_json
from .smc_long_tasks import grade_long


def decision_context(call: Dict[str, Any]) -> str:
    """State alone is insufficient: read-only observations also change decisions."""
    history = []
    for message in call["messages"]:
        if message["role"] == "system":
            continue
        history.append({"role": message["role"], "content": message.get("content"),
                        "actions": [c["function"] for c in message.get("tool_calls", [])]})
    return json.dumps([call.get("input_state_hash"), history], sort_keys=True)


def action_key(item: Dict[str, Any]) -> Dict[str, Any]:
    return {"name": item["name"], "arguments": item["arguments"]}


def prediction_metrics(run: Dict[str, Any]) -> Dict[str, Any]:
    """Offline pairing may inspect late responses; runtime acceptance never does."""
    actors: Dict[str, List[Dict[str, Any]]] = {}
    for call in run["calls"]:
        if call["role"] == "actor" and "response" in call:
            actors.setdefault(decision_context(call), []).append(call)
    pairs, unpaired = [], 0
    for draft in run["calls"]:
        if draft["role"] != "drafter" or "response" not in draft:
            continue
        candidates = actors.get(decision_context(draft), [])
        if not candidates:
            unpaired += 1
            continue
        actor = min(candidates, key=lambda c: abs(c["virtual_start"] - draft["virtual_start"]))
        actual, predicted = actor["response"]["actions"], draft["response"]["actions"]
        pairs.append({"actor_request_id": actor["request_id"], "draft_request_id": draft["request_id"],
                      "both_tools": bool(actual and predicted), "both_final": not actual and not predicted,
                      "first_action_match": bool(actual and predicted and actual[0] == predicted[0]),
                      "full_response_match": actual == predicted,
                      "draft_response_earlier": draft["virtual_end"] < actor["virtual_end"]})
    tools = {t["tool_id"]: t for t in run["tools"]}
    official = [tools[a["tool_id"]] for a in run["actions"]]
    branches: Dict[str, List[Dict[str, Any]]] = {}
    for tool in run["tools"]:
        if tool["role"] == "drafter":
            branches.setdefault(tool["branch_id"], []).append(tool)
    starts = {t["confirmed_by_actor_request_id"]: i for i, t in reversed(list(enumerate(official)))
              if t.get("confirmed_by_actor_request_id")}
    actor_for_draft = {p["draft_request_id"]: p["actor_request_id"] for p in pairs}
    windows = {}
    for depth in (2, 4):
        eligible, matched, excluded = 0, 0, 0
        for branch in branches.values():
            for index, first in enumerate(branch):
                start = starts.get(actor_for_draft.get(first["request_id"]))
                if start is None or index + depth > len(branch) or start + depth > len(official):
                    continue
                predicted, actual = branch[index:index + depth], official[start:start + depth]
                if any(not t.get("confirmed_by_actor_request_id") for t in actual):
                    excluded += 1
                    continue
                eligible += 1
                matched += [action_key(t) for t in predicted] == [action_key(t) for t in actual]
        windows[str(depth)] = {"eligible": eligible, "matched": matched, "unverified_macro_windows": excluded}
    both = [p for p in pairs if p["both_tools"]]
    return {"paired": len(pairs), "tool_pairs": len(both), "first_action_matches": sum(p["first_action_match"] for p in both),
            "full_response_matches": sum(p["full_response_match"] for p in both), "unpaired_draft_calls": unpaired,
            "decision_statuses": dict(Counter(d["status"] for d in run["decisions"])),
            "multi_step": windows, "pairs": pairs}


def audit_run(run: Dict[str, Any], eligible_ids: List[str]) -> Dict[str, bool]:
    tools = {t["tool_id"]: t for t in run["tools"]}
    calls = {c["request_id"]: c for c in run["calls"]}
    waits = [d for d in run["decisions"] if d["status"] == "wait_reused"]
    return {
        "real_usage_reconciles": run["usage"]["total_tokens"] == run["budget"]["spent_tokens"] == sum(
            c.get("prompt_tokens", 0) + c.get("completion_tokens", 0) for c in run["calls"]),
        "known_provider_usage": not run["usage"]["estimated"] and not run["usage"]["unknown_calls"],
        "simulated_usage_reconciles": run["simulated"]["tool_tokens"] == sum(t["simulated_tokens"] for t in tools.values()) ==
            run["simulated"]["committed_tool_tokens"] + run["simulated"]["discarded_tool_tokens"],
        "no_early_commit": all(tools[a["tool_id"]]["virtual_end"] <= a["virtual_committed"] for a in run["actions"]),
        "one_commit_per_tool": len({a["tool_id"] for a in run["actions"]}) == len(run["actions"]),
        "waits_same_action_state": all(action_key(tools[d["tool_id"]]) == d["actions"][0] and
            tools[d["tool_id"]]["before_state_hash"] == calls[d["actor_request_id"]]["input_state_hash"] for d in waits),
        "waits_known_not_ready": all(tools[d["tool_id"]]["virtual_start"] <= d["virtual_time"] <
            tools[d["tool_id"]]["virtual_end"] <= d["resumed_at"] for d in waits),
        "macro_count_reconciles": run["macro_actions"] == sum(a["source"] == "macro" for a in run["actions"]),
        "reference_only_retrieval": set(run["reference_task_ids"]) <= set(eligible_ids) and run["task_id"] not in eligible_ids,
        "actor_has_no_templates": all(not any("Reference templates from training" in (m.get("content") or "")
            for m in c["messages"]) for c in run["calls"] if c["role"] == "actor"),
        "grades_recompute": all(run[k] == v for k, v in grade_long(run, run["final_state"]).items()),
        "long_overlap": len(run["actions"]) >= 30 and run["reference_overlap"]["length"] >= 2,
    }


def report(output: Path) -> Dict[str, Any]:
    config = read_json(output / "config.json")
    runs = [read_json(p) for p in sorted((output / "tests").glob("*.json"))]
    rows, audits = [], []
    for run in runs:
        metrics = prediction_metrics(run)
        rows.append({"task_id": run["task_id"], "mode": run["mode"], "tool_seconds": run["tool_seconds"],
                     "success": run["success"], "steps": len(run["actions"]), "wall_seconds": run["wall_seconds"],
                     "virtual_seconds": run["simulated"]["elapsed_seconds"], "real_tokens": run["usage"]["total_tokens"],
                     "tool_tokens": run["simulated"]["tool_tokens"], "discarded_tool_tokens": run["simulated"]["discarded_tool_tokens"],
                     "actor_calls": run["usage"]["actor"]["calls"], "draft_calls": run["usage"]["drafter"]["calls"],
                     "ready_reuses": run["ready_reuses"], "wait_reuses": run["wait_reuses"], "macro_actions": run["macro_actions"],
                     "gate_events": run["gate_events"], "prediction": metrics})
        audits.append(audit_run(run, config["eligible_reference_task_ids"]))
    audit = {name: all(a[name] for a in audits) for name in (audits[0] if audits else {})}
    audit["source_hashes_match"] = all(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
                                       for name, digest in config["source_sha256"].items())
    actual = {(r["task_id"], r["mode"], r["tool_seconds"]) for r in runs}
    expected = {(t, m, s) for t in config["task_ids"] for m in config["modes"] for s in config["tool_seconds"]}
    audit["complete_matrix"] = actual == expected and len(runs) == len(expected)
    summary = {"run_count": len(runs), "real_tokens_total": sum(r["real_tokens"] for r in rows), "rows": rows, "audit": audit}
    write_json(output / "summary.json", summary)
    lines = ["# In-flight reuse v2: a small long-trajectory comparison", "", "Both roles make real deepseek-v4-flash calls. Tools immediately return short results; duration and tool tokens are ledger entries only.", "",
             "| Tool seconds | Mode | Strict success | Virtual seconds | Actual runtime seconds | Real model tokens | Simulated tool tokens | Discarded tool tokens | In-flight reuses | Macro skips |",
             "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['tool_seconds']:g} | {r['mode']} | {r['success']} | {r['virtual_seconds']:.2f} | {r['wall_seconds']:.2f} | "
                     f"{r['real_tokens']:,} | {r['tool_tokens']:,} | {r['discarded_tool_tokens']:,} | {r['wait_reuses']} | {r['macro_actions']} |")
    lines.extend(["", "## Predictions and gating", "",
                  "Prediction metrics measure agreement with the actor at the same state and non-system current-task history, not accuracy against independent ground truth.", "",
                  "2/4-step windows count consecutive actions from the same draft branch and require actor confirmation for every action in the official comparison segment. Unconfirmed macros are not evidence of correct predictions.", ""])
    for r in rows:
        p = r["prediction"]
        windows = "; ".join(f"{k}-step {v['matched']}/{v['eligible']}" for k, v in p["multi_step"].items())
        lines.append(f"- {r['tool_seconds']:g}s/{r['mode']}: first action {p['first_action_matches']}/{p['tool_pairs']}; {windows};"
                     f"ready {r['ready_reuses']}; actor/drafter calls {r['actor_calls']}/{r['draft_calls']}; drafting stopped {len(r['gate_events'])} times.")
    lines.extend(["", "## Interpretation limits", "",
                  "- This is a new engineering variant, without claiming equivalence to the paper's source. The production executor is unchanged, and old v1 source/results are retained.",
                  "- Virtual duration schedules sequentially sampled real API latencies onto two virtual lanes. Actual runtime is not parallel deployment latency.",
                  "- In-flight waiting saves only the draft's lead time, not necessarily the full 30 seconds. Real model cost and simulated tool cost are reported separately.",
                  "- Gating reads only usage that has virtually completed and relies on local estimated time savings. It is neither an independent counterfactual measurement nor a hard token limit.",
                  "- Tool results never enter model context early. Started discarded work is charged in full; an unreturned model prediction still causes normal fallback.",
                  "- One run per condition on one long task cannot establish significance. 0/0 means no scorable windows, not zero accuracy.", "", "## Audits", ""])
    lines.extend(f"- {name}: {passed}" for name, passed in audit.items())
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary
