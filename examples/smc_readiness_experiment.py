"""Separate the ability to run ahead from the reliability of an old macro library."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import urlsplit

from agent.speculation import Macro, MacroLibrary
from .smc_experiment import ROOT, ExperimentLLM, overlap, read_json, retrieve_references, write_json
from .smc_inflight import GainPolicy, compact_references
from .smc_inflight_report import audit_run, prediction_metrics
from .smc_long_experiment import load_references
from .smc_long_tasks import LONG_SYSTEM_PROMPT, build_long_tasks, grade_long, make_long_environment
from .smc_readiness import ReadinessRunner, readiness_audit, readiness_metrics
from .smc_virtual import VirtualToolCost


def source_audit(config: Dict[str, Any]) -> bool:
    return all(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
               for name, digest in config["source_sha256"].items())


def calibration_decision(runs: List[Dict[str, Any]], config: Dict[str, Any]) -> Dict[str, Any]:
    """This predeclared effort-allocation heuristic is not a significance test."""
    selected = [r for r in runs if r["mode"] == "sa"]
    metrics = [readiness_metrics(r) for r in selected]
    denominator = sum(m["actor_tool_decisions"] for m in metrics)
    numerator = sum(m["usable_two_step_events"] for m in metrics)
    positive = sum(m["usable_two_step_events"] > 0 for m in metrics)
    complete = len(runs) == config["repeats"] * 2 and len(selected) == config["repeats"]
    sufficient = (complete and all(r["success"] and not r["error"] for r in runs)
                  and numerator / max(denominator, 1) >= config["minimum_usable_fraction"]
                  and positive >= config["minimum_positive_repeats"])
    return {"complete": complete, "usable_events": numerator, "actor_tool_decisions": denominator,
            "usable_fraction": numerator / max(denominator, 1), "positive_repeats": positive,
            "proceed_to_calibration": sufficient,
            "reason": "not_complete" if not complete else "lead_observed_repeatedly" if sufficient else "insufficient_repeated_lead"}


def report(output: Path) -> Dict[str, Any]:
    config = read_json(output / "config.json")
    runs = [read_json(p) for p in sorted((output / "tests").glob("*.json"))]
    rows, audits = [], []
    for run in runs:
        prediction = prediction_metrics(run)
        calls = {c["request_id"]: c for c in run["calls"]}
        paired_latency = {}
        for role, field in (("actor", "actor_request_id"), ("drafter", "draft_request_id")):
            samples = [calls[p[field]]["wall_seconds"] for p in prediction["pairs"] if p["both_tools"]]
            paired_latency[role] = statistics.mean(samples) if samples else None
        rows.append({"mode": run["mode"], "repeat": run["repeat"], "success": run["success"],
                     "steps": len(run["actions"]), "wall_seconds": run["wall_seconds"],
                     "virtual_seconds": run["simulated"]["elapsed_seconds"], "real_tokens": run["usage"]["total_tokens"],
                     "actor_calls": run["usage"]["actor"]["calls"], "draft_calls": run["usage"]["drafter"]["calls"],
                     "tool_tokens": run["simulated"]["tool_tokens"], "discarded_tool_tokens": run["simulated"]["discarded_tool_tokens"],
                     "ready_reuses": run["ready_reuses"], "wait_reuses": run["wait_reuses"],
                     "queue_histogram": dict(Counter(e["ready_depth"] for e in run["readiness"] if e["actor_actions"])),
                     "readiness": readiness_metrics(run), "paired_model_seconds": paired_latency, "prediction": prediction})
        audits.append({**audit_run(run, config["eligible_reference_task_ids"]), **readiness_audit(run)})
    audit = {key: all(a[key] for a in audits) for key in (audits[0] if audits else {})}
    audit.update(source_hashes_match=source_audit(config),
                 previous_source_hashes_match=all(source_audit(read_json(ROOT / name)) for name in config["previous_configs"]),
                 complete_matrix={(r["mode"], r["repeat"]) for r in runs} ==
                     {(m, i) for m in ("sequential", "sa") for i in range(1, config["repeats"] + 1)} and len(runs) == config["repeats"] * 2)
    decision = calibration_decision(runs, config)
    if decision["proceed_to_calibration"] and not all(audit.values()):
        decision.update(proceed_to_calibration=False, reason="audit_failed")
    modes = {}
    for mode in ("sequential", "sa"):
        selected = [r for r in rows if r["mode"] == mode]
        if selected:
            modes[mode] = {"runs": len(selected), "successes": sum(r["success"] for r in selected),
                           **{f"mean_{key}": statistics.mean(r[key] for r in selected)
                              for key in ("wall_seconds", "virtual_seconds", "real_tokens", "tool_tokens", "draft_calls")}}
    summary = {"run_count": len(runs), "real_tokens_total": sum(r["real_tokens"] for r in rows),
               "wall_seconds_total": sum(r["wall_seconds"] for r in rows), "rows": rows, "modes": modes,
               "calibration_decision": decision, "audit": audit}
    write_json(output / "summary.json", summary)
    lines = ["# Testing whether continuous drafting can build a multi-step lead", "", "One 33-step task, three sequential and three SA repeats with alternating order. Both roles make real deepseek-v4-flash calls.",
             "Tools return immediately, with assumed costs of 0.1 seconds and 10,000 tokens. The actor is not artificially slowed. Retain v2 prompts and output limits, disabling only low-benefit shutdown.",
             "Old macros are observed as candidates only, without commits, so this round is not an SMC speedup experiment.", "",
             "| Mode | Repeat | Success | Virtual seconds | Actual runtime seconds | Model tokens | Tool tokens | Usable two-step events/decisions | Peak queue | Candidate macros |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        m = r["readiness"]
        lines.append(f"| {r['mode']} | {r['repeat']} | {r['success']} | {r['virtual_seconds']:.2f} | {r['wall_seconds']:.2f} | "
                     f"{r['real_tokens']:,} | {r['tool_tokens']:,} | {m['usable_two_step_events']}/{m['actor_tool_decisions']} | "
                     f"{m['max_ready_depth']} | {m['shadow_macro_candidates']} |")
    lines.extend(["", "## Preregistered continuation conditions", "",
                  "A usable two-step event requires exactly one actor action, a ready draft prefix of at least two steps with a valid state chain, and identical first-action names and full arguments.",
                  "Proceed to macro relabeling only if the overall rate is at least 5%, positive events occur in at least two repeats, all tasks succeed, and all audits pass.",
                  "This exploratory threshold controls further experimental spending. It is not a paper parameter, statistical significance, or proof of impossibility.", "",
                  f"- Usable events: {decision['usable_events']}/{decision['actor_tool_decisions']}; repeats with positive events: {decision['positive_repeats']}.",
                  f"- Proceed to macro calibration: {decision['proceed_to_calibration']}; reason: {decision['reason']}.", "", "## Measurement limits", "",
                  "- readiness[] is sampled at the actor's actual return event, before accepting any draft. In-flight tools and canceled branches are not ready.",
                  "- Only candidate macros are recorded. future_checks retrospectively compares actor-confirmed official actions/observations and does not guide current-run decisions.",
                  "- Current-task history is not truncated. References use only old successful training records; test tasks are excluded from macro selection and threshold adjustment.",
                  "- Measured model latencies still come from sequential API requests placed on two virtual lanes, not from a concurrent service deployment.",
                  "- Real tokens include all started model work later discarded. Simulated tool tokens do not enter model context or represent actual bills.",
                  "- No long-text context stress test is performed. Three repeats belong to the same task, not three independent tasks.", "", "## Audits", ""])
    lines.extend(f"- {key}: {value}" for key, value in audit.items())
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/smc/long-readiness-v3")
    parser.add_argument("--max-total-model-tokens", type=int, default=1_500_000)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.report_only:
        print(json.dumps(report(args.output), indent=2))
        return
    if args.max_total_model_tokens < 1:
        parser.error("token budget must be positive")
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY required; no mock fallback")
    base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    reference_dir = ROOT / "experiments/smc/deepseek-v4-flash-v2"
    references, macros = load_references(reference_dir), read_json(reference_dir / "macros.json")
    task = build_long_tasks()[0]
    selected = retrieve_references(task, references)
    sources = [*sorted((ROOT / "examples").glob("smc*.py")), *sorted((ROOT / "agent/speculation").glob("*.py")),
               ROOT / "agent/llm.py", ROOT / "agent/token_budget.py", ROOT / "agent/tools.py"]
    config = {"model": "deepseek-v4-flash", "endpoint_host": urlsplit(base_url).hostname, "endpoint_path": urlsplit(base_url).path,
              "repeats": 3, "modes": ["sequential", "sa"], "task_id": task["task_id"], "tool_seconds": .1, "tool_tokens": 10000,
              "gain_gate": False, "commit_macros": False, "macro_library_use": "shadow candidates only; not recalibrated",
              "minimum_usable_fraction": .05, "minimum_positive_repeats": 2,
              "actor_output_tokens": 512, "drafter_output_tokens": 128, "temperature": 0, "thinking": "disabled",
              "draft_depth": 4, "max_wait_seconds": 30.0, "max_steps": 90, "max_model_calls": 200, "max_wall_seconds": 600,
              "max_total_model_tokens": args.max_total_model_tokens, "max_tokens_per_run": 700000,
              "retrieval_limit": 2, "reference_task_ids": [t["task_id"] for t in references],
              "eligible_reference_task_ids": [t["task_id"] for t in references if t["success"]],
              "reference_sha256": hashlib.sha256(json.dumps(references, sort_keys=True).encode()).hexdigest(),
              "task_sha256": hashlib.sha256(json.dumps(task, sort_keys=True).encode()).hexdigest(),
              "macros_sha256": hashlib.sha256(json.dumps(macros, sort_keys=True).encode()).hexdigest(),
              "previous_configs": ["experiments/smc/long-virtual-v1/config.json", "experiments/smc/long-inflight-v2-pilot/config.json"],
              "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    if (args.output / "config.json").exists() and read_json(args.output / "config.json") != config:
        raise ValueError("Source/config changed; use a fresh output directory")
    write_json(args.output / "config.json", config)
    write_json(args.output / "task.json", task)
    write_json(args.output / "macros.json", macros)
    if not (args.output / "provenance.json").exists():
        write_json(args.output / "provenance.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
                   "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                   "git_status": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True)})
    existing = [read_json(p) for p in (args.output / "tests").glob("*.json")]
    if any(r["error"] for r in existing):
        raise RuntimeError("Saved failure requires inspection before more paid calls")
    spent = sum(r["budget"]["spent_tokens"] + r["budget"]["uncertain_tokens"] for r in existing)
    actor = ExperimentLLM(config["model"], base_url, api_key)
    drafter = ExperimentLLM(config["model"], base_url, api_key)
    drafter.max_output_tokens = config["drafter_output_tokens"]
    try:
        for repeat in range(1, config["repeats"] + 1):
            modes = ["sequential", "sa"] if repeat % 2 else ["sa", "sequential"]
            for mode in modes:
                path = args.output / "tests" / f"{task['task_id']}-{mode}-{repeat}.json"
                if path.exists():
                    continue
                if spent >= args.max_total_model_tokens:
                    raise RuntimeError("Overall real token budget exhausted")
                env = make_long_environment(task)
                runner = ReadinessRunner(actor, drafter, cost=VirtualToolCost(.1, 10000),
                                         gain_policy=GainPolicy(enabled=False), max_wait_seconds=30.0,
                                         library=MacroLibrary([Macro(**m) for m in macros]),
                                         max_tokens=min(config["max_tokens_per_run"], args.max_total_model_tokens - spent))
                print(f"START {task['task_id']} {mode} repeat={repeat}", flush=True)
                result = runner.run([{"role": "system", "content": LONG_SYSTEM_PROMPT}, {"role": "user", "content": task["prompt"]}],
                                    env, mode=mode, references=compact_references(selected) if mode == "sa" else "")
                result.update(task_id=task["task_id"], family=task["family"], prompt=task["prompt"], repeat=repeat, tool_seconds=.1,
                              reference_task_ids=[r["task_id"] for r in selected] if mode == "sa" else [], final_state=env.state,
                              reference_overlap=overlap(result["actions"], references), **grade_long(result, env.state))
                write_json(path, result)
                spent += result["budget"]["spent_tokens"] + result["budget"]["uncertain_tokens"]
                print(json.dumps({"mode": mode, "repeat": repeat, "success": result["success"],
                                  "real_tokens": result["usage"]["total_tokens"], "readiness": readiness_metrics(result),
                                  "error": result["error"]}), flush=True)
                report(args.output)
                if result["error"]:
                    raise RuntimeError("Failed run saved; no further paid calls")
        summary = report(args.output)
        print(json.dumps({"audit": summary["audit"], "decision": summary["calibration_decision"],
                          "real_tokens_total": summary["real_tokens_total"]}, indent=2), flush=True)
    finally:
        actor._client.close()
        drafter._client.close()


if __name__ == "__main__":
    main()
