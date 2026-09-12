"""Bound a real Flash/Flash sleep pilot and save every condition before advancing."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import urlsplit

from agent.speculation import Macro, MacroLibrary
from .smc_experiment import ROOT, ExperimentLLM, overlap, read_json, retrieve_references, write_json
from .smc_inflight import compact_references
from .smc_inflight_report import audit_run, prediction_metrics
from .smc_long_experiment import load_references
from .smc_long_tasks import LONG_SYSTEM_PROMPT, grade_long, make_long_environment
from .smc_readiness import readiness_audit, readiness_metrics
from .smc_readiness_experiment import source_audit
from .smc_realtime import RealtimeRunner
from .smc_virtual import VirtualToolCost


def realtime_audit(run: Dict[str, Any]) -> Dict[str, bool]:
    calls = run["calls"]
    actors = [c for c in calls if c["role"] == "actor" and "response" in c]
    serial = True
    for role in ("actor", "drafter"):
        lane = sorted((c for c in calls if c["role"] == role), key=lambda c: c["api_start"])
        serial &= all(a["virtual_end"] <= b["api_start"] for a, b in zip(lane, lane[1:]))
    return {"actor_really_slept": bool(actors) and all(c["sleep_seconds"] >= run["actor_sleep_seconds"] for c in actors),
            "drafter_not_artificially_delayed": all(c["sleep_seconds"] == 0 for c in calls if c["role"] == "drafter"),
            "no_early_model_delivery": all(c["delivered_at"] >= c["virtual_end"] for c in calls if c["delivered"]),
            "one_request_per_role_lane": bool(serial), "all_started_usage_settled": run["budget"]["usage_complete"],
            "drain_includes_answer_time": run["drained_wall_seconds"] >= run["answer_wall_seconds"],
            "wall_clock_not_virtual_replay": run["clock"] == "monotonic_wall_seconds"}


def report(output: Path) -> Dict[str, Any]:
    config = read_json(output / "config.json")
    runs = [read_json(p) for p in sorted((output / "tests").glob("*.json"))]
    rows, audits = [], []
    for run in runs:
        actor = [c for c in run["calls"] if c["role"] == "actor"]
        draft = [c for c in run["calls"] if c["role"] == "drafter"]
        progress_during_sleep = sum(any(a["api_returned"] <= d["api_start"] < d["virtual_end"] <= a["virtual_end"]
                                        for a in actor) for d in draft)
        rows.append({"mode": run["mode"], "success": run["success"], "goal_success": run["goal_success"],
                     "steps": len(run["actions"]), "answer_seconds": run["answer_wall_seconds"],
                     "drained_seconds": run["drained_wall_seconds"], "actor_sleep_seconds": run["actor_sleep_total_seconds"],
                     "real_tokens": run["usage"]["total_tokens"], "actor_tokens": run["usage"]["actor"]["total_tokens"],
                     "drafter_tokens": run["usage"]["drafter"]["total_tokens"], "actor_calls": len(actor), "drafter_calls": len(draft),
                     "mean_actor_api_seconds": statistics.mean(c["api_seconds"] for c in actor) if actor else None,
                     "mean_drafter_api_seconds": statistics.mean(c["api_seconds"] for c in draft) if draft else None,
                     "tool_tokens": run["simulated"]["tool_tokens"], "macro_actions": run["macro_actions"],
                     "ready_reuses": run["ready_reuses"], "wait_reuses": run["wait_reuses"],
                     "draft_calls_completed_during_actor_sleep": progress_during_sleep,
                     "prediction": prediction_metrics(run), "readiness": readiness_metrics(run), "error": run["error"]})
        probes = readiness_audit(run)
        probes.pop("no_gate_or_macro_commits")
        audits.append({**audit_run(run, config["eligible_reference_task_ids"]), **probes, **realtime_audit(run)})
    audit = {key: all(a[key] for a in audits) for key in (audits[0] if audits else {})}
    audit.update(complete_matrix=len(runs) == len(config["modes"]) and {r["mode"] for r in runs} == set(config["modes"]),
                 current_sources_unchanged=source_audit(config),
                 previous_sources_unchanged=all(source_audit(read_json(ROOT / p)) for p in config["previous_configs"]),
                 inputs_unchanged=all(hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == h for p, h in config["input_sha256"].items()))
    summary = {"run_count": len(runs), "real_model_tokens": sum(r["real_tokens"] for r in rows),
               "api_calls": sum(r["actor_calls"] + r["drafter_calls"] for r in rows), "rows": rows, "audit": audit}
    write_json(output / "summary.json", summary)
    lines = ["# Real Flash runs: an actual 5-second sleep per actor call", "",
             "The same 33-step long task, once each in sequential, SA, and SMC. Both roles make real deepseek-v4-flash calls; historical responses are not replayed.",
             "Two threads call the API concurrently. Each returned actor response sleeps for 5 seconds before delivery to the runner, including the final answer. The drafter has no added delay.",
             "Tools execute immediately on isolated state, with results released by a 0.1-second timer. The 10,000 simulated tokens do not enter model context.", "",
             "| Mode | Strict success | Answer wall seconds | Drained wall seconds | Actor calls | Drafter calls | Real model tokens | Macro skips | Simulated tool tokens |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in sorted(rows, key=lambda r: config["modes"].index(r["mode"])):
        lines.append(f"| {r['mode']} | {r['success']} | {r['answer_seconds']:.2f} | {r['drained_seconds']:.2f} | "
                     f"{r['actor_calls']} | {r['drafter_calls']} | {r['real_tokens']:,} | {r['macro_actions']} | {r['tool_tokens']:,} |")
    lines.extend(["", "## Model latency, waits, and predictions", ""])
    for r in rows:
        p = r["prediction"]
        lines.append(f"- {r['mode']}: mean actor API {r['mean_actor_api_seconds']} seconds, mean drafter API {r['mean_drafter_api_seconds']} seconds; "
                     f"actual actor sleep total {r['actor_sleep_seconds']:.2f} seconds; {r['draft_calls_completed_during_actor_sleep']} draft requests issued and completed within actor sleep intervals; "
                     f"same-state first-action agreement {p['first_action_matches']}/{p['tool_pairs']}; usable two-step leads {r['readiness']['usable_two_step_events']}.")
    lines.extend(["", "## Scope and limitations", "",
                  "- This measures real concurrency in a separate experiment runner, not end-to-end production Leader/Worker behavior. Production entry points and permissions are unchanged.",
                  "- Only one task and one run per condition, in fixed sequential→SA→SMC order; these results cannot establish significance or cross-task generalization.",
                  "- Retain the old frozen training macro library, compact references, and 512/128 output limits. Macros are neither recalibrated for this round nor adjusted using its test trajectories.",
                  "- Real tokens include every issued draft request, even if discarded or completed after the official answer. Drained time includes waiting for these requests.",
                  "- This is artificially delayed Flash, not Pro; it cannot establish Pro accuracy, token usage, caching, or cost.",
                  "- Request durations overlap concurrently. Simply summing both roles' API durations or sleeps does not give completion time.",
                  "- Trajectories retain virtual_* field names to reuse audits. In this round they are monotonic wall-clock offsets, not virtual replay times.",
                  "- First-action agreement is not independent accuracy; macro-committed segments cannot prove their own predictions correct.", "", "## Audits", ""])
    lines.extend(f"- {key}: {value}" for key, value in audit.items())
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/smc/long-realtime-sleep5-v5")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.report_only:
        print(json.dumps(report(args.output), indent=2))
        return
    state_path = args.output / "run_state.json"
    if state_path.exists() and read_json(state_path)["status"] == "started":
        raise RuntimeError("Previous paid run has no confirmed final record; inspect usage before restarting")
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY required; no mock fallback")
    base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    task_path = ROOT / "experiments/smc/long-readiness-v3/task.json"
    macro_path = ROOT / "experiments/smc/long-readiness-v3/macros.json"
    task, macros = read_json(task_path), read_json(macro_path)
    references = load_references(ROOT / "experiments/smc/deepseek-v4-flash-v2")
    selected = retrieve_references(task, references)
    sources = [*sorted((ROOT / "examples").glob("smc*.py")), *sorted((ROOT / "agent/speculation").glob("*.py")),
               ROOT / "agent/llm.py", ROOT / "agent/token_budget.py", ROOT / "agent/tools.py"]
    config = {"experiment": "realtime-sleep5-v5", "actor_model": "deepseek-v4-flash", "drafter_model": "deepseek-v4-flash",
              "endpoint_host": urlsplit(base_url).hostname, "endpoint_path": urlsplit(base_url).path,
              "task_id": task["task_id"], "modes": ["sequential", "sa", "smc"], "repeats": 1,
              "actor_sleep_seconds": 5.0, "tool_seconds": .1, "tool_tokens": 10000,
              "actor_output_tokens": 512, "drafter_output_tokens": 128, "thinking": "disabled", "temperature": 0,
              "draft_depth": 4, "max_wait_seconds": 30, "max_steps": 90, "max_model_calls": 200, "max_wall_seconds": 600,
              "max_total_model_tokens": 1000000, "max_tokens_per_run": 600000,
              "gain_gate": False, "macros": "Frozen old training macros; no recalibration",
              "eligible_reference_task_ids": [r["task_id"] for r in references if r["success"]],
              "selected_reference_ids": [r["task_id"] for r in selected],
              "reference_sha256": hashlib.sha256(json.dumps(references, sort_keys=True).encode()).hexdigest(),
              "input_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (task_path, macro_path)},
              "previous_configs": [f"experiments/smc/{name}/config.json" for name in
                                   ("long-virtual-v1", "long-inflight-v2-pilot", "long-readiness-v3", "long-delay-replay-v4")],
              "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    if not all(source_audit(read_json(ROOT / p)) for p in config["previous_configs"]):
        raise ValueError("Earlier experiment source changed; inspect before paid calls")
    if (args.output / "config.json").exists() and read_json(args.output / "config.json") != config:
        raise ValueError("Source/config changed; use a new output directory")
    write_json(args.output / "config.json", config)
    write_json(args.output / "task.json", task)
    write_json(args.output / "macros.json", macros)
    write_json(args.output / "references.json", json.loads(compact_references(selected)))
    if not (args.output / "provenance.json").exists():
        write_json(args.output / "provenance.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
                   "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()})
    existing = [read_json(p) for p in (args.output / "tests").glob("*.json")]
    if any(r["error"] or not r["success"] for r in existing):
        raise RuntimeError("Saved failed condition requires inspection before further paid calls")
    spent = sum(r["budget"]["total_tokens"] for r in existing)
    actor = ExperimentLLM(config["actor_model"], base_url, api_key)
    drafter = ExperimentLLM(config["drafter_model"], base_url, api_key)
    drafter.max_output_tokens = config["drafter_output_tokens"]
    try:
        for mode in config["modes"]:
            path = args.output / "tests" / f"{task['task_id']}-{mode}-1.json"
            if path.exists():
                continue
            allowance = min(config["max_tokens_per_run"], config["max_total_model_tokens"] - spent)
            if allowance < 1:
                raise RuntimeError("Overall paid token budget exhausted")
            write_json(state_path, {"status": "started", "mode": mode, "spent_before": spent,
                                   "started_utc": datetime.now(timezone.utc).isoformat()})
            print(f"START {mode} actor_sleep=5s real_concurrency=true", flush=True)
            env = make_long_environment(task)
            runner = RealtimeRunner(actor, drafter, actor_sleep_seconds=5,
                                    cost=VirtualToolCost(.1, 10000), library=MacroLibrary([Macro(**m) for m in macros]),
                                    max_tokens=allowance, max_wall_seconds=600,
                                    progress=lambda value: print(json.dumps({"progress": value}), flush=True))
            result = runner.run([{"role": "system", "content": LONG_SYSTEM_PROMPT}, {"role": "user", "content": task["prompt"]}],
                                env, mode=mode, references=compact_references(selected) if mode != "sequential" else "")
            result.update(task_id=task["task_id"], family=task["family"], prompt=task["prompt"], repeat=1,
                          reference_task_ids=[r["task_id"] for r in selected] if mode != "sequential" else [],
                          reference_overlap=overlap(result["actions"], references), final_state=env.state,
                          **grade_long(result, env.state))
            write_json(path, result)
            spent += result["budget"]["total_tokens"]
            write_json(state_path, {"status": "recorded", "mode": mode, "spent_after": spent})
            summary = report(args.output)
            print(json.dumps({"complete": mode, "success": result["success"], "seconds": result["answer_wall_seconds"],
                              "real_tokens": result["usage"]["total_tokens"], "macro_actions": result["macro_actions"],
                              "error": result["error"]}), flush=True)
            if result["error"] or not result["success"] or not all(v for k, v in summary["audit"].items() if k != "complete_matrix"):
                raise RuntimeError("Failed condition or audit saved; no further paid calls")
    finally:
        actor._client.close()
        drafter._client.close()
    print(json.dumps({k: v for k, v in report(args.output).items() if k != "rows"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
