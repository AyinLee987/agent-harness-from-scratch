"""Measure real DeepSeek decisions while charging instant tools virtual costs.

Run ``python -m examples.smc_long_experiment --help``. Individual runs are
saved for safe resume. Existing reference traces and macros remain frozen;
none of these five new long tasks can enter the reference set.
"""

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

from agent.speculation import ExecutionMode, Macro, MacroLibrary
from .smc_experiment import ROOT, ExperimentLLM, overlap, read_json, reference_text, retrieve_references, write_json
from .smc_long_tasks import LONG_SYSTEM_PROMPT, build_long_tasks, grade_long, make_long_environment
from .smc_virtual import VirtualRunner, VirtualToolCost


def load_references(directory: Path) -> List[Dict[str, Any]]:
    references = [read_json(path) for path in sorted((directory / "references").glob("*.json"))]
    if (len(references) != 20 or len({t["task_id"] for t in references}) != 20
            or any(t["split"] != "reference" for t in references)):
        raise ValueError("Exactly 20 distinct frozen reference records are required")
    if sum(bool(t["success"]) for t in references) < 2:
        raise ValueError("At least two successful traces are required for retrieval")
    return references


def report(output: Path) -> Dict[str, Any]:
    config = read_json(output / "config.json")
    runs = [read_json(path) for path in sorted((output / "tests").glob("*.json"))]
    summary: Dict[str, Any] = {"run_count": len(runs), "model": config["model"], "modes": {}}
    for mode in ExecutionMode:
        selected = [r for r in runs if r["mode"] == mode.value]
        if not selected:
            continue
        summary["modes"][mode.value] = {
            "runs": len(selected), "goal_successes": sum(r["goal_success"] for r in selected),
            "strict_successes": sum(r["success"] for r in selected),
            "mean_steps": statistics.mean(len(r["actions"]) for r in selected),
            "mean_virtual_seconds": statistics.mean(r["simulated"]["elapsed_seconds"] for r in selected),
            "mean_real_wall_seconds": statistics.mean(r["wall_seconds"] for r in selected),
            "mean_real_model_tokens": statistics.mean(r["usage"]["total_tokens"] for r in selected),
            "mean_simulated_tool_tokens": statistics.mean(r["simulated"]["tool_tokens"] for r in selected),
            "mean_discarded_tool_tokens": statistics.mean(r["simulated"]["discarded_tool_tokens"] for r in selected),
            "anchor_hits": sum(r["anchor_hits"] for r in selected),
            "macro_actions": sum(r["macro_actions"] for r in selected),
        }
    reference_ids = set(config["reference_task_ids"])
    eligible_ids = set(config["eligible_reference_task_ids"])
    audit = {
        "source_hashes_match": all(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
                                   for name, digest in config["source_sha256"].items()),
        "real_usage_reconciles": all(r["usage"]["total_tokens"] == r["budget"]["spent_tokens"] ==
                                     sum(c.get("prompt_tokens", 0) + c.get("completion_tokens", 0) for c in r["calls"]) for r in runs),
        "known_provider_usage": all(not r["usage"]["estimated"] and not r["usage"]["unknown_calls"] for r in runs),
        "simulated_usage_reconciles": all(r["simulated"]["tool_tokens"] ==
                                          r["simulated"]["committed_tool_tokens"] + r["simulated"]["discarded_tool_tokens"] ==
                                          sum(t["simulated_tokens"] for t in r["tools"]) for r in runs),
        "no_early_observations": all(next(t for t in r["tools"] if t["tool_id"] == a["tool_id"])["virtual_end"] <=
                                     a["virtual_committed"] for r in runs for a in r["actions"]),
        "one_commit_per_tool": all(len({a["tool_id"] for a in r["actions"]}) == len(r["actions"]) for r in runs),
        "reference_only_retrieval": all(set(r["reference_task_ids"]) <= eligible_ids and r["task_id"] not in reference_ids for r in runs),
        "actor_has_no_references": all(not any("Reference trajectories" in (m.get("content") or "") for m in c["messages"])
                                       for r in runs for c in r["calls"] if c["role"] == "actor"),
        "trajectory_overlap": all(r["reference_overlap"]["length"] >= 2 for r in runs),
        "long_trajectories": all(len(r["actions"]) >= 30 for r in runs),
        "grades_recompute": all(all(r[k] == v for k, v in grade_long(r, r["final_state"]).items()) for r in runs),
        "complete_five_by_three": len(runs) == 15 and len({(r["task_id"], r["mode"]) for r in runs}) == 15
                                  and {r["task_id"] for r in runs} == {t["task_id"] for t in build_long_tasks()},
    }
    summary["audit"] = audit
    summary["real_model_tokens_total"] = sum(r["usage"]["total_tokens"] for r in runs)
    write_json(output / "summary.json", summary)
    lines = ["# Long-trajectory experiment with immediate tools", "", "Actor / drafting subagent: deepseek-v4-flash, both using real API calls.", "",
             f"Each tool call records an assumed cost of {config['tool_seconds']:g} seconds and {config['tool_tokens']:,} tokens, without waiting or generating those assumed tokens.",
             "Tools still execute local sandbox logic and return short results. All tools, including request selection/completion, use the same cost.", "",
             "## Results (means per mode)", "",
             "| Mode | Completed/runs | Steps | Virtual seconds | Actual runtime seconds | Real model tokens | Simulated tool tokens | Discarded tool tokens | Macro-skipped steps |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for mode, row in summary["modes"].items():
        lines.append(f"| {mode} | {row['goal_successes']}/{row['runs']} | {row['mean_steps']:.1f} | "
                     f"{row['mean_virtual_seconds']:.2f} | {row['mean_real_wall_seconds']:.2f} | "
                     f"{row['mean_real_model_tokens']:,.0f} | {row['mean_simulated_tool_tokens']:,.0f} | "
                     f"{row['mean_discarded_tool_tokens']:,.0f} | {row['macro_actions']} |")
    lines.extend(["", "## Interpretation limits", "",
                  "- Virtual duration comes from discrete-event simulation, not measured end-to-end latency. Model requests are sampled sequentially, then measured latencies are placed on two virtual parallel lanes.",
                  "- Server contention/queueing is not simulated, so these results cannot establish deployed throughput or cache benefits. Actual runtime includes the sequential API requests.",
                  "- Retain the original ready-only policy: accept only completed draft tools, without waiting for running draft tools as anchors.",
                  "- When tools are slow and both model roles have similar speeds, the actor may return before drafts finish, causing frequent draft cancellation, no macro skips, and higher costs.",
                  "- Started tools are charged in full with no cancellation refund. Discarded branches count toward total simulated tool cost; reused results are not charged again.",
                  "- Reuse 20 frozen short reference trajectories and 10 macros, retrieving at most two references per drafter call. No extra offline model calls or training on long test trajectories.",
                  f"- Of the original 20 records, {len(eligible_ids)} passed strict scoring. Retrieve only these successes without changing old scores. Plan changes lack strictly successful same-type references, a coverage limit of the existing library.",
                  "- Long trajectories retain the full current-task history. Assumed 10k tool tokens are not 10k tokens of context text; this is not a long-text context stress test.",
                  "- Small exploratory study with one run per task/mode; no repeated trials or statistical-significance tests.", "", "## Per-task results", "",
                  "| Task | Mode | Steps | Business completion | Strict workflow | Consecutive steps overlapping references | Error |", "|---|---|---:|---|---|---:|---|"])
    for run in runs:
        lines.append(f"| {run['task_id']} | {run['mode']} | {len(run['actions'])} | {run['goal_success']} | "
                     f"{run['success']} | {run['reference_overlap']['length']} | {run['error'] or ''} |")
    lines.extend(["", "## Audits", ""] + [f"- {name}: {passed}" for name, passed in audit.items()])
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/smc/long-virtual-v1")
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "experiments/smc/deepseek-v4-flash-v2")
    parser.add_argument("--tool-seconds", type=float, default=30)
    parser.add_argument("--tool-tokens", type=int, default=10_000)
    parser.add_argument("--limit", type=int, default=5, help="First N of the five held-out long tasks")
    parser.add_argument("--modes", nargs="+", choices=[m.value for m in ExecutionMode], default=[m.value for m in ExecutionMode])
    parser.add_argument("--max-total-model-tokens", type=int, default=12_000_000)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.report_only:
        print(json.dumps(report(args.output), indent=2))
        return
    if not 1 <= args.limit <= 5 or args.max_total_model_tokens < 1:
        parser.error("limit must be 1..5 and token limit must be positive")
    cost = VirtualToolCost(args.tool_seconds, args.tool_tokens)
    tasks = build_long_tasks()
    references = load_references(args.reference_dir)
    macros = read_json(args.reference_dir / "macros.json")
    source_files = [*sorted((ROOT / "examples").glob("smc*.py")), *sorted((ROOT / "agent/speculation").glob("*.py")),
                    ROOT / "agent/llm.py", ROOT / "agent/token_budget.py", ROOT / "agent/tools.py"]
    config = {"model": "deepseek-v4-flash", "tool_seconds": cost.seconds, "tool_tokens": cost.tokens,
              "max_total_model_tokens": args.max_total_model_tokens, "max_model_tokens_per_run": 1_500_000,
              "max_steps": 90, "max_model_calls": 200, "max_wall_seconds": 600, "draft_depth": 4,
              "temperature": 0, "thinking": "disabled", "max_output_tokens": 512, "retrieval_limit": 2,
              "policy": "ready-only", "timing": "serial live model samples, virtual parallel lanes, instant tool stubs",
              "reference_task_ids": [t["task_id"] for t in references],
              "eligible_reference_task_ids": [t["task_id"] for t in references if t["success"]],
              "reference_sha256": hashlib.sha256(json.dumps(references, sort_keys=True).encode()).hexdigest(),
              "macros_sha256": hashlib.sha256(json.dumps(macros, sort_keys=True).encode()).hexdigest(),
              "tasks_sha256": hashlib.sha256(json.dumps(tasks, sort_keys=True).encode()).hexdigest(),
              "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files}}
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "config.json").exists() and read_json(args.output / "config.json") != config:
        raise ValueError("Configuration/source changed; use a new output directory")
    write_json(args.output / "config.json", config)
    write_json(args.output / "tasks.json", tasks)
    write_json(args.output / "macros.json", macros)
    if not (args.output / "provenance.json").exists():
        write_json(args.output / "provenance.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
                   "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                   "git_status": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
                   "reference_directory": str(args.reference_dir.resolve())})
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is required; no fake decision fallback")
    base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    actor = ExperimentLLM(config["model"], base_url, api_key)
    drafter = ExperimentLLM(config["model"], base_url, api_key)
    spent = sum(read_json(p)["budget"]["spent_tokens"] + read_json(p)["budget"]["uncertain_tokens"]
                for p in (args.output / "tests").glob("*.json"))
    for index, task in enumerate(tasks[:args.limit]):
        # Rotate paired order to reduce a systematic first-mode cache/order bias.
        modes = args.modes[index % len(args.modes):] + args.modes[:index % len(args.modes)]
        for mode in modes:
            path = args.output / "tests" / f"{task['task_id']}-{mode}.json"
            if path.exists():
                continue
            if spent >= args.max_total_model_tokens:
                raise RuntimeError("Overall real model token budget exhausted")
            selected = retrieve_references(task, references) if mode != "sequential" else []
            environment = make_long_environment(task)
            runner = VirtualRunner(actor, drafter, cost=cost, library=MacroLibrary([Macro(**m) for m in macros]),
                                   max_tokens=min(1_500_000, args.max_total_model_tokens - spent))
            print(f"START {task['task_id']} {mode}", flush=True)
            result = runner.run([{"role": "system", "content": LONG_SYSTEM_PROMPT}, {"role": "user", "content": task["prompt"]}],
                                environment, mode=ExecutionMode(mode), references=reference_text(selected) if selected else "")
            result.update(task_id=task["task_id"], family=task["family"], prompt=task["prompt"],
                          reference_task_ids=[r["task_id"] for r in selected], final_state=environment.state,
                          reference_overlap=overlap(result["actions"], references), **grade_long(result, environment.state))
            write_json(path, result)
            spent += result["budget"]["spent_tokens"] + result["budget"]["uncertain_tokens"]
            print(json.dumps({"task": task["task_id"], "mode": mode, "goal_success": result["goal_success"],
                              "steps": len(result["actions"]), "wall_seconds": result["wall_seconds"],
                              "virtual_seconds": result["simulated"]["elapsed_seconds"],
                              "real_tokens": result["usage"]["total_tokens"], "error": result["error"]}), flush=True)
            report(args.output)
            if result["error"]:
                raise RuntimeError("Run failed and was saved; inspect it before starting more paid calls")
    print(json.dumps(report(args.output), indent=2), flush=True)


if __name__ == "__main__":
    main()
