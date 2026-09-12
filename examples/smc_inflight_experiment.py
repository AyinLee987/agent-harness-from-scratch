"""Run a bounded, resumable v2 pilot before spending on a larger test matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from agent.speculation import ExecutionMode, Macro, MacroLibrary
from .smc_experiment import ROOT, ExperimentLLM, overlap, read_json, retrieve_references, write_json
from .smc_inflight import GainPolicy, InflightRunner, compact_references
from .smc_inflight_report import report
from .smc_long_experiment import load_references
from .smc_long_tasks import LONG_SYSTEM_PROMPT, build_long_tasks, grade_long, make_long_environment
from .smc_virtual import VirtualToolCost


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/smc/long-inflight-v2-pilot")
    parser.add_argument("--reference-dir", type=Path, default=ROOT / "experiments/smc/deepseek-v4-flash-v2")
    parser.add_argument("--tool-seconds", nargs="+", type=float, default=[.1, 30.0])
    parser.add_argument("--tool-tokens", type=int, default=10_000)
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--modes", nargs="+", choices=[m.value for m in ExecutionMode], default=[m.value for m in ExecutionMode])
    parser.add_argument("--max-total-model-tokens", type=int, default=2_500_000)
    parser.add_argument("--max-wait-seconds", type=float, default=30.0)
    parser.add_argument("--no-gate", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.report_only:
        print(json.dumps(report(args.output), indent=2))
        return
    if not 1 <= args.limit <= 5 or args.max_total_model_tokens < 1:
        parser.error("limit must be 1..5 and token limit positive")
    if len(set(args.tool_seconds)) != len(args.tool_seconds) or len(set(args.modes)) != len(args.modes):
        parser.error("Repeated cost/mode entries are not allowed")
    costs = [VirtualToolCost(s, args.tool_tokens) for s in args.tool_seconds]
    policy = GainPolicy(enabled=not args.no_gate)
    # Validate waiting limits before constructing clients or creating artifacts.
    if not math.isfinite(args.max_wait_seconds) or args.max_wait_seconds < 0:
        parser.error("max-wait-seconds must be finite and nonnegative")
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
    base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    endpoint = urlsplit(base_url)
    tasks = build_long_tasks()[:args.limit]
    references = load_references(args.reference_dir)
    macros = read_json(args.reference_dir / "macros.json")
    sources = [*sorted((ROOT / "examples").glob("smc*.py")), *sorted((ROOT / "agent/speculation").glob("*.py")),
               ROOT / "agent/llm.py", ROOT / "agent/token_budget.py", ROOT / "agent/tools.py"]
    config = {"model": "deepseek-v4-flash", "endpoint_host": endpoint.hostname, "endpoint_path": endpoint.path,
              "policy": "inflight-v2", "gain_policy": asdict(policy), "max_wait_seconds": args.max_wait_seconds,
              "tool_seconds": args.tool_seconds, "tool_tokens": args.tool_tokens, "modes": args.modes,
              "task_ids": [t["task_id"] for t in tasks], "tasks_sha256": digest(tasks),
              "temperature": 0, "thinking": "disabled", "actor_output_tokens": 512, "drafter_output_tokens": 128,
              "retrieval_limit": 2, "reference_format": "normalized action templates; no old observations",
              "max_steps": 90, "max_model_calls": 200, "max_wall_seconds": 600, "draft_depth": 4,
              "max_total_model_tokens": args.max_total_model_tokens, "max_model_tokens_per_run": 1_500_000,
              "reference_task_ids": [t["task_id"] for t in references],
              "eligible_reference_task_ids": [t["task_id"] for t in references if t["success"]],
              "reference_sha256": digest(references), "macros_sha256": digest(macros),
              "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "config.json").exists() and read_json(args.output / "config.json") != config:
        raise ValueError("Source/config changed; use a fresh output directory")
    write_json(args.output / "config.json", config)
    write_json(args.output / "tasks.json", tasks)
    write_json(args.output / "macros.json", macros)
    if not (args.output / "provenance.json").exists():
        write_json(args.output / "provenance.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
                   "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                   "git_status": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
                   "reference_directory": str(args.reference_dir.resolve())})
    existing = [read_json(p) for p in (args.output / "tests").glob("*.json")]
    if any(r["error"] for r in existing):
        raise RuntimeError("A saved run failed; inspect it and use a fresh output directory")
    spent = sum(r["budget"]["spent_tokens"] + r["budget"]["uncertain_tokens"] for r in existing)
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY required; no simulated model fallback")
    actor = ExperimentLLM(config["model"], base_url, api_key)
    drafter = ExperimentLLM(config["model"], base_url, api_key)
    drafter.max_output_tokens = config["drafter_output_tokens"]
    try:
        for cost_index, cost in enumerate(costs):
            for task_index, task in enumerate(tasks):
                offset = (cost_index + task_index) % len(args.modes)
                for mode in args.modes[offset:] + args.modes[:offset]:
                    path = args.output / "tests" / f"{task['task_id']}-{cost.seconds:g}s-{mode}.json"
                    if path.exists():
                        continue
                    if spent >= args.max_total_model_tokens:
                        raise RuntimeError("Overall real token budget exhausted")
                    selected = retrieve_references(task, references) if mode != "sequential" else []
                    env = make_long_environment(task)
                    runner = InflightRunner(actor, drafter, cost=cost, gain_policy=policy, max_wait_seconds=args.max_wait_seconds,
                                            library=MacroLibrary([Macro(**m) for m in macros]),
                                            max_tokens=min(config["max_model_tokens_per_run"], args.max_total_model_tokens - spent))
                    print(f"START {task['task_id']} {cost.seconds:g}s {mode}", flush=True)
                    result = runner.run([{"role": "system", "content": LONG_SYSTEM_PROMPT},
                                         {"role": "user", "content": task["prompt"]}], env,
                                        mode=ExecutionMode(mode), references=compact_references(selected) if selected else "")
                    result.update(task_id=task["task_id"], family=task["family"], prompt=task["prompt"], tool_seconds=cost.seconds,
                                  reference_task_ids=[r["task_id"] for r in selected], final_state=env.state,
                                  reference_overlap=overlap(result["actions"], references), **grade_long(result, env.state))
                    write_json(path, result)
                    spent += result["budget"]["spent_tokens"] + result["budget"]["uncertain_tokens"]
                    print(json.dumps({"mode": mode, "tool_seconds": cost.seconds, "success": result["success"],
                                      "virtual_seconds": result["simulated"]["elapsed_seconds"], "wall_seconds": result["wall_seconds"],
                                      "real_tokens": result["usage"]["total_tokens"], "wait_reuses": result["wait_reuses"],
                                      "macro_actions": result["macro_actions"], "error": result["error"]}), flush=True)
                    report(args.output)
                    if result["error"]:
                        raise RuntimeError("Failed run saved; stopping further paid requests")
        print(json.dumps({"audit": report(args.output)["audit"], "output": str(args.output)}, indent=2), flush=True)
    finally:
        actor._client.close()
        drafter._client.close()


if __name__ == "__main__":
    main()
