"""Run a zero-network latency sensitivity sweep over the existing v3 traces."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from agent.speculation import ExecutionMode, Macro, MacroLibrary
from .smc_delay_replay import DelayReplayRunner, prompt_key, source_references, zero_delay_matches
from .smc_experiment import ROOT, read_json, write_json
from .smc_inflight_report import action_key
from .smc_long_tasks import grade_long, make_long_environment
from .smc_readiness import readiness_metrics
from .smc_readiness_experiment import source_audit
from .smc_virtual import VirtualToolCost


def replay_audit(result: Dict[str, Any], source: Dict[str, Any]) -> Dict[str, bool]:
    calls = {c["request_id"]: c for c in source["calls"]}
    tools = {t["tool_id"]: t for t in result["tools"]}
    backed = all(c["source_request_id"] in calls and c["role"] == calls[c["source_request_id"]]["role"]
                 and prompt_key(c["messages"], c["input_state_hash"]) == c["source_prompt_key"] ==
                 prompt_key(calls[c["source_request_id"]]["messages"], calls[c["source_request_id"]]["input_state_hash"])
                 and c["response"] == calls[c["source_request_id"]]["response"] for c in result["calls"])
    return {
        "all_responses_backed_by_same_role_state_prompt": backed,
        "no_live_api_calls_or_tokens": result["new_api_calls"] == result["new_real_model_tokens"] == 0,
        "recorded_token_proxy_reconciles": result["usage"]["total_tokens"] == result["budget"]["spent_tokens"] == sum(
            c["prompt_tokens"] + c["completion_tokens"] for c in result["calls"]),
        "uniform_actor_delay": all(abs(c["virtual_end"] - c["virtual_start"] - c["recorded_model_seconds"] -
                                        (result["actor_delay"] if c["role"] == "actor" else 0)) < 1e-8 for c in result["calls"]),
        "no_future_tool_commit": all(tools[a["tool_id"]]["virtual_end"] <= a["virtual_committed"] for a in result["actions"]),
        "one_commit_per_tool": len({a["tool_id"] for a in result["actions"]}) == len(result["actions"]),
        "tool_cost_reconciles": result["simulated"]["tool_tokens"] == sum(t["simulated_tokens"] for t in result["tools"]),
        "no_low_gain_gate": not result["gate_events"],
    }


def report(output: Path) -> Dict[str, Any]:
    config = read_json(output / "config.json")
    runs = [read_json(p) for p in sorted((output / "tests").glob("*.json"))]
    expected = {(s, d, m) for s in config["source_ids"] for d in config["delays"] for m in config["modes"]}
    actual = {(r["source_id"], r["actor_delay"], r["mode"]) for r in runs}
    complete = [r for r in runs if r["error"] is None]
    balanced = [s for s in config["source_ids"] if all(any(r["source_id"] == s and r["actor_delay"] == d and r["mode"] == m
                for r in complete) for d in config["delays"] for m in config["modes"])]
    aggregate = []
    for delay in config["delays"]:
        for mode in config["modes"]:
            rows = [r for r in complete if r["source_id"] in balanced and r["actor_delay"] == delay and r["mode"] == mode]
            if not rows:
                continue
            aggregate.append({"actor_delay": delay, "mode": mode, "paired_sources": len(rows),
                              "virtual_seconds": statistics.mean(r["simulated"]["elapsed_seconds"] for r in rows),
                              "token_proxy": statistics.mean(r["usage"]["total_tokens"] for r in rows),
                              "actor_calls": statistics.mean(r["usage"]["actor"]["calls"] for r in rows),
                              "drafter_calls": statistics.mean(r["usage"]["drafter"]["calls"] for r in rows),
                              "macro_actions": statistics.mean(r["macro_actions"] for r in rows),
                              "tool_tokens": statistics.mean(r["simulated"]["tool_tokens"] for r in rows),
                              "ready_two_step_events": statistics.mean(readiness_metrics(r)["usable_two_step_events"] for r in rows)})
    audit = {key: all(r["replay_audit"][key] for r in runs) for key in (runs[0]["replay_audit"] if runs else {})}
    audit.update(all_scenarios_recorded=actual == expected and len(runs) == len(expected),
                 zero_delay_original_reproduced=all(r["zero_delay_source_matches"] for r in runs if r["mode"] == "sa" and r["actor_delay"] == 0)
                    and sum(r["mode"] == "sa" and r["actor_delay"] == 0 for r in runs) == len(config["source_ids"]),
                 own_sources_unchanged=source_audit(config),
                 input_artifacts_unchanged=all(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == value
                                               for name, value in config["input_sha256"].items()),
                 previous_sources_unchanged=source_audit(read_json(ROOT / config["input_config"])))
    summary = {"scenario_count": len(runs), "complete_count": len(complete),
               "data_gaps": [{"source_id": r["source_id"], "delay": r["actor_delay"], "mode": r["mode"], "gap": r["replay_gap"]}
                             for r in runs if r["replay_gap"]],
               "balanced_source_ids": balanced, "aggregate": aggregate, "audit": audit,
               "new_api_calls": 0, "new_real_model_tokens": 0,
               "recorded_future_preserved_complete_runs": sum(r["recorded_future_preserved"] for r in complete)}
    write_json(output / "summary.json", summary)
    lines = ["# Actor latency sensitivity: offline replay of recorded data", "",
             "This round adds 0 model API calls and 0 real model tokens. It neither reruns Flash/Pro nor measures a concurrent deployment.",
             "Fixed inputs are actor/drafter responses and latencies from each of three v3 continuous-drafting trajectories. Sequential mode uses actor data from the same source, removing cross-run sampling differences.",
             "Add 0/1/2/4 seconds to every actor call in all modes. Drafter latency stays unchanged; tools still record 0.1 seconds and 10,000 tokens each.",
             "SMC uses the old frozen macro library for a scheduling counterfactual with fixed decisions. Macros are neither relabeled nor changed using test data.", "",
             f"Complete replays: {len(complete)}/{len(runs)}. The main table consistently uses {len(balanced)} sources covering every delay/mode: {', '.join(balanced)}.", "",
             "| Extra seconds per actor call | Mode | Virtual total seconds | Estimated historical tokens | Actor calls | Actions skipped by macros | Two-step lead events |",
             "|---:|---|---:|---:|---:|---:|---:|"]
    for r in aggregate:
        lines.append(f"| {r['actor_delay']:g} | {r['mode']} | {r['virtual_seconds']:.2f} | {r['token_proxy']:,.0f} | "
                     f"{r['actor_calls']:.1f} | {r['macro_actions']:.1f} | {r['ready_two_step_events']:.1f} |")
    lines.extend(["", "## Strict replay limits", "",
                  "- Match only the same role, state fingerprint, and normalized prompt. Tool-call ID differences and insertion positions of unchanged system messages are ignored; content must still match.",
                  "- This normalization assumes a fixed response; it does not claim that a real model always returns the same answer after position changes.",
                  "- Do not borrow responses across roles/repeats or generate unseen responses. Missing states immediately record ReplayGap; this is not an actual model failure.",
                  "- Incomplete replays retain their full prefix but are excluded from completion-time means. The main table uses the same common source set across all conditions.",
                  "- The token column is a counterfactual sum of selected historical request usage, not new billing or predicted Pro usage/pricing. Caching and server contention are not modeled.",
                  "- Added latency includes the final-answer request. A macro that skips an actor request also skips its assumed extra delay.",
                  "- All tools still execute in isolated in-memory environments with state checks. Model decisions are fixed, so matching final states cannot establish real Pro success rates.", "", "## Data gaps", ""])
    if summary["data_gaps"]:
        lines.extend(f"- {g['source_id']} / +{g['delay']:g}s / {g['mode']}: Missing recorded response for {g['gap']['role']}." for g in summary["data_gaps"])
    else:
        lines.append("None.")
    lines.extend(["", "## Audits", ""])
    lines.extend(f"- {key}: {value}" for key, value in audit.items())
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "experiments/smc/long-readiness-v3")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/smc/long-delay-replay-v4")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.report_only:
        print(json.dumps(report(args.output), indent=2))
        return
    source_config = read_json(args.input / "config.json")
    if not source_audit(source_config):
        raise ValueError("Original v3 source hashes changed; replay contract needs review")
    paths = sorted((args.input / "tests").glob("*-sa-*.json"))
    if len(paths) != 3:
        raise ValueError("This bounded sensitivity sweep requires the three v3 SA traces")
    task, macros = read_json(args.input / "task.json"), read_json(args.input / "macros.json")
    inputs = [*paths, args.input / "config.json", args.input / "task.json", args.input / "macros.json"]
    sources = [*sorted((ROOT / "examples").glob("smc*.py")), *sorted((ROOT / "agent/speculation").glob("*.py")),
               ROOT / "agent/llm.py", ROOT / "agent/token_budget.py", ROOT / "agent/tools.py"]
    config = {"experiment": "fixed-policy-delay-replay-v4", "new_api_calls": 0,
              "delays": [0, 1, 2, 4], "modes": [m.value for m in ExecutionMode],
              "source_ids": [p.stem for p in paths], "tool_seconds": .1, "tool_tokens": 10000,
              "max_steps": 90, "max_model_calls": 200, "token_proxy_budget": 1500000,
              "max_wait_seconds": 30, "gain_gate": False, "draft_depth": 4,
              "input_config": str((args.input / "config.json").relative_to(ROOT)),
              "input_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
              "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    if (args.output / "config.json").exists() and read_json(args.output / "config.json") != config:
        raise ValueError("Source or input changed; use a fresh output directory")
    write_json(args.output / "config.json", config)
    if not (args.output / "provenance.json").exists():
        write_json(args.output / "provenance.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
                   "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                   "input": str(args.input.resolve()), "note": "Strict within-source replay; no provider clients constructed"})
    for path in paths:
        source = read_json(path)
        if source["error"] or not source["success"]:
            raise ValueError("Source must be a complete successful real run")
        initial = next(c["messages"] for c in source["calls"] if c["role"] == "actor")
        for delay in config["delays"]:
            for mode in config["modes"]:
                destination = args.output / "tests" / f"{path.stem}-plus{delay}-{mode}.json"
                if destination.exists():
                    continue
                env = make_long_environment(task)
                runner = DelayReplayRunner(source, actor_delay=delay, cost=VirtualToolCost(.1, 10000),
                                           library=MacroLibrary([Macro(**m) for m in macros]))
                result = runner.run(initial, env, mode=mode, references=source_references(source))
                result.update(task_id=task["task_id"], source_id=path.stem, family=task["family"], final_state=env.state,
                              zero_delay_source_matches=zero_delay_matches(result, source) if mode == "sa" and delay == 0 else None,
                              **grade_long(result, env.state))
                result["recorded_future_preserved"] = (result["error"] is None and env.state == source["final_state"]
                    and [action_key(a) for a in result["actions"]] == [action_key(a) for a in source["actions"]]
                    and [a["observation"] for a in result["actions"]] == [a["observation"] for a in source["actions"]])
                result["replay_audit"] = replay_audit(result, source)
                write_json(destination, result)
                print(json.dumps({"source": path.stem, "delay": delay, "mode": mode,
                                  "virtual_seconds": result["simulated"]["elapsed_seconds"] if not result["error"] else None,
                                  "actor_calls": result["usage"]["actor"]["calls"], "macro_actions": result["macro_actions"],
                                  "gap": result["replay_gap"] is not None, "error": result["error"]}), flush=True)
                if result["error"] and result["replay_gap"] is None:
                    raise RuntimeError("Unexpected replay error saved; inspect before continuing")
    summary = report(args.output)
    print(json.dumps({key: value for key, value in summary.items() if key != "data_gaps"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
