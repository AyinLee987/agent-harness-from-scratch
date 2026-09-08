"""Collect real traces, freeze a macro library, and compare three runtimes.

Run with ``python -m examples.smc_experiment --help``. Completed units are
saved individually so interrupted paid runs can resume. Test tasks never
contribute reference prompts, labels, or macro selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent.llm import BaseLLM, LLMResponse, ToolCall, Usage, parse_tool_arguments
from agent.speculation import ExecutionMode, Macro, MacroLibrary, SpeculativeRunner, normalize_actions
from agent.speculation.runtime import append_observation
from .smc_tasks import SYSTEM_PROMPT, build_tasks, grade, make_environment


ROOT = Path(__file__).resolve().parents[1]


class ExperimentLLM(BaseLLM):
    """One measured, non-streaming request; provider retries are disabled."""

    def __init__(self, model: str, base_url: str, api_key: str) -> None:
        from openai import OpenAI
        self.model = model
        self.max_output_tokens = 512
        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=30.0, max_retries=0)

    def chat(self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None) -> LLMResponse:
        return self.chat_with_budget(messages, tools, max_output_tokens=self.max_output_tokens)

    def chat_with_budget(
        self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None, *,
        max_output_tokens: int,
    ) -> LLMResponse:
        kwargs: Dict[str, Any] = dict(model=self.model, messages=messages, temperature=0,
                                     max_tokens=min(max_output_tokens, self.max_output_tokens),
                                     extra_body={"thinking": {"type": "disabled"}})
        if tools:
            kwargs.update(tools=tools, tool_choice="auto")
        response = self._client.chat.completions.create(**kwargs)
        message = response.choices[0].message
        block = response.usage
        usage = Usage(getattr(block, "prompt_tokens", 0), getattr(block, "completion_tokens", 0))
        usage.cached_tokens = getattr(block, "prompt_cache_hit_tokens", 0)
        return LLMResponse(content=message.content, usage=usage,
                           tool_calls=[ToolCall(c.id, c.function.name, parse_tool_arguments(c.function.arguments))
                                       for c in message.tool_calls or []])

    def embed(self, text: str) -> List[float]:
        raise NotImplementedError("This experiment does not use embeddings")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def messages_for(task: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": task["prompt"]}]


def retrieve_references(task: Dict[str, Any], traces: List[Dict[str, Any]], limit: int = 2) -> List[Dict[str, Any]]:
    words = set(re.findall(r"[a-z]+", task["prompt"].lower()))
    eligible = [t for t in traces if t["task_id"] != task["task_id"] and t["success"] and t["split"] == "reference"]
    def rank(trace: Dict[str, Any]) -> Any:
        tokens = set(re.findall(r"[a-z]+", trace["prompt"].lower()))
        return (-len(words & tokens) / max(1, len(words | tokens)), trace["task_id"])
    return sorted(eligible, key=rank)[:limit]


def reference_text(traces: List[Dict[str, Any]]) -> str:
    return json.dumps([{"task_id": t["task_id"], "user": t["prompt"],
                        "trajectory": [{k: a[k] for k in ("name", "arguments", "observation")} for a in t["actions"]]}
                       for t in traces], ensure_ascii=False, separators=(",", ":"))


def run_task(task: Dict[str, Any], runner: SpeculativeRunner, mode: ExecutionMode,
             references: List[Dict[str, Any]]) -> Dict[str, Any]:
    environment = make_environment(task)
    result = runner.run(messages_for(task), environment, mode=mode, references=reference_text(references) if references else "")
    success, reasons = grade(task, result, environment.state)
    return {**task, **result, "success": success, "grade_reasons": reasons,
            "reference_task_ids": [t["task_id"] for t in references], "final_state": environment.state}


def overlap(actions: List[Dict[str, Any]], references: List[Dict[str, Any]]) -> Dict[str, Any]:
    best = {"length": 0, "reference_task_id": None, "test_start": None, "reference_start": None, "tools": []}
    for trace in references:
        other = trace["actions"]
        for left in range(len(actions)):
            for right in range(len(other)):
                for length in range(best["length"] + 1, min(len(actions) - left, len(other) - right) + 1):
                    if normalize_actions(actions[left:left + length]) == normalize_actions(other[right:right + length]):
                        best = {"length": length, "reference_task_id": trace["task_id"], "test_start": left,
                                "reference_start": right, "tools": [a["name"] for a in actions[left:left + length]]}
    return best


def summarize(output: Path) -> Dict[str, Any]:
    references = [read_json(p) for p in sorted((output / "references").glob("*.json"))]
    labels = [read_json(p) for p in sorted((output / "labels").glob("*.json"))]
    runs = [read_json(p) for p in sorted((output / "tests").glob("*.json"))]
    summary: Dict[str, Any] = {"reference_count": len(references), "reference_successes": sum(t["success"] for t in references),
                               "label_count": len(labels), "test_run_count": len(runs), "modes": {}, "overlap": []}
    for mode in ExecutionMode:
        items = [r for r in runs if r["mode"] == mode.value]
        if not items:
            continue
        summary["modes"][mode.value] = {
            "runs": len(items), "successes": sum(r["success"] for r in items),
            "wall_mean_seconds": statistics.mean(r["wall_seconds"] for r in items),
            "wall_median_seconds": statistics.median(r["wall_seconds"] for r in items),
            "answer_mean_seconds": statistics.mean(r["answer_seconds"] for r in items),
            "total_tokens": sum(r["usage"]["total_tokens"] for r in items),
            "actor_tokens": sum(r["usage"]["actor"]["total_tokens"] for r in items),
            "drafter_tokens": sum(r["usage"]["drafter"]["total_tokens"] for r in items),
            "discarded_draft_tokens": sum(r["usage"]["discarded_draft_tokens"] for r in items),
            "actor_calls": sum(r["usage"]["actor"]["calls"] for r in items),
            "drafter_calls": sum(r["usage"]["drafter"]["calls"] for r in items),
            "skipped_actor_calls": sum(r["skipped_actor_calls"] for r in items),
            "anchor_hits": sum(r["anchor_hits"] for r in items),
            "unknown_calls": sum(r["usage"]["unknown_calls"] for r in items),
        }
    for run in runs:
        if run["mode"] == "sequential":
            summary["overlap"].append({"task_id": run["task_id"], **overlap(run["actions"], references)})
    offline = references + [label["run"] for label in labels]
    summary["offline"] = {"total_tokens": sum(r["usage"]["total_tokens"] for r in offline),
                           "summed_wall_seconds": sum(r["wall_seconds"] for r in offline),
                           "reference_tokens": sum(r["usage"]["total_tokens"] for r in references),
                           "label_tokens": sum(x["run"]["usage"]["total_tokens"] for x in labels)}
    seq = summary["modes"].get("sequential")
    if seq:
        for stats in summary["modes"].values():
            stats["latency_change_percent"] = 100 * (stats["wall_mean_seconds"] / seq["wall_mean_seconds"] - 1)
            stats["token_change_percent"] = 100 * ((stats["total_tokens"] / stats["runs"]) /
                                                   (seq["total_tokens"] / seq["runs"]) - 1)
    write_json(output / "summary.json", summary)
    import csv
    with (output / "runs.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["task_id", "mode", "repeat", "success", "wall_seconds", "answer_seconds", "actor_tokens",
                         "drafter_tokens", "total_tokens", "discarded_draft_tokens", "skipped_actor_calls", "anchor_hits"])
        for run in runs:
            writer.writerow([run["task_id"], run["mode"], run["repeat"], run["success"], run["wall_seconds"], run["answer_seconds"],
                             run["usage"]["actor"]["total_tokens"], run["usage"]["drafter"]["total_tokens"],
                             run["usage"]["total_tokens"], run["usage"]["discarded_draft_tokens"],
                             run["skipped_actor_calls"], run["anchor_hits"]])
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["all", "references", "label", "evaluate", "report"], default="all")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments" / "smc" / "deepseek-v4-flash-v2")
    parser.add_argument("--model", default="deepseek-v4-flash", help="Both actor and drafter use this same model")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--limit", type=int, help="Limit reference tasks for a pilot; omitted for all 20")
    args = parser.parse_args()
    if args.repeats < 1 or (args.limit is not None and args.limit < 1):
        parser.error("repeats and limit must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.phase == "report":
        print(json.dumps(summarize(output), ensure_ascii=False, indent=2))
        return
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
    base_url = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is required; no mock fallback for measured experiments")
    tasks = build_tasks()
    config = {"model": args.model, "actor_model": args.model, "drafter_model": args.model,
              "base_url": base_url, "temperature": 0, "thinking": "disabled", "max_output_tokens": 512,
              "draft_depth": 4, "min_skipped": 1, "min_support": 3, "threshold": 0.5, "delta": 0.1,
              "max_steps": 20, "max_tokens_per_task": 150000, "max_seconds_per_task": 180,
              "label_start": 2, "retrieval_limit": 2, "artificial_tool_delay_seconds": 0,
              "tasks_sha256": hashlib.sha256(json.dumps(tasks, sort_keys=True).encode()).hexdigest(),
              "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in [Path(__file__).resolve(), ROOT / "examples" / "smc_tasks.py",
                                             *sorted((ROOT / "agent" / "speculation").glob("*.py"))]}}
    config_path = output / "config.json"
    if config_path.exists() and read_json(config_path) != config:
        raise RuntimeError("Configuration/source changed; use a fresh output directory to avoid mixing runs")
    write_json(config_path, config)
    if not (output / "provenance.json").exists():
        write_json(output / "provenance.json", {
            "created_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
            "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "git_status": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
            "note": "Direct experiment in the existing dirty worktree; source hashes recorded in config.json",
        })
    write_json(output / "tasks.json", tasks)
    actor = ExperimentLLM(args.model, base_url, api_key)
    drafter = ExperimentLLM(args.model, base_url, api_key)
    if args.phase in ("all", "references"):
        reference_tasks = [t for t in tasks if t["split"] == "reference"]
        for index, task in enumerate(reference_tasks[:args.limit]):
            path = output / "references" / (task["task_id"] + ".json")
            if path.exists():
                continue
            result = run_task(task, SpeculativeRunner(actor), ExecutionMode.SEQUENTIAL, [])
            write_json(path, result)
            print(f"reference {index + 1}/{len(reference_tasks)} {task['task_id']} success={result['success']} "
                  f"seconds={result['wall_seconds']:.2f} tokens={result['usage']['total_tokens']}", flush=True)
    references = [read_json(p) for p in sorted((output / "references").glob("*.json"))]
    if args.phase in ("all", "label"):
        for trace in references:
            if not trace["success"]:
                continue
            task = next(t for t in tasks if t["task_id"] == trace["task_id"])
            path = output / "labels" / (task["task_id"] + ".json")
            if path.exists():
                continue
            start = config["label_start"]
            history = messages_for(task)
            environment = make_environment(task)
            for index, action in enumerate(trace["actions"][:start]):
                call = ToolCall(f"prefix-{index}", action["name"], action["arguments"])
                observation = environment.execute(call)
                if observation != action["observation"]:
                    raise RuntimeError("Reference replay diverged")
                append_observation(history, call, observation)
            retrieved = retrieve_references(task, references)
            history[0]["content"] += "\n\nReference trajectories from other tasks (adapt IDs; follow actual observations):\n" + reference_text(retrieved)
            run = SpeculativeRunner(drafter, max_steps=4).run(history, environment)
            label = {"task_id": task["task_id"], "start": start, "reference": trace["actions"][start:start + 4],
                     "predicted": run["actions"], "reference_task_ids": [r["task_id"] for r in retrieved], "run": run}
            write_json(path, label)
            print(f"label {task['task_id']} actions={len(run['actions'])} tokens={run['usage']['total_tokens']}", flush=True)
        labels = [read_json(p) for p in sorted((output / "labels").glob("*.json"))]
        library = MacroLibrary.mine(references, labels)
        write_json(output / "macros.json", [m.to_dict() for m in library.macros])
        print(f"Retained {len(library.macros)} macros; library frozen before evaluation", flush=True)
    if args.phase in ("all", "evaluate"):
        if len(references) != 20:
            raise RuntimeError("Evaluation requires all 20 reference tasks")
        library = MacroLibrary([Macro(**m) for m in read_json(output / "macros.json")])
        runner = SpeculativeRunner(actor, drafter, library=library)
        test_tasks = [t for t in tasks if t["split"] == "test"]
        for repeat in range(args.repeats):
            for index, task in enumerate(test_tasks):
                modes = list(ExecutionMode)
                offset = (index + repeat) % len(modes)
                for mode in modes[offset:] + modes[:offset]:
                    path = output / "tests" / f"{task['task_id']}.{mode.value}.{repeat + 1}.json"
                    if path.exists():
                        continue
                    selected = retrieve_references(task, references) if mode != ExecutionMode.SEQUENTIAL else []
                    result = run_task(task, runner, mode, selected)
                    result["repeat"] = repeat + 1
                    write_json(path, result)
                    print(f"test {task['task_id']} {mode.value} repeat={repeat + 1} success={result['success']} "
                          f"seconds={result['wall_seconds']:.2f} tokens={result['usage']['total_tokens']} "
                          f"skipped={result['skipped_actor_calls']} anchors={result['anchor_hits']}", flush=True)
    print(json.dumps(summarize(output), ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
