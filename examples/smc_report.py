"""Audit saved experimental evidence and produce an English comparison report."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List

from .smc_experiment import ROOT, overlap, read_json, summarize, write_json
from .smc_tasks import grade


PROCEDURE_REASONS = {
    "Identity and target-line inspection prefix missing", "Device inspection missing",
    "Usage or addon inspection missing", "Plan inspection missing",
}


def goal_success(run: Dict[str, Any]) -> bool:
    return not any(reason not in PROCEDURE_REASONS for reason in run["grade_reasons"])


def audit(output: Path) -> Dict[str, Any]:
    config = read_json(output / "config.json")
    references = [read_json(p) for p in sorted((output / "references").glob("*.json"))]
    labels = [read_json(p) for p in sorted((output / "labels").glob("*.json"))]
    runs = [read_json(p) for p in sorted((output / "tests").glob("*.json"))]
    reference_ids = {r["task_id"] for r in references}
    test_ids = {r["task_id"] for r in runs}
    checks: Dict[str, bool] = {
        "twenty_reference_tasks": len(reference_ids) == 20,
        "five_test_tasks": len(test_ids) == 5,
        "disjoint_task_ids": not bool(reference_ids & test_ids),
        "both_roles_deepseek_v4_flash": config["actor_model"] == config["drafter_model"] == "deepseek-v4-flash",
        "source_hashes_unchanged": all(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
                                      for name, digest in config["source_sha256"].items()),
        "reference_retrieval_no_test_leakage": all(set(r["reference_task_ids"]) <= reference_ids for r in runs + labels),
        "label_retrieval_excludes_self": all(r["task_id"] not in r["reference_task_ids"] for r in labels),
        "actor_never_sees_reference_context": all("Reference trajectories" not in c["messages"][0]["content"]
                                                  for r in references + runs for c in r["calls"] if c["role"] == "actor"),
        "no_duplicate_test_units": len({(r["task_id"], r["mode"], r["repeat"]) for r in runs}) == len(runs),
    }
    all_runs = references + [l["run"] for l in labels] + runs
    checks["usage_reconciles"] = all(r["usage"]["total_tokens"] == r["budget"]["spent_tokens"] ==
                                     sum(c.get("prompt_tokens", 0) + c.get("completion_tokens", 0) for c in r["calls"])
                                     for r in all_runs)
    checks["provider_usage_is_known_and_measured"] = all(not r["usage"]["estimated"] and r["usage"]["unknown_calls"] == 0 for r in all_runs)
    checks["grades_recompute"] = all(grade(r, r, r["final_state"]) == (r["success"], r["grade_reasons"]) for r in references + runs)
    checks["macro_actions_have_library_evidence"] = all(
        a["macro_id"] in {m["macro_id"] for m in read_json(output / "macros.json")}
        for r in runs for a in r["actions"] if a["source"] == "macro")
    checks["all_test_trajectories_overlap_reference_by_two_or_more"] = all(overlap(r["actions"], references)["length"] >= 2 for r in runs)
    checks["complete_paired_repeats"] = all(
        {r["mode"] for r in runs if r["task_id"] == task_id and r["repeat"] == repeat} == {"sequential", "sa", "smc"}
        for task_id in test_ids for repeat in {r["repeat"] for r in runs})
    result = {"checks": checks, "all_passed": all(checks.values()),
              "reference_goal_successes": sum(goal_success(r) for r in references),
              "macro_count": len(read_json(output / "macros.json")),
              "macro_library_sha256": hashlib.sha256((output / "macros.json").read_bytes()).hexdigest()}
    write_json(output / "audit.json", result)
    return result


def report(output: Path) -> Path:
    summary = summarize(output)
    evidence = audit(output)
    references = [read_json(p) for p in sorted((output / "references").glob("*.json"))]
    runs = [read_json(p) for p in sorted((output / "tests").glob("*.json"))]
    labels = [read_json(p) for p in sorted((output / "labels").glob("*.json"))]
    modes = summary["modes"]
    display = {"sequential": "Sequential", "sa": "SA single-step speculation", "smc": "SMC macro commit"}
    lines = ["# deepseek-v4-flash: small-scale SMC reproduction results", "",
             "Runs within the existing project; both the actor and drafting subagent use `deepseek-v4-flash`.",
             "temperature=0, thinking disabled, actual API token counts; no artificial delay is added to local tools.", "",
             "## Test results", "",
             "5 independent tasks, each repeated 3 times per mode; all means below use the actual saved runs.",
             "Full wall time includes drafting-thread cleanup. Answer time is user-visible latency without waiting for background settlement.", "",
             "| Mode | Runs | Strict workflow passes | Business goals achieved | Mean full duration | Mean answer duration | Mean total tokens | Actor tokens | Draft tokens | Macro-accepted actions |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for mode in ("sequential", "sa", "smc"):
        stats = modes[mode]
        items = [r for r in runs if r["mode"] == mode]
        n = stats["runs"]
        lines.append(f"| {display[mode]} | {n} | {stats['successes']}/{n} | {sum(goal_success(r) for r in items)}/{n} | "
                     f"{stats['wall_mean_seconds']:.3f} s | {stats['answer_mean_seconds']:.3f} s | {stats['total_tokens']/n:,.0f} | "
                     f"{stats['actor_tokens']/n:,.0f} | {stats['drafter_tokens']/n:,.0f} | {stats['skipped_actor_calls']} |")
    lines += ["", "Actor/draft token columns are also per-run means and include input and output. Macro-accepted actions are totals across all repeats.", ""]
    for mode in ("sa", "smc"):
        stats = modes[mode]
        lines.append(f"- {display[mode]} versus sequential: mean full duration change {stats['latency_change_percent']:+.2f}%, "
                     f"mean total token change {stats['token_change_percent']:+.2f}%.")
    smc_vs_sa = 100 * (modes["smc"]["wall_mean_seconds"] / modes["sa"]["wall_mean_seconds"] - 1)
    lines += ["", "These results did not reproduce the speedup reported in the paper.",
              f"SMC accepted {modes['smc']['skipped_actor_calls']} macro actions, with {modes['smc']['anchor_hits']} first-action hits; "
              f"total actor calls for sequential/SA/SMC were {modes['sequential']['actor_calls']}/{modes['sa']['actor_calls']}/{modes['smc']['actor_calls']} respectively.",
              f"SMC duration differed from SA by {smc_vs_sa:+.2f}%; when macros did not trigger, this difference cannot be attributed to macro commits, "
              "and may come from service latency, scheduling, and trajectory variation. Mechanism regression tests cover actual macro acceptance and fewer actor calls.",
              "", "Positive values indicate increases; negative values indicate decreases. Speculation with the same model does not guarantee enough actions finish in advance.",
              "Strict workflow scoring includes mandatory checks. Business-goal achievement is a secondary analysis that only waives penalties for missed checks, ",
              "while still requiring the correct target, correct changes without extras, final connectivity verification, no tool errors, and a normal answer.", "",
              "## Paired task details", "",
              "Each row is the mean of 3 runs for the same task and mode.", "",
              "| Test task | Mode | Strict passes | Goals achieved | Mean full duration | Duration range | Mean tokens | Total actor calls | First-action hits | Macro-accepted actions |",
              "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |"]
    for task_id in sorted({r["task_id"] for r in runs}):
        for mode in ("sequential", "sa", "smc"):
            items = [r for r in runs if r["task_id"] == task_id and r["mode"] == mode]
            times = [r["wall_seconds"] for r in items]
            lines.append(f"| {task_id} | {display[mode]} | {sum(r['success'] for r in items)}/{len(items)} | "
                         f"{sum(goal_success(r) for r in items)}/{len(items)} | {statistics.mean(times):.3f} s | "
                         f"{min(times):.3f}–{max(times):.3f} s | {statistics.mean(r['usage']['total_tokens'] for r in items):,.0f} | "
                         f"{sum(r['usage']['actor']['calls'] for r in items)} | {sum(r['anchor_hits'] for r in items)} | "
                         f"{sum(r['skipped_actor_calls'] for r in items)} |")
    lines += ["", "## Trajectory overlap", "",
              "Find each test trajectory's longest consecutive isomorphic segment in the reference set, replacing customer/line/device parameters with slots while preserving equality relationships.",
              "The table shows matches for each task's first sequential trajectory; the automated audit also checks every test run.", "",
              "| Test task | Matching reference task | Consecutive actions | Overlapping tool chain |",
              "| --- | --- | ---: | --- |"]
    for task_id in sorted({r["task_id"] for r in runs}):
        sample = next(r for r in runs if r["task_id"] == task_id and r["mode"] == "sequential")
        match = overlap(sample["actions"], references)
        lines.append(f"| {task_id} | {match['reference_task_id']} | {match['length']} | {' → '.join(match['tools'])} |")
    offline = summary["offline"]
    development = []
    for directory in ("deepseek-v4-flash", "pilot-deepseek-v4-flash"):
        path = output.parent / directory / "summary.json"
        if path.exists():
            development.append(read_json(path)["offline"])
    dev_tokens = sum(d["total_tokens"] for d in development)
    test_tokens = sum(r["usage"]["total_tokens"] for r in runs)
    lines += ["", "## Reference and macro-library costs", "",
              f"- Reference tasks: {len(references)}; strict workflow passes: {summary['reference_successes']}; business goals achieved: {evidence['reference_goal_successes']}.",
              f"- Completed {len(labels)} drafting validations on successful reference tasks, excluding each task itself from reference retrieval.",
              f"- Froze {evidence['macro_count']} macros before testing; pattern lengths 2–4, at least 3 labels, Beta lower-quantile threshold 0.5.",
              f"- Formal offline cost: {offline['total_tokens']:,} tokens, {offline['summed_wall_seconds']:.3f} seconds.",
              f"- Reference trajectories account for {offline['reference_tokens']:,} tokens; drafting validation accounts for {offline['label_tokens']:,} tokens.",
              f"- Total formal test cost: {sum(r['usage']['total_tokens'] for r in runs):,} tokens, {sum(r['wall_seconds'] for r in runs):.3f} seconds (sum across runs).", "",
              f"- Saved development pilot cost: {dev_tokens:,} tokens. Including formal experiments, all saved experiment runs total {dev_tokens + offline['total_tokens'] + test_tokens:,} tokens.",
              "  This excludes short API connectivity probes and Codex usage for writing the code.", "",
              "The offline cost above excludes development pilots. The old `../deepseek-v4-flash/` directory contains",
              "20 reference trajectories and labels from before the multi-tool drafting fix, with no tests run; `../pilot-deepseek-v4-flash/` contains a separate single-task pilot.",
              "These development records are excluded from the formal macro library and statistics; see the project's reproduction guide.", "",
              "## Measurement audits and limitations", "",
              f"Automated audit result: {'all passed' if evidence['all_passed'] else 'some checks failed; see audit.json'}.", ""]
    for name, passed in evidence["checks"].items():
        lines.append(f"- {'PASS' if passed else 'FAIL'}: `{name}`")
    lines += ["", "Timings come from actual runs on the same API service and are affected by network conditions, caching, and server queueing.",
              "Repeats of a task are not independent new tasks. Results from 5 tasks cannot establish significance or generalization to public benchmarks.",
              "This experiment does not use the paper's 27B/4B model pair, three-GPU serving configuration, or complete τ²/AppWorld datasets.",
              "Macro-accepted action counts record actions without individual confirmation. A model may issue several tools in one call, so this count",
              "is not directly equivalent to actual API calls saved versus sequential. Actor call counts and actual total tokens are recorded separately.", "",
              "Validation: 21 new mechanism/scoring tests plus related existing regressions, 74 passes in total, using the normal project test fixtures.",
              "Automated audits also verify the 20/5 split, exclusion of test trajectories from references, unchanged source hashes, usage reconciliation, and trajectory overlap.", "",
              "Raw records: [configuration](config.json), [macro library](macros.json), [summary](summary.json), [per-run CSV](runs.csv),",
              "[automated audit](audit.json), [test trajectories](tests/), [reference trajectories](references/).", "",
              "Paper: [Speculative Macro Commit for Faster Tool-Using Agents](https://arxiv.org/html/2609.03236v1).", ""]
    path = output / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "experiments" / "smc" / "deepseek-v4-flash-v2")
    args = parser.parse_args()
    print(report(args.output.resolve()))


if __name__ == "__main__":
    main()
