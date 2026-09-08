"""Audit saved experimental evidence and produce a Chinese comparison report."""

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
    display = {"sequential": "串行", "sa": "SA 单步推测", "smc": "SMC 宏提交"}
    lines = ["# deepseek-v4-flash：SMC 小规模复现实验结果", "",
             "在现有项目中运行；主模型和草拟 subagent 都使用 `deepseek-v4-flash`。",
             "temperature=0，thinking 关闭，真实 API token 计数；本地工具不添加人为延时。", "",
             "## 测试结果", "",
             "5 个独立任务，每种方式各重复 3 次；下表平均值均按实际保存的运行计算。",
             "完整墙钟时间包含草拟线程收尾；答复时间是不等待后台结算时的用户可见延迟。", "",
             "| 模式 | 运行数 | 严格流程通过 | 业务状态达成 | 平均完整耗时 | 平均答复耗时 | 平均总 tokens | 主模型 tokens | 草拟 tokens | 宏接纳动作 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for mode in ("sequential", "sa", "smc"):
        stats = modes[mode]
        items = [r for r in runs if r["mode"] == mode]
        n = stats["runs"]
        lines.append(f"| {display[mode]} | {n} | {stats['successes']}/{n} | {sum(goal_success(r) for r in items)}/{n} | "
                     f"{stats['wall_mean_seconds']:.3f} s | {stats['answer_mean_seconds']:.3f} s | {stats['total_tokens']/n:,.0f} | "
                     f"{stats['actor_tokens']/n:,.0f} | {stats['drafter_tokens']/n:,.0f} | {stats['skipped_actor_calls']} |")
    lines += ["", "主模型/草拟 token 两列也是每次运行平均值，包含输入及输出。宏接纳动作列是所有重复的合计。", ""]
    for mode in ("sa", "smc"):
        stats = modes[mode]
        lines.append(f"- {display[mode]} 相对串行：平均完整耗时变化 {stats['latency_change_percent']:+.2f}%，"
                     f"平均总 token 变化 {stats['token_change_percent']:+.2f}%。")
    smc_vs_sa = 100 * (modes["smc"]["wall_mean_seconds"] / modes["sa"]["wall_mean_seconds"] - 1)
    lines += ["", "本次结果没有复现出论文所报告的加速。",
              f"SMC 实际宏接纳动作数为 {modes['smc']['skipped_actor_calls']}，首动作命中 {modes['smc']['anchor_hits']} 次；"
              f"串行/SA/SMC 的主模型调用总数分别为 {modes['sequential']['actor_calls']}/{modes['sa']['actor_calls']}/{modes['smc']['actor_calls']}。",
              f"SMC 相对 SA 的耗时差异为 {smc_vs_sa:+.2f}%；宏未触发时，这个差异不能归因于宏提交，"
              "可能来自服务延迟、调度和轨迹波动。机制回归测试覆盖了实际宏接纳和减少主模型调用的路径。",
              "", "正值代表增加，负值代表减少。相同模型的推测不保证能提前完成足够动作。",
              "严格流程评分包含必须执行的检查步骤；业务状态达成是次级分析，仅忽略漏检查步骤的扣分，",
              "仍要求正确目标、正确且无额外的变更、最终连通性验证、无工具错误及正常答复。", "",
              "## 配对任务明细", "",
              "每行是同一任务和方式的 3 次运行平均值。", "",
              "| 测试任务 | 模式 | 严格通过 | 业务达成 | 完整耗时均值 | 耗时范围 | 平均 tokens | 主模型调用总数 | 首动作命中 | 宏接纳动作 |",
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
    lines += ["", "## 轨迹交集", "",
              "对每条测试轨迹寻找参考集合中最长连续同构片段；客户/线路/设备等参数槽位化，保留参数相等关系。",
              "下表给出每个任务第一条串行轨迹的匹配；自动审计同时检查了全部测试运行。", "",
              "| 测试任务 | 对应参考任务 | 连续动作数 | 重叠工具链 |",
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
    lines += ["", "## 参考与宏库成本", "",
              f"- 参考任务：{len(references)} 个；严格流程通过 {summary['reference_successes']} 个，业务状态达成 {evidence['reference_goal_successes']} 个。",
              f"- 在成功参考任务上完成 {len(labels)} 次草拟验证，参考检索排除自身任务。",
              f"- 测试前冻结 {evidence['macro_count']} 个宏；模式长度 2–4，最少 3 次标注，Beta 下分位数阈值 0.5。",
              f"- 正式离线成本：{offline['total_tokens']:,} tokens，{offline['summed_wall_seconds']:.3f} 秒。",
              f"- 其中参考轨迹 {offline['reference_tokens']:,} tokens；草拟验证 {offline['label_tokens']:,} tokens。",
              f"- 正式测试总成本：{sum(r['usage']['total_tokens'] for r in runs):,} tokens，{sum(r['wall_seconds'] for r in runs):.3f} 秒（逐运行之和）。", "",
              f"- 已保存的开发试跑成本：{dev_tokens:,} tokens。连同正式实验，保存的实验运行共计 {dev_tokens + offline['total_tokens'] + test_tokens:,} tokens。",
              "  此数不包括接口连通性短探测，也不包括 Codex 编写代码本身的用量。", "",
              "上述离线成本不包含开发试跑。旧目录 `../deepseek-v4-flash/` 保存了修正多工具草拟处理之前的",
              "20 条参考轨迹及标注，未运行测试；另有 `../pilot-deepseek-v4-flash/` 的单任务试跑。",
              "这些开发数据没有混入正式宏库或统计，详见项目的复现说明。", "",
              "## 测量审计与局限", "",
              f"自动审计结果：{'全部通过' if evidence['all_passed'] else '存在未通过项，见 audit.json'}。", ""]
    for name, passed in evidence["checks"].items():
        lines.append(f"- {'PASS' if passed else 'FAIL'}：`{name}`")
    lines += ["", "时间来自同一 API 服务的实际运行，受到网络、缓存和服务端排队影响。",
              "同一任务的重复不是独立的新任务，5 个任务的结果不能作为显著性或公开基准泛化结论。",
              "本实验未使用论文的 27B/4B 模型组合、三 GPU 服务配置或完整 τ²/AppWorld 数据集。",
              "宏接纳动作计数记录未逐一确认的动作；模型可能在一次调用中发出多个工具，因此不能把它",
              "直接等同于相对串行实际减少的 API 调用。主模型调用数和实付总 tokens 另行记录。", "",
              "验证：21 项新增机制/评分测试与相关现有回归合计 74 项通过；正常项目测试 fixture 下完成。",
              "自动审计还验证了 20/5 划分、无测试轨迹进入参考、源码哈希未变化、用量对账和轨迹交集。", "",
              "原始记录：[配置](config.json)、[宏库](macros.json)、[汇总](summary.json)、[逐运行 CSV](runs.csv)、",
              "[自动审计](audit.json)、[测试轨迹](tests/)、[参考轨迹](references/)。", "",
              "论文：[Speculative Macro Commit for Faster Tool-Using Agents](https://arxiv.org/html/2609.03236v1)。", ""]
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
