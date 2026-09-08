# deepseek-v4-flash：SMC 小规模复现实验结果

在现有项目中运行；主模型和草拟 subagent 都使用 `deepseek-v4-flash`。
temperature=0，thinking 关闭，真实 API token 计数；本地工具不添加人为延时。

## 测试结果

5 个独立任务，每种方式各重复 3 次；下表平均值均按实际保存的运行计算。
完整墙钟时间包含草拟线程收尾；答复时间是不等待后台结算时的用户可见延迟。

| 模式 | 运行数 | 严格流程通过 | 业务状态达成 | 平均完整耗时 | 平均答复耗时 | 平均总 tokens | 主模型 tokens | 草拟 tokens | 宏接纳动作 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 串行 | 15 | 12/15 | 15/15 | 4.985 s | 4.985 s | 11,314 | 11,314 | 0 | 0 |
| SA 单步推测 | 15 | 11/15 | 15/15 | 5.277 s | 5.093 s | 27,703 | 11,291 | 16,412 | 0 |
| SMC 宏提交 | 15 | 12/15 | 15/15 | 5.199 s | 5.056 s | 27,605 | 11,313 | 16,292 | 0 |

主模型/草拟 token 两列也是每次运行平均值，包含输入及输出。宏接纳动作列是所有重复的合计。

- SA 单步推测 相对串行：平均完整耗时变化 +5.87%，平均总 token 变化 +144.86%。
- SMC 宏提交 相对串行：平均完整耗时变化 +4.30%，平均总 token 变化 +143.99%。

本次结果没有复现出论文所报告的加速。
SMC 实际宏接纳动作数为 0，首动作命中 24 次；串行/SA/SMC 的主模型调用总数分别为 99/99/99。
SMC 相对 SA 的耗时差异为 -1.48%；宏未触发时，这个差异不能归因于宏提交，可能来自服务延迟、调度和轨迹波动。机制回归测试覆盖了实际宏接纳和减少主模型调用的路径。

正值代表增加，负值代表减少。相同模型的推测不保证能提前完成足够动作。
严格流程评分包含必须执行的检查步骤；业务状态达成是次级分析，仅忽略漏检查步骤的扣分，
仍要求正确目标、正确且无额外的变更、最终连通性验证、无工具错误及正常答复。

## 配对任务明细

每行是同一任务和方式的 3 次运行平均值。

| 测试任务 | 模式 | 严格通过 | 业务达成 | 完整耗时均值 | 耗时范围 | 平均 tokens | 主模型调用总数 | 首动作命中 | 宏接纳动作 |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| test-change_plan-5 | 串行 | 0/3 | 3/3 | 4.618 s | 4.007–5.226 s | 10,314 | 18 | 0 | 0 |
| test-change_plan-5 | SA 单步推测 | 0/3 | 3/3 | 4.795 s | 4.737–4.834 s | 25,599 | 18 | 5 | 0 |
| test-change_plan-5 | SMC 宏提交 | 0/3 | 3/3 | 4.808 s | 4.746–4.855 s | 25,592 | 18 | 2 | 0 |
| test-data_addon-5 | 串行 | 3/3 | 3/3 | 4.921 s | 4.850–5.051 s | 10,531 | 18 | 0 | 0 |
| test-data_addon-5 | SA 单步推测 | 2/3 | 3/3 | 4.995 s | 4.321–5.435 s | 25,791 | 18 | 2 | 0 |
| test-data_addon-5 | SMC 宏提交 | 3/3 | 3/3 | 5.314 s | 5.061–5.566 s | 27,858 | 18 | 5 | 0 |
| test-mobile_data-5 | 串行 | 3/3 | 3/3 | 5.224 s | 4.573–5.842 s | 11,820 | 21 | 0 | 0 |
| test-mobile_data-5 | SA 单步推测 | 3/3 | 3/3 | 5.424 s | 5.235–5.635 s | 28,418 | 21 | 5 | 0 |
| test-mobile_data-5 | SMC 宏提交 | 3/3 | 3/3 | 5.154 s | 4.711–5.404 s | 27,553 | 21 | 8 | 0 |
| test-roaming-5 | 串行 | 3/3 | 3/3 | 4.981 s | 4.899–5.060 s | 11,806 | 21 | 0 | 0 |
| test-roaming-5 | SA 单步推测 | 3/3 | 3/3 | 5.364 s | 5.115–5.687 s | 28,383 | 21 | 7 | 0 |
| test-roaming-5 | SMC 宏提交 | 3/3 | 3/3 | 5.393 s | 5.236–5.525 s | 28,374 | 21 | 3 | 0 |
| test-unlock_sim-5 | 串行 | 3/3 | 3/3 | 5.181 s | 4.805–5.546 s | 12,097 | 21 | 0 | 0 |
| test-unlock_sim-5 | SA 单步推测 | 3/3 | 3/3 | 5.808 s | 5.586–5.959 s | 30,323 | 21 | 8 | 0 |
| test-unlock_sim-5 | SMC 宏提交 | 3/3 | 3/3 | 5.327 s | 5.121–5.543 s | 28,646 | 21 | 6 | 0 |

## 轨迹交集

对每条测试轨迹寻找参考集合中最长连续同构片段；客户/线路/设备等参数槽位化，保留参数相等关系。
下表给出每个任务第一条串行轨迹的匹配；自动审计同时检查了全部测试运行。

| 测试任务 | 对应参考任务 | 连续动作数 | 重叠工具链 |
| --- | --- | ---: | --- |
| test-change_plan-5 | reference-change_plan-1 | 6 | lookup_customer → list_lines → get_line → list_plans → change_plan → check_service |
| test-data_addon-5 | reference-data_addon-1 | 7 | lookup_customer → list_lines → get_line → get_usage → list_addons → buy_addon → check_service |
| test-mobile_data-5 | reference-mobile_data-1 | 6 | lookup_customer → list_lines → get_line → inspect_device → set_mobile_data → check_service |
| test-roaming-5 | reference-roaming-1 | 6 | lookup_customer → list_lines → get_line → inspect_device → set_roaming → check_service |
| test-unlock_sim-5 | reference-unlock_sim-1 | 7 | lookup_customer → list_lines → get_line → inspect_device → get_unlock_code → unlock_sim → check_service |

## 参考与宏库成本

- 参考任务：20 个；严格流程通过 15 个，业务状态达成 20 个。
- 在成功参考任务上完成 15 次草拟验证，参考检索排除自身任务。
- 测试前冻结 10 个宏；模式长度 2–4，最少 3 次标注，Beta 下分位数阈值 0.5。
- 正式离线成本：351,347 tokens，135.726 秒。
- 其中参考轨迹 225,954 tokens；草拟验证 125,393 tokens。
- 正式测试总成本：999,310 tokens，231.918 秒（逐运行之和）。

- 已保存的开发试跑成本：346,930 tokens。连同正式实验，保存的实验运行共计 1,697,587 tokens。
  此数不包括接口连通性短探测，也不包括 Codex 编写代码本身的用量。

上述离线成本不包含开发试跑。旧目录 `../deepseek-v4-flash/` 保存了修正多工具草拟处理之前的
20 条参考轨迹及标注，未运行测试；另有 `../pilot-deepseek-v4-flash/` 的单任务试跑。
这些开发数据没有混入正式宏库或统计，详见项目的复现说明。

## 测量审计与局限

自动审计结果：全部通过。

- PASS：`twenty_reference_tasks`
- PASS：`five_test_tasks`
- PASS：`disjoint_task_ids`
- PASS：`both_roles_deepseek_v4_flash`
- PASS：`source_hashes_unchanged`
- PASS：`reference_retrieval_no_test_leakage`
- PASS：`label_retrieval_excludes_self`
- PASS：`actor_never_sees_reference_context`
- PASS：`no_duplicate_test_units`
- PASS：`usage_reconciles`
- PASS：`provider_usage_is_known_and_measured`
- PASS：`grades_recompute`
- PASS：`macro_actions_have_library_evidence`
- PASS：`all_test_trajectories_overlap_reference_by_two_or_more`
- PASS：`complete_paired_repeats`

时间来自同一 API 服务的实际运行，受到网络、缓存和服务端排队影响。
同一任务的重复不是独立的新任务，5 个任务的结果不能作为显著性或公开基准泛化结论。
本实验未使用论文的 27B/4B 模型组合、三 GPU 服务配置或完整 τ²/AppWorld 数据集。
宏接纳动作计数记录未逐一确认的动作；模型可能在一次调用中发出多个工具，因此不能把它
直接等同于相对串行实际减少的 API 调用。主模型调用数和实付总 tokens 另行记录。

验证：21 项新增机制/评分测试与相关现有回归合计 74 项通过；正常项目测试 fixture 下完成。
自动审计还验证了 20/5 划分、无测试轨迹进入参考、源码哈希未变化、用量对账和轨迹交集。

原始记录：[配置](config.json)、[宏库](macros.json)、[汇总](summary.json)、[逐运行 CSV](runs.csv)、
[自动审计](audit.json)、[测试轨迹](tests/)、[参考轨迹](references/)。

论文：[Speculative Macro Commit for Faster Tool-Using Agents](https://arxiv.org/html/2609.03236v1)。
