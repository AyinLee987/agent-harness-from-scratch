# Flash 实跑：actor 每次真实 sleep 5 秒

同一条 33 步长任务，串行、SA、SMC 各一次。两角色均真实调用 deepseek-v4-flash；不是历史回答回放。
两个线程并发调用 API。每次 actor 响应返回后真实 sleep 5 秒，再交给运行器；drafter 无附加延迟，最终回答也等待 5 秒。
工具立即执行在隔离状态中，结果按 0.1 秒计时器发布，10,000 模拟 tokens 不进入模型上下文。

| 模式 | 严格成功 | 答案实耗秒 | 排空实耗秒 | actor 调用 | drafter 调用 | 真实模型 tokens | 宏跳步 | 模拟工具 tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| sequential | True | 208.38 | 208.38 | 34 | 0 | 114,039 | 0 | 330,000 |
| sa | True | 206.73 | 206.73 | 34 | 34 | 240,480 | 0 | 330,000 |
| smc | True | 133.85 | 133.85 | 22 | 34 | 198,427 | 12 | 330,000 |

## 模型耗时、等待与预测

- sa: actor API 均值 1.062696582356961 秒，drafter API 均值 1.094522485297228 秒；actor 实际 sleep 合计 170.01 秒；2 个草拟请求在 actor sleep 区间内发出并完成；同状态首动作一致 33/33；可用两步领先 32 次。
- sequential: actor API 均值 1.0239131676464561 秒，drafter API 均值 None 秒；actor 实际 sleep 合计 170.01 秒；0 个草拟请求在 actor sleep 区间内发出并完成；同状态首动作一致 0/0；可用两步领先 0 次。
- smc: actor API 均值 1.065329745464789 秒，drafter API 均值 1.0072374205954153 秒；actor 实际 sleep 合计 110.01 秒；12 个草拟请求在 actor sleep 区间内发出并完成；同状态首动作一致 21/21；可用两步领先 20 次。

## 范围与限制

- 这是独立实验运行器的真实并发，不是生产 Leader/Worker 的端到端测试；生产入口和权限未改。
- 只有一条任务、每条件一次，固定顺序串行→SA→SMC，不能据此估计显著性或跨任务泛化。
- 沿用旧冻结训练宏库、精简参考和 512/128 输出上限；没有针对本轮重新校准宏，也未用本轮测试轨迹调整宏。
- 真实 tokens 包括全部已发出的草拟请求，即使被丢弃或晚于正式答案完成；排空时间包括等待这些请求结束。
- 这是人为延迟的 Flash，不是 Pro；不能由此断言 Pro 的正确率、token 用量、缓存或成本。
- 总请求时间含并发重叠，不能把两角色 API 耗时或 sleep 简单相加当作完成时间。
- 为复用审计，轨迹保留 virtual_* 字段名；本轮它们是单调墙钟偏移，不是虚拟回放时间。
- 首动作一致性不是独立正确率，宏提交段不用于证明自身预测正确。

## 审计

- real_usage_reconciles: True
- known_provider_usage: True
- simulated_usage_reconciles: True
- no_early_commit: True
- one_commit_per_tool: True
- waits_same_action_state: True
- waits_known_not_ready: True
- macro_count_reconciles: True
- reference_only_retrieval: True
- actor_has_no_templates: True
- grades_recompute: True
- long_overlap: True
- one_snapshot_per_actor_response: True
- queued_results_already_completed: True
- queued_tools_on_current_branch: True
- no_already_consumed_queue_entries: True
- valid_queue_state_lineage: True
- inflight_excluded_from_ready: True
- actor_really_slept: True
- drafter_not_artificially_delayed: True
- no_early_model_delivery: True
- one_request_per_role_lane: True
- all_started_usage_settled: True
- drain_includes_answer_time: True
- wall_clock_not_virtual_replay: True
- complete_matrix: True
- current_sources_unchanged: True
- previous_sources_unchanged: True
- inputs_unchanged: True
