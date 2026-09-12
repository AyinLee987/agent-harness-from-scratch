# 持续草拟的多步领先可行性验证

单条 33 步任务，sequential/SA 各重复三次，顺序轮换；两个角色都真实调用 deepseek-v4-flash。
工具立即返回，假设计费 0.1 秒、10,000 tokens；不人为拖慢主模型。保持 v2 提示与输出限制，仅禁用低收益关闭。
旧宏仅用于观察候选，不实际提交，因此本轮不是 SMC 加速实验。

| 模式 | 重复 | 成功 | 虚拟秒 | 实跑秒 | 模型 tokens | 工具 tokens | 两步可用/决策数 | 队列峰值 | 候选宏 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| sa | 1 | True | 30.11 | 55.82 | 240,499 | 330,000 | 0/33 | 1 | 0 |
| sa | 2 | True | 31.59 | 59.55 | 237,933 | 330,000 | 0/33 | 1 | 0 |
| sa | 3 | True | 33.09 | 62.45 | 240,490 | 330,000 | 2/33 | 2 | 1 |
| sequential | 1 | True | 34.33 | 31.11 | 114,028 | 330,000 | 0/33 | 0 | 0 |
| sequential | 2 | True | 34.97 | 31.75 | 114,048 | 330,000 | 0/33 | 0 | 0 |
| sequential | 3 | True | 33.29 | 30.08 | 114,038 | 330,000 | 0/33 | 0 | 0 |

## 预先固定的继续条件

可用两步事件需要：主模型只提出一个动作；草拟就绪前缀至少两步且状态链有效；首动作名称和完整参数一致。
只有总体比例至少 5%，并在至少两个重复中出现，且全部任务成功和审计通过，才进入宏重新标注。
这是控制后续实验投入的探索性阈值，不是论文参数、统计显著性或不可能性证明。

- 可用事件：2/99；正事件重复：1。
- 进入宏校准：False；原因：insufficient_repeated_lead。

## 测量边界

- readiness[] 在 actor 真正返回事件时、接纳任何草稿前采样；在途工具和已取消分支不算就绪。
- 仅记录候选宏；future_checks 是事后用 actor 确认的官方动作/观察核对，不用于当轮决策。
- 当前任务历史不截断；参考只用旧成功训练记录，测试任务不用于宏选择和阈值调整。
- 模型实测延迟仍来自串行 API 请求，再放入两条虚拟通道；不是实测并发服务延迟。
- 真实 tokens 含所有已启动后被丢弃的模型工作；模拟工具 tokens 不进入模型上下文，不代表真实账单。
- 未做长文本上下文压力测试；三个重复来自同一任务，不是三个独立任务。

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
- no_gate_or_macro_commits: True
- one_snapshot_per_actor_response: True
- queued_results_already_completed: True
- queued_tools_on_current_branch: True
- no_already_consumed_queue_entries: True
- valid_queue_state_lineage: True
- inflight_excluded_from_ready: True
- source_hashes_match: True
- previous_source_hashes_match: True
- complete_matrix: True
