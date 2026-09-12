# 在途复用 v2：长轨迹小对照

两个角色均真实调用 deepseek-v4-flash；工具立即返回短结果，耗时与工具 tokens 仅记账。

| 工具秒数 | 模式 | 严格成功 | 虚拟秒 | 实跑秒 | 真实模型 tokens | 模拟工具 tokens | 丢弃工具 tokens | 在途复用 | 宏跳步 |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | sa | True | 34.28 | 37.29 | 126,913 | 330,000 | 0 | 0 | 0 |
| 0.1 | sequential | True | 36.02 | 32.80 | 114,048 | 330,000 | 0 | 0 | 0 |
| 0.1 | smc | True | 36.83 | 42.38 | 137,087 | 330,000 | 0 | 1 | 0 |
| 30 | sa | True | 1021.75 | 38.45 | 131,302 | 330,000 | 0 | 2 | 0 |
| 30 | sequential | True | 1024.79 | 34.88 | 114,061 | 330,000 | 0 | 0 | 0 |
| 30 | smc | True | 1024.45 | 40.99 | 131,282 | 330,000 | 0 | 2 | 0 |

## 预测与门控

预测指标为同状态、同当前任务非 system 历史下与 actor 的一致性，不是独立真值正确率。

2/4 步窗口只计算同一草拟分支连续动作，要求官方对照段所有动作均有 actor 确认；未经确认的宏不算预测正确证据。

- 0.1s/sa: 首动作 6/6；2步 0/0; 4步 0/0；ready 0；actor/drafter 调用 33/6；停草拟 1 次。
- 0.1s/sequential: 首动作 0/0；2步 0/0; 4步 0/0；ready 0；actor/drafter 调用 34/0；停草拟 0 次。
- 0.1s/smc: 首动作 9/9；2步 3/3; 4步 0/0；ready 4；actor/drafter 调用 34/9；停草拟 1 次。
- 30s/sa: 首动作 7/7；2步 0/0; 4步 0/0；ready 0；actor/drafter 调用 34/7；停草拟 1 次。
- 30s/sequential: 首动作 0/0；2步 0/0; 4步 0/0；ready 0；actor/drafter 调用 34/0；停草拟 0 次。
- 30s/smc: 首动作 7/7；2步 1/1; 4步 0/0；ready 0；actor/drafter 调用 34/7；停草拟 1 次。

## 解释边界

- 这是新工程变体，不声称与论文源码一致；生产执行器未修改。旧 v1 源码/结果保留。
- 虚拟耗时用串行采样的真实 API 延迟排列到两条虚拟通道；实跑耗时不是实际并行部署延迟。
- 在途等待只能节省草稿领先的时间，不意味着省掉整次 30 秒；真实模型成本和模拟工具成本分开报告。
- 门控只读已经虚拟完成的用量，以局部节时估计为依据；不是独立反事实测量，也不是硬 token 限额。
- 工具结果不会提前进入模型上下文，已启动丢弃工作全额计费；模型预测尚未返回时仍正常回退。
- 每条件一次，一条长任务，不能推断显著性。0/0 表示无可评分窗口，不等于零准确率。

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
- source_hashes_match: True
- complete_matrix: True
