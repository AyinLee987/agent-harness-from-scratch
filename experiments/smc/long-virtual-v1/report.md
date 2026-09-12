# 长轨迹即时工具实验

主 agent / 草拟 subagent：deepseek-v4-flash，均为真实 API 调用。

每次工具调用假设计费 30 秒、10,000 tokens；不等待，不生成这些假设 tokens。
工具仍执行本地沙箱逻辑，返回短结果。所有工具（包括选择/完成请求）使用同一成本。

## 结果（每种模式均值）

| 模式 | 完成/运行 | 步数 | 虚拟耗时 s | 实际运行 s | 真实模型 tokens | 模拟工具 tokens | 丢弃工具 tokens | 宏跳步数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sequential | 5/5 | 37.4 | 1156.18 | 34.27 | 137,423 | 374,000 | 0 | 0 |
| sa | 5/5 | 38.6 | 1193.26 | 71.22 | 317,641 | 562,000 | 176,000 | 0 |
| smc | 5/5 | 38.6 | 1193.66 | 70.92 | 317,659 | 586,000 | 200,000 | 0 |

## 解释边界

- 虚拟耗时是离散事件模拟值，不是实测端到端延迟。模型请求实际串行采样，再将测得延迟放到两条虚拟并行通道。
- 不模拟服务端并发争用/排队，也不能据此推断真实部署吞吐量或缓存收益；实际运行时间包含这些串行 API 请求。
- 沿用原实验的 ready-only 策略：只接受已经完成的草稿工具，不等待尚在执行的草稿工具作为 anchor。
- 工具很慢而两个角色模型速度相近时，草稿未完成主模型已返回，可能频繁取消草稿、无宏跳步且成本上升。
- 已启动工具按全额计费，取消不退款；丢弃分支计入模拟工具总成本，复用结果不重复计费。
- 复用已冻结的 20 条短参考轨迹和 10 个宏，每次最多检索两条给 drafter；不增加离线模型调用，不用长测试轨迹训练。
- 原始 20 条记录中严格通过 15 条；只检索这些成功轨迹，不修改旧评分。套餐变更没有严格成功的同类参考，这是已有参考库的覆盖限制。
- 长轨迹保留当前任务完整历史。假设的 10k 工具 tokens 不是注入上下文的 10k 文本；本实验不是长文本上下文压力测试。
- 一次/任务/模式的小规模探索；未做多次重复和统计显著性检验。

## 各任务

| 任务 | 模式 | 步数 | 业务完成 | 严格流程 | 与参考连续重合步数 | 错误 |
|---|---|---:|---|---|---:|---|
| long-change_plan | sa | 44 | True | False | 3 |  |
| long-change_plan | sequential | 38 | True | False | 2 |  |
| long-change_plan | smc | 44 | True | False | 3 |  |
| long-data_addon | sa | 37 | True | False | 3 |  |
| long-data_addon | sequential | 37 | True | False | 3 |  |
| long-data_addon | smc | 37 | True | False | 3 |  |
| long-mobile_data | sa | 33 | True | True | 6 |  |
| long-mobile_data | sequential | 33 | True | True | 6 |  |
| long-mobile_data | smc | 33 | True | True | 6 |  |
| long-roaming | sa | 33 | True | True | 6 |  |
| long-roaming | sequential | 33 | True | True | 6 |  |
| long-roaming | smc | 33 | True | True | 6 |  |
| long-unlock_sim | sa | 46 | True | True | 7 |  |
| long-unlock_sim | sequential | 46 | True | True | 7 |  |
| long-unlock_sim | smc | 46 | True | True | 7 |  |

## 审计

- source_hashes_match: True
- real_usage_reconciles: True
- known_provider_usage: True
- simulated_usage_reconciles: True
- no_early_observations: True
- one_commit_per_tool: True
- reference_only_retrieval: True
- actor_has_no_references: True
- trajectory_overlap: True
- long_trajectories: True
- grades_recompute: True
- complete_five_by_three: True
