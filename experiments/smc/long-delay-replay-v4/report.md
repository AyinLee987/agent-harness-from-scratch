# 主模型延迟敏感性：已有数据离线回放

本轮新增模型 API 调用 0，新增真实模型 tokens 0。不是重新运行 Flash/Pro，也不是实测并发部署。
以 v3 三条持续草拟轨迹各自的 actor/drafter 回答和延迟为固定输入。串行也使用同源 actor 数据，消除跨运行采样差异。
给所有模式的每次 actor 调用增加 0/1/2/4 秒；drafter 延迟不变，工具仍按 0.1 秒、10,000 tokens 记账。
SMC 使用旧冻结宏库，仅作固定决策下的调度反事实；没有重标注宏，也没有使用测试数据改宏。

完整回放 30/36；主表固定使用所有延迟/模式均有数据覆盖的 2 条来源：long-mobile_data-sa-1, long-mobile_data-sa-3。

| actor 每次额外秒数 | 模式 | 虚拟总秒 | 历史 token 用量估算 | actor 调用 | 宏跳过动作 | 两步领先事件 |
|---:|---|---:|---:|---:|---:|---:|
| 0 | sequential | 33.34 | 114,048 | 34.0 | 0.0 | 0.0 |
| 0 | sa | 31.60 | 240,494 | 34.0 | 0.0 | 1.0 |
| 0 | smc | 31.36 | 238,971 | 33.5 | 0.5 | 1.0 |
| 1 | sequential | 67.34 | 114,048 | 34.0 | 0.0 | 0.0 |
| 1 | sa | 64.04 | 240,494 | 34.0 | 0.0 | 32.0 |
| 1 | smc | 41.82 | 198,422 | 22.0 | 12.0 | 19.0 |
| 2 | sequential | 101.34 | 114,048 | 34.0 | 0.0 | 0.0 |
| 2 | sa | 98.04 | 240,494 | 34.0 | 0.0 | 32.0 |
| 2 | smc | 63.82 | 198,422 | 22.0 | 12.0 | 20.0 |
| 4 | sequential | 169.34 | 114,048 | 34.0 | 0.0 | 0.0 |
| 4 | sa | 166.04 | 240,494 | 34.0 | 0.0 | 32.0 |
| 4 | smc | 107.82 | 198,422 | 22.0 | 12.0 | 20.0 |

## 严格回放边界

- 仅匹配同角色、相同状态指纹及规范化提示词。去除工具调用 ID 的差异，并忽略不变 system 消息的插入位置；内容仍必须一致。
- 对这种规范化作固定回答假设，不声称位置变化后真实模型一定输出相同回答。
- 不跨角色、跨重复借用回答，不生成未见过的回答。遇到缺失状态立即记录 ReplayGap；不是模型实际失败。
- 缺失回放保留完整前缀，但不进入完成时间均值；主表使用跨所有条件固定的共同来源集合。
- token 列是所选历史请求用量的反事实求和，不是新增账单，也不是 Pro 的预计用量或价格；缓存和服务端争用未建模。
- 附加延迟包含最终回答请求；宏省去某次 actor 请求时，也省去该请求的假设额外延迟。
- 所有工具仍在隔离内存环境中执行并核对状态。模型决策被冻结，因此最终状态一致不能证明真实 Pro 的成功率。

## 数据缺口

- long-mobile_data-sa-2 / +1s / sa: 缺少 drafter 的已记录回答。
- long-mobile_data-sa-2 / +1s / smc: 缺少 drafter 的已记录回答。
- long-mobile_data-sa-2 / +2s / sa: 缺少 drafter 的已记录回答。
- long-mobile_data-sa-2 / +2s / smc: 缺少 drafter 的已记录回答。
- long-mobile_data-sa-2 / +4s / sa: 缺少 drafter 的已记录回答。
- long-mobile_data-sa-2 / +4s / smc: 缺少 drafter 的已记录回答。

## 审计

- all_responses_backed_by_same_role_state_prompt: True
- no_live_api_calls_or_tokens: True
- recorded_token_proxy_reconciles: True
- uniform_actor_delay: True
- no_future_tool_commit: True
- one_commit_per_tool: True
- tool_cost_reconciles: True
- no_low_gain_gate: True
- all_scenarios_recorded: True
- zero_delay_original_reproduced: True
- own_sources_unchanged: True
- input_artifacts_unchanged: True
- previous_sources_unchanged: True
