# Worker 执行、委派契约与能力选择

本轮对应多智能体审查的第 2、6、7 项。保留 Leader/Worker 线程调度和共享 token 预算，使用已有的本地工具进程隔离，不依赖 A2A 或 Redis。

## Worker 的执行时间与取消

Worker 真正开始执行时创建 `ExecutionControl(deadline, cancel_event)`，截止时刻使用 `time.monotonic()`，包含 Worker 初始化和后续执行时间。委派契约的 `timeout_seconds` 只能缩短服务器的 `run_budget.subagent_timeout_seconds`。线程池排队时尚未开始 Worker 计时；MCP 排队发生在 Worker 执行中，计入同一截止时刻。

每次模型尝试、重试退避、MCP 排队/调用、RAG 阶段和检索锁等待使用当前剩余时间。进入下一阶段或开始重试不会重置 Worker 的时间。取消、超时使用独立控制信号，必须穿过普通错误分类和 RAG 降级分支。

`BoundedToolExecution` 按应用明确声明选择执行方式：

- `process_safe_tools`：在独立 `multiprocessing` spawn 子进程中执行。父进程轮询 deadline 和取消，终止并回收工具及其后代进程。Windows 使用 Job Object。
- `bounded_tools`：保留 MCP/RAG 等共享服务对象，在当前进程运行；适配器必须支持有界等待和取消。
- 严格模式下，未声明执行方式的工具在执行前失败。给任意函数加上一个名称声明，不会让它自动遵守取消。

服务端 analyst 的 calculator/datetime 接入进程执行；researcher 的实际 fetch/RAG 接入支持控制信号的本地适配器。`ReActAgent` 接受可选 `execution_control`，原有无控制对象调用保持兼容。

MCP 请求显式携带控制对象和调用 ID，跨越 Manager 的持久线程/事件循环。取消只针对该次调用，等待实际协程清理之后才完成同步 Future；不会关闭共享连接来中断其他 Worker。停止本地请求不等于远端服务已经停止，也不回滚远端副作用。

### 两种状态分别表达什么

| 字段 | 含义 |
|---|---|
| `status` | 任务结果：pending/running/succeeded/failed/cancelled/timed_out |
| `execution_state` | 实际执行生命周期：queued/running/stopping/stopped |
| `finished_at` | 任务结果确定的时间 |
| `cancel_requested_at` | 发出取消或超时停止请求的时间 |
| `stopped_at` | 确认执行及其受管资源停止的时间 |
| `usage_complete` | 整个运行是否仍有未停止的执行、待结算或未知用量 |

超时可以先产生 `status=timed_out, execution_state=stopping`。执行名额保持占用，确认资源回收后才变成 `stopped`。晚到成功不会改写取消/超时结果，已经返回的有效 usage 仍进入账本。JSON 格式验收失败也保留执行用量。

`orchestrator.close(timeout_seconds=2.0)` 返回仍未停止的任务 ID，并记录不完整清理；可以再次调用以继续确认回收。不能把这个方法返回理解为任意 Python 线程已被强杀。

HTTP 服务通过 `close_worker_runtime` 接管不完整清理：一个共享后台清理线程继续持有尚未结束的调度器，定期重试有界回收，确认停止后释放引用；全部完成后清理线程退出。正常请求不创建这个线程。这样请求返回不会丢掉未回收进程的句柄，也不会每个残留任务再创建一个清理线程。

服务端使用进程内共享 `WORKER_CAPACITY`，上限为配置的 `max(1, gateway.max_concurrency) * run_budget.max_subagents`，限制跨请求的待运行、运行中及尚未回收的任务总量。每个根任务仍有独立的 `max_parallel_tasks`。旧请求留下的执行保持占用，避免请求结束后反复新建调度器绕过容量限制；设置在服务重启时生效，关闭 HTTP gateway 也不会去掉此 Worker 总量限制。

Python 无法安全强杀任意线程。不遵守超时的自定义 SDK、工厂、同步函数，以及拒绝取消的自定义异步操作，仍可能保持 `stopping`；Python 解释器退出也可能等待残留线程。需要强制停止保证的代码应放进可隔离进程，并重建进程私有依赖。进程启动和操作系统调度、回收也可能产生少量额外延迟。

## 委派请求与返回验收

原有 `spawn_subagent(role, task)` 继续可用。新请求增加可选 `contract`：

```json
{
  "role": "auto",
  "task": "计算收入 100、成本 60 时的毛利率，返回小数值。",
  "contract": {
    "expected_output": "给出毛利率和计算公式",
    "required_capabilities": ["calculation"],
    "required_tools": ["calculator"],
    "output_format": "json",
    "output_schema": {
      "type": "object",
      "properties": {
        "gross_margin": {"type": "number"},
        "formula": {"type": "string"}
      },
      "required": ["gross_margin", "formula"],
      "additionalProperties": false
    },
    "success_criteria": ["公式和计算结果正确"],
    "timeout_seconds": 30,
    "max_tokens": 2000
  }
}
```

`allowed_tools` 未提供或为 null 时沿用服务器权限，空数组表示禁止使用工具。请求只能收紧工具、时限和 token 限额；不能设置 root/owner 等运行身份，也不能添加未注册工具。`required_tools` 和 `required_capabilities` 在收紧之后仍须满足。

第一版支持 text 和 JSON。JSON Schema 支持对象字段、数组元素、类型、required、additionalProperties、enum/const 及数值/长度边界；不支持引用、正则、组合 schema 等复杂校验。契约最多 32 KiB，输出 schema 最多 16 KiB，待验收输出最多 64 KiB，同时限制深度与节点数。非有限数值和重复 JSON 键被拒绝。

结果保留原有 answer、success、stop_reason、trajectory、tokens，新增：

- `execution_success`：Worker 是否执行成功。
- `data`：通过格式校验的 JSON 值。
- `validation.status`：not_requested/not_checked/passed/failed。
- `validation.errors`：确定性校验错误。
- `validation.unverified_criteria`：仍未做语义验证的自然语言要求。

Worker 正常结束但漏字段、类型不符或 JSON 无法解析时，`execution_success=true`、`success=false`、`error_type=contract_validation`。保留原始回答和用量，不自动重新调用 Worker。格式验收通过不代表事实或公式正确，自然语言自报达标不能作为验证证据。

`/api/run` 和 `/api/stream` 的 done 事件都包含子任务的选择理由、验收结果及真实执行状态。单次响应是当时的快照；`usage_complete=false` 时不能把其中 token 数当成最终完整计费。

## 根据实际能力选择 Worker

`AgentSpec` 增加 capabilities、aliases、tool_names、capability_tools、output_formats 和 enabled。服务器从同一份实际工具清单构造角色元数据与 Worker；`capability_tools` 声明能力依赖哪些工具，防止缩权后仍宣称具备该能力。

| 能力 | 必需工具 |
|---|---|
| `web_fetch` | fetch__fetch；访问已知 URL，不表示支持搜索引擎 |
| `medical_evidence` | medical_evidence_search |
| `calculation` | calculator |
| `datetime` | datetime |
| `analysis` | 无专用工具要求；表示一般文本分析能力 |

没有 fetch 和 RAG 的 researcher 不参与派发。显式角色先检查是否满足硬约束，不暗中换角色；`role="auto"` 先按硬约束筛选，再按中英文能力标签、别名和描述匹配。无匹配、低分或候选过于接近时返回可处理的 no_match/ambiguous，交给 Leader 补充要求或明确角色。

自动选择解析成实际角色之后再应用重复任务、并发和共享预算约束；输出契约也参与重复任务指纹。执行前再次校验工厂实际提供的工具，并同步工具目录和 dispatcher，模型强行调用被裁掉的工具也不会执行。

## 后续提醒

本轮完成后仍需单独考虑：

8. **任务重试和降级策略**：按错误类型决定重试、次数上限、替代 Worker，并明确有副作用工具的幂等和未知结果处理。本轮不自动重跑契约失败任务，也不自动故障切换。
10. **结果汇总可信度**：检查多个 Worker 结论的证据、来源及冲突，判断最终结论是否得到支持。本轮的 JSON 校验只保证结构。

相关离线回归覆盖真实进程回收、清理失败保留容量、取消竞争、MCP 单调用取消、RAG 控制信号、模型流用量、契约错误、能力缺失与同步/流式接口。测试使用本地假模型，不需要真实模型 API。

## 本次验证

2026-09-07，在 Windows / Python 3.14.7 下对当前工作区运行全量 pytest：**862 passed，5 skipped**，耗时 69.79 秒。测试子进程清空真实模型 API key，5 项需要真实模型的测试跳过；没有调用付费模型。另有一个第三方 Chroma 的弃用提示。`git diff --check` 通过。没有将这些离线结果当作真实模型任务成功率，也没有宣称已在所有支持的平台和 Python 版本上运行本轮全量回归。
