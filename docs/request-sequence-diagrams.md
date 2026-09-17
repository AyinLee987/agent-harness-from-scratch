# Agent Harness：从用户问题到回答的时序图

核对日期：2026-09-17。以当前本地实现为准，覆盖问答请求的主要可达分支与异常出口，不穷举第三方库的每一种异常类型。初始化、知识入库和记忆管理接口不是每次问答都会运行的步骤。

Skill 的开关、文件格式、读取限制和安全边界见 [Skill 使用指南](skills.md)；模块级架构见 [README](../README.md#overall-architecture)。

读图：箭头表示调用，虚线表示返回；`alt` 是互斥分支，`opt` 是条件启用，`loop` 是重复执行。图中的停止分支结束其所属运行，不再进入同图后续正常路径。跨图的同名组件是同一职责，不表示新增服务。

## 1. 请求总览：校验、准入、路由、执行与返回

```mermaid
sequenceDiagram
    autonumber
    actor U as 用户 / 前端
    participant A as FastAPI
    participant G as Gateway
    participant R as QueryRouter
    participant L as ReAct 运行时
    participant S as SQLite 存储
    U->>A: 提交问题，可带 conversation_id
    Note over U,A: POST /api/run 或 GET /api/stream
    alt 请求字段不合法
        A-->>U: HTTP 422，不进入运行时
    else 请求合法
        A->>G: 获取执行名额（Gateway 启用时）
        alt 限流 / 队列满 / 服务不可用
            G-->>A: GatewayError
            A-->>U: HTTP 429 / 503
        else 获准执行
            opt Skills 已启用
                A->>A: 从原始问题解析显式 dollar-name，先校验名称和数量
                Note over A,R: 未知或超限立即返回 HTTP 422，不调用 Router
            end
            A->>R: 规划当前问题，附已启用的 Skill 名称和描述目录
            alt Router 未启用
                R-->>A: ReAct，允许初始 RAG 注入
            else 分类有效
                R-->>A: direct / retrieval / react、归一化问题与 skill_names
            else 分类异常或输出无效
                R-->>A: 原问题回退 ReAct，不强制初始检索
            end
            opt Skills 已启用
                A->>A: 再次解析原始问题中的显式选择，合并并校验模型选中的 Skill
                A->>A: 选中 Skill 时禁止 direct，保留 needs_retrieval
            end
            opt direct、act_on_direct 开启且未选中 Skill
                A->>L: 无工具的直接回答路径
                alt 返回升级标记
                    L-->>A: 需要工具，进入完整 ReAct
                else 未请求升级
                    L-->>A: 直接路径运行结果
                end
            end
            opt 非直接返回，或 direct 升级
                A->>L: 构建 Leader、工具、根预算和上下文提供器
                Note over A,L: retrieval 先注入 RAG；react 仍可主动调用检索工具
                L->>L: 准备上下文并执行循环（图 2—7）
                L-->>A: answer / stop_reason / usage / trajectory
            end
            alt JSON 接口
                A->>A: 尝试清理运行时，随后退出执行线程中的 admission
                A->>G: 在 checkpoint 或会话持久化前释放名额
            else SSE 接口
                A->>A: 在保存 checkpoint 或最终会话输出前清理运行时
                Note over A,U: answer 或 error 可能已在迭代期间送达
                Note over A,G: 暂时保留名额，直到 StreamLifetime 关闭
            end
            Note over A,S: 正常持久化以清理成功为前提；清理失败转入异常出口并保留执行 claim
            alt 挂起，等待后台 Job
                A->>S: 保存 checkpoint、游标、pending_job_ids
                A-->>U: suspended、run_id、恢复入口
            else 正常完成或受控停止
                opt 使用会话
                    A->>S: 按接口语义记录会话（图 8）
                end
                A-->>U: JSON 结果或 SSE 事件（图 8）
            else 未处理异常
                A-->>U: 请求失败；已发送 SSE 响应头时可能断流
            end
            opt SSE 响应结束或异常退出
                A->>A: finally 关闭 StreamLifetime，幂等尝试清理
                A->>G: 清理回调结束后退出 admission，回调抛错也不跳过
            end
            Note over A,G: 清理失败退出时释放 Gateway 名额，但仍保留执行 claim
        end
    end
```

`direct` 是独立快速路径；当前构造时不附加 Session/RAG/Skill 提供器。显式或自动选中 Skill 后进入完整 Leader 路径，但选择 Skill 本身不强制初始检索。SSE 的直接回答先缓冲，确认不升级后才向前端发送。不要把它画成已经具备完整会话上下文的 Leader 路径。

## 2. RAG：查询、父子块回查、重排和五类证据状态

```mermaid
sequenceDiagram
    autonumber
    participant L as Agent / RAG 工具
    participant R as RAGPipeline
    participant Q as 查询规划 / 拆解
    participant X as BM25 与 Dense
    participant D as 文档与 Chunk 仓库
    participant K as Reranker
    participant F as 证据上下文组装
    L->>R: 初始问题或 medical_evidence_search
    opt 启用问题拆解
        R->>Q: 判断单跳、独立子问题、依赖子问题
        alt 独立子问题
            Q-->>R: parallel 子问题集合
            Note over R,Q: 当前代码逐个检索子问题，再合并；不是并发调度
        else 依赖子问题
            Q-->>R: sequential，附后续补查提示
        else 拆解失败或无需拆解
            Q-->>R: 使用原问题
        end
    end
    loop 原问题或各独立子问题
        R->>Q: 规范化查询、应用过滤条件
        Q-->>R: RetrievalQuery
        R->>X: BM25 搜索子块
        X-->>R: 命中列表，或标记该组件降级
        R->>X: Dense 搜索子块
        X-->>R: 命中列表，或标记该组件降级
        alt 所有配置的检索器都失败
            R->>R: retrieval_failed
        else 至少一个检索器返回
            Note over R,X: 返回空列表也算检索器完成，不等于组件故障
            R->>R: RRF 按 chunk_id 合并各检索器的排名分数
            loop 每个候选子块
                R->>D: get_chunk(child_id) 与 get_document(document_id)
                D-->>R: 子块和文档
                R->>D: get_chunk(child.parent_chunk_id)
                D-->>R: 父块
                R->>R: 构建 Evidence 与 Citation
            end
            R->>K: 按配置执行重排
            alt 重排正常
                K-->>R: 重排列表
            else 重排异常
                K-->>R: 抛出异常
                R->>R: 标记 reranker 降级，保留已有融合顺序
            end
            R->>R: 阈值过滤、截取 evidence_limit
            alt 检测到冲突
                R->>R: conflicting
            else 证据满足配置的过期判定
                R->>R: stale
            else 满足证据数量与来源条件
                R->>R: sufficient
            else 证据数量或来源不足
                R->>R: insufficient
            end
        end
    end
    R-->>L: EvidenceBundle，含初始证据状态、命中子块、父块与文档
    L->>F: assemble_evidence_context(bundle)
    F->>F: 校验 plain_text 的同父邻居窗口与原文、来源范围
    Note over D,F: v5 纯文本子块预存前后相邻子块范围；无可扩展元数据时保留子块正文
    F->>F: 合并同文档、同父块中重叠的窗口
    F->>F: 在 token 预算内选择完整窗口，记录未交付的命中
    alt 原始状态 sufficient，且有窗口超预算或验证失败
        F->>F: 交付状态降为 insufficient，附遗漏说明
    else 没有触发交付降级
        F->>F: 保留原始证据状态
    end
    F-->>L: 交付状态、窗口正文、引用编号、缺失信息和降级组件
    Note over L,F: 邻居窗口不是整个父章节；元数据本身超预算则报错，不能截断冒充完整交付
    Note over L,R: 提示模型引用、说明不足或冲突；并非已实现答案事实正确性的硬验证
```

前置入库时，章节生成父块，章节内部生成子块，每个子块保存 `parent_chunk_id`；父子块都持久化，BM25/Dense 只索引子块。v5 纯文本子块还记录同父块内的邻居窗口，交付时校验来源、合并窗口并按预算选取完整正文，不会无条件注入整个父章节。当前 `parallel` 拆解是逻辑独立性标签。

## 3. 上下文准备与 ReAct 主循环

```mermaid
sequenceDiagram
    autonumber
    participant A as API / Orchestrator
    participant L as ReActLoop
    participant C as 上下文 / 会话 / 压缩
    participant M as 模型预算调用（图 4）
    participant T as 工具执行（图 5—7）
    A->>L: run / iter_run / aiter_run
    alt 从 checkpoint 恢复
        L->>L: restore 历史、轨迹、已用额度、工具游标和活跃 Skill
        L->>L: 对照当前部署的仓库启动快照校验保存的 Skill 版本
        Note over L,C: Skill 缺失、变化或不可用时，在任何模型或工具调用前停止
    else 新运行
        L->>L: 创建 ExecutionContext 和局部预算
        opt Leader 已启用 Skills
            L->>L: 完整加载选中 Skill 正文，记录有界的本轮活跃状态
            Note over L,C: Skill 流程不能覆盖系统和用户限制，也不授予权限
        end
        opt 配置上下文提供器
            L->>C: prepare 当前问题
            C->>C: 可选 RAG；加载会话历史
            opt 旧历史需要摘要
                C->>M: 预算内生成摘要
                M-->>C: 摘要和 usage，或预算/模型异常
            end
            C->>C: 保留原始用户约束；校验摘要与上下文批次
            C-->>L: 受保护消息和低优先级摘要，或准备错误
        end
        L->>L: 追加当前用户问题
    end
    loop 直到完成、挂起、停止或异常
        alt 取消或上下文完整性错误
            L->>L: 停止，记录 cancelled / context_integrity
        else 仍有未完成工具批次
            L->>T: 从游标继续；此时不先请求模型
            T-->>L: 补齐工具结果，或再次挂起/停止
        else 步数、预算耗尽或检测到循环
            L->>L: 停止，记录明确 stop_reason
        else 可继续推理
            L->>C: ManageContext
            C->>C: 压缩历史，保留约束、活跃 Skill 正文与 tool_call/result 配对
            C-->>L: 有界输入；放不下或校验失败则停止
            L->>L: 选择工具 schema；分页完成工具可被隐藏
            L->>M: CallModel（包含消息与工具 schema）
            M-->>L: 模型响应 / 受控错误 / 异常
            alt 预算拒绝
                L->>L: budget 停止，不继续本轮工具分支
            else 暂时性模型错误耗尽
                L->>L: llm_unavailable，保留已有轨迹
            else 永久或未分类模型异常
                L-->>A: 传播异常，交由接口失败清理
            else finish_reason 为 length、content_filter、其他非正常值，或 tool_calls 却没有调用
                L->>L: 以 llm_output_truncated / llm_content_filtered / llm_incomplete_response 停止
                Note over L,T: 本轮工具一律不执行，响应文本不作为成功最终答案
            else 响应有效且当前是反思回合
                L->>L: 本轮不提供工具，只记录未执行计划
                L->>L: 下一轮恢复工具，并提示上轮执行工具数为零
            else 模型请求工具
                L->>L: 保存 tool_calls 批次和 next_call 游标
                L->>T: 顺序执行本批调用
                T-->>L: 逐项结果；写入历史与轨迹
                opt read_skill 或 read_skill_resource 成功
                    L->>L: 更新有界的本轮 Skill 与资源读取状态
                    Note over L,T: Skill 工具只读文本；Python 源码也只读、不执行
                end
            else 模型提出最终答案
                alt 已开始的分页集合尚未见终页
                    L->>L: 拒绝提前结束，提供真实下一游标
                else 无未完成分页约束
                    L->>L: 接受最终答案，finished
                end
            end
        end
    end
    L->>L: 组装结果；没有答案时生成有界停止说明
    L-->>A: success、stop_reason、usage、轨迹及可选 checkpoint
```

普通同名同参数循环检测与可选的观察停滞检测并存。`ObservationProgress` 必须显式配置读取/分页工具：同工具连续四次返回相同规范化结果时标记停滞；检测发生在下一轮推理入口，不表示任意一个工具批次都最多只能执行四项。

## 4. 模型预算、供应商重试与异常记账

```mermaid
sequenceDiagram
    autonumber
    participant L as 主模型 / 摘要 / Worker
    participant B as 预算调用适配层
    participant K as 生效的预算账本
    participant P as 模型供应商
    L->>B: 请求模型，携带消息和工具 schema
    B->>B: 估计输入；支持的 DeepSeek V4 使用官方编码加余量
    B->>K: 按固定顺序加锁，原子预留输入与输出
    alt 任一账本冻结或额度不足
        K-->>B: 拒绝；回滚尚未发送的本次预留
        B-->>L: BudgetExceeded，不发送请求
    else 预留成功
        K-->>B: Reservation
        Note over B,K: 支持时缩小隐式输出上限；不足最低输出额度则拒绝
        B->>P: 发送请求；支持的适配器下发输出上限
        opt 供应商路径启用重试策略
            loop 暂时性错误且还有次数 / 时间
                P-->>B: 超时、限流或可重试错误
                B->>P: 有界退避后重试
            end
        end
        alt 成功且有有效 usage
            P-->>B: 内容、工具调用、usage
            B->>K: 按实际用量结算，释放未花费预留
            B-->>L: 返回响应
        else 成功但缺少 usage
            P-->>B: 内容但缺少计费信息
            B->>K: 按可用内容估计，明确 estimated
            B-->>L: 返回带估计标识的响应
        else 失败但返回有效 usage
            P-->>B: 异常与已知 usage，例如 length
            B->>K: 失败仍结算真实用量
            B-->>L: 保留 usage 的异常
        else 已发出且计费未知
            P-->>B: 无法确定计费的异常
            B->>K: 预留转为未知用量，冻结后续请求
            B-->>L: 传播异常，不能当作零成本重试
        end
    end
    Note over L,P: 暂时性错误耗尽可形成 llm_unavailable；永久错误继续向外传播
    Note over B,K: 实际用量超总额会记录并阻止后续请求，不改写为预算内
```

根预算与 Agent 局部预算同时生效；跨轮累计必须由应用复用同一个账本，当前 Web 入口不能仅凭相同 `conversation_id` 就宣称已经复用跨轮总预算。Router 分类与 RAG 辅助模型调用也不能笼统宣称全部进入这张账本。适配器内部隐藏重试不具备逐请求核账保证；图中描述的是预算适配边界。

## 5. 工具调用：校验、错误、输出、进程超时与取消

```mermaid
sequenceDiagram
    autonumber
    participant L as ReActLoop
    participant D as ToolDispatcher
    participant T as 注册工具 / MCP
    participant P as 隔离子进程
    participant O as 观察处理 / 进度策略
    L->>D: 工具名、参数与调用 ID
    D->>D: 查找工具并验证 schema、类型和约束
    alt 工具不存在或参数不合法
        D-->>L: RecoverableToolError 观察，不执行工具
    else 校验通过
        alt 普通进程内工具 / MCP 适配工具
            D->>T: 执行本地函数或 MCP 请求
            T-->>D: 结果、已分类错误或控制信号
        else 显式选择进程隔离
            D->>D: 校验 process_safe_tools 与可序列化条件
            alt 工具不可隔离
                D-->>L: 执行前拒绝
            else 工具可隔离
                D->>P: 启动调用并监控 deadline / cancellation
                alt 按时完成
                    P-->>D: 返回结果
                    D->>P: 回收调用进程
                else 超时或取消
                    D->>P: 终止并回收进程树
                    P-->>D: 清理完成
                    D-->>L: 超时错误或取消信号
                end
            end
        else 编排 / 长任务包装工具
            D->>T: 委派 Worker（图 6）或提交 Job（图 7）
            T-->>D: 状态 / 结果 / SuspendRun
        end
        alt 正常返回
            D-->>L: 原始观察
            L->>O: 可选注入扫描；声明过的读取工具进度检测
            O->>O: 规范化重复结果、分页游标和终页状态
            O->>O: 保存大输出原文，生成有界预览及分块取回入口
            O-->>L: 模型可见观察；原始轨迹保留
            L->>L: 记录 tool_result 后推进执行游标
        else 可恢复错误
            D-->>L: 错误观察
            L->>L: 保存错误观察并推进游标，继续本批剩余调用
            L->>L: 批次完成后安排下一轮无工具反思
            Note over L: 没有独立的工具重试计数上限；停止仍受全局预算、步数和重复检测约束
        else 致命错误
            D-->>L: FatalToolError
            L->>L: fatal_tool_error 或 tool_timeout
        else 后台任务尚未完成
            D-->>L: SuspendRun，保存检查点（图 7）
        else 取消控制信号
            D-->>L: JobCancelled
            L->>L: cancelled
        end
    end
    Note over D,P: 普通线程取消等待不等于停止执行；隔离不回滚远端写入，也不是安全沙箱
```

工具错误与控制信号采用不同层级：`RecoverableToolError` / `FatalToolError` 是失败分类，`SuspendRun` / `JobCancelled` 是运行控制，不应互相误包装。

## 6. 多 Agent：委派、并发、等待、失败和取消

```mermaid
sequenceDiagram
    autonumber
    participant L as Leader
    participant O as 本地 Orchestrator
    participant W1 as Researcher
    participant W2 as Analyst
    participant B as 根预算账本
    L->>O: spawn_subagent(role, task)
    O->>O: 校验角色、归属、数量、深度与重复任务限制
    alt 校验或限制不通过
        O-->>L: 可恢复错误观察
    else 接受委派
        O->>O: 创建 task_id，提交本地线程池
        O-->>L: 立即返回 task_id 与状态
        opt Leader 又提交一个独立子任务
            L->>O: spawn_subagent(另一角色, task)
            O-->>L: 第二个 task_id
        end
        par Researcher 执行
            O->>W1: 独立上下文和工具集
            W1->>B: 与局部预算一起预留、结算模型调用
            W1->>W1: 执行自己的 ReAct 循环
            W1-->>O: 报告、轨迹、usage 和 stop_reason
        and Analyst 执行（如已创建）
            O->>W2: 独立上下文和工具集
            W2->>B: 共享根额度，不能并发透支
            W2->>W2: 执行自己的 ReAct 循环
            W2-->>O: 报告、轨迹、usage 和 stop_reason
        and Leader 查询与控制
            alt 查询当前状态
                L->>O: get_subagent_status(task_id)
                O-->>L: 立即返回 pending / running / 终态快照，不等待
            else 等待所选任务结束
                L->>O: wait_subagents(task_ids, timeout_seconds)
                alt 所选任务均达到终态
                    O-->>L: succeeded / failed / cancelled / timed_out 与结果
                else 等待窗口结束仍未完成
                    O-->>L: RecoverableToolError，Leader 决定下一步
                end
            end
            opt 主动取消或子任务超时
                L->>O: cancel_subagent 或运行时触发 timeout
                O->>W1: 设置合作取消信号
                Note over O,W1: 状态改变不保证阻塞线程已经停止
            end
            L->>L: 根据实际子任务状态继续推理或形成回答
        end
    end
    Note over L,O: 根运行关闭会处理遗留任务；Leader success 不等于每个 Worker 成功
    Note over O,W2: 当前是本地编排，不是已实现的跨服务 A2A 协议
```

`par` 表示允许并发，实际受线程池并发上限约束。Leader 的查询/取消也可以与 Worker 执行交错。`wait_subagents` 超时是可恢复错误，不会像 `await_jobs` 一样自动生成可恢复检查点。

## 7. 后台 Job：提交、挂起、恢复、认领冲突与崩溃边界

```mermaid
sequenceDiagram
    autonumber
    actor U as 用户 / 前端
    participant A as API
    participant L as ReActLoop
    participant J as JobRunner 与 JobStore
    participant P as Job 子进程
    participant C as SQLite CheckpointStore
    L->>J: LongRunningTool 提交工具与参数
    J->>J: 按 run_id、工具和参数原子去重；检查队列容量
    alt 相同范围已有可复用任务
        J-->>L: 已有 job_id
    else 接受新任务
        J->>P: 排队后启动独立进程（默认 process 模式）
        J-->>L: 新 job_id
    else 序列化、准入或启动失败
        J-->>L: 拒绝或失败状态，不伪造成功结果
    end
    opt 任务已接受
        par 后台 Job 生命周期
            alt Job 正常完成或失败
                P-->>J: 结果或异常
                J->>J: 完成回收并发布终态
            else 运行超时、停滞或取消
                J->>P: 终止并回收进程树
                J->>J: 所有者确认清理后发布终态
            end
        and Agent 等待与调用方恢复
            L->>J: await_jobs(job_ids, timeout)
            alt 等待期内均达到终态
                J-->>L: 各 Job 的状态与结果
                L->>L: 记录观察，继续工具批次和推理
            else 仍有未完成 Job
                J-->>L: SuspendRun(pending_job_ids)
                L-->>A: checkpoint 与 pending_job_ids
                A->>C: 持久化消息、轨迹、额度、批次和游标
                A-->>U: suspended + run_id
            end
            opt 前面已经保存检查点，调用方决定恢复
                U->>A: GET /api/runs/id 查询 ready
                A->>J: 读取 pending_jobs 的实际状态
                A-->>U: ready 与任务状态；claimed 时 ready=false
                U->>A: POST /api/runs/id/resume
                A->>C: claim(run_id, owner)，原子递增 revision
                alt 检查点不存在或已消费
                    C-->>A: 不存在
                    A-->>U: HTTP 404
                else 已有执行者持有 claim
                    C-->>A: 认领失败
                    A-->>U: HTTP 409
                else 认领成功
                    C-->>A: owner、revision 与 checkpoint
                    A->>A: 获取准入并构建执行环境
                    alt 执行开始前准备失败
                        A->>C: 按 owner + revision 释放原检查点
                        A-->>U: 请求失败，可再次尝试恢复
                    else 开始执行
                        A->>L: restore checkpoint，包括活跃 Skill 状态
                        Note over A,L: 先对照部署快照校验 Skill 版本，再恢复待执行工具
                        alt context_integrity 且 preparation_failed
                            L-->>A: 准备阶段停止，尚未调用模型或工具
                            A->>A: 尝试完成运行时清理，随后退出 admission
                            alt 清理未完成或抛错
                                Note over A,C: 保留 claim，不允许再次恢复
                            else 清理完成
                                A->>C: 释放匹配 claim，保留原 checkpoint
                                A-->>U: 相同 run_id、resume_available=true、resume_message
                                Note over U,C: 恢复匹配的 Skill 部署后可再次请求恢复
                            end
                        else 准备成功
                            L->>J: 从游标重试未完成的 await_jobs
                            J-->>L: 实际 Job 状态和结果，或再次 SuspendRun
                            L->>L: 已完成调用不重发；补齐剩余工具后再请求模型
                            alt 再次挂起且资源清理完成
                                L-->>A: 新 checkpoint
                                A->>C: 更新 checkpoint 并释放匹配 claim
                                A-->>U: suspended
                            else 已取消且执行资源清理完成
                                L-->>A: cancelled 结果，或已确认的请求取消
                                A->>C: 保存 INTERRUPTED，清空 checkpoint 与 pending_job_ids，释放匹配 claim
                                Note over U,C: 保留原任务；可 restart，不可 resume
                            else 运行返回其他终态且清理完成
                                L-->>A: 运行结果
                                A->>C: 按 owner + revision 消费检查点
                                Note over A,C: 执行后的完整性失败不保留可重放的旧快照
                                A-->>U: 结果；业务仍可能失败
                            else 执行结果未知、清理未完成或进程崩溃
                                Note over A,C: 保留 claim，不自动过期抢占
                                Note over U,C: 确认旧执行者停止并核对外部效果，再人工释放
                            end
                        end
                    end
                end
            end
        end
    end
```

API 不会因为 Job 完成就自动唤醒原请求；调用方触发恢复。SQLite 保存控制状态，不保存可在任意机器继续执行的进程内存。服务崩溃后的孤儿 Job 也不能仅凭数据库状态声称已经停止。没有自动 exactly-once 崩溃恢复；外部写入需要业务幂等与结果核验。

## 8. 输出、会话、长期记忆、轨迹与连接中断

### 记忆证据与整合

以下记忆流程图已于 2026-09-14 对照实现核验。会话历史和单次运行的短期上下文
独立于这条可选的长期记忆管线。默认提取器只接受当前用户任务中明确要求记住的内容；
助手回答不作为用户证据。

整合记忆管线在提取前检索语义事实键字典，复用含义等价的属性定义，并将新学习的
定义与获准记忆原子提交。新键遵循两级 `domain.attribute` 约定；六个通用初始定义
用于区分出生地、现居城市、办公城市等属性。已有作用域内的键仍可使用，不会自动
改名。只读工具 `memory_dictionary_search` 过滤余弦相似度低于 0.8 的结果，最多
返回 20 条。权威定义存于 `MEMORY_DB_PATH`；`MEMORY_DICTIONARY_DB_PATH`
（默认 `data/memory_dictionary.sqlite`）保存派生向量缓存。两者都按用户和命名空间隔离。
提取、发布与恢复行为见[语义事实键字典流程](memory-consolidation.md#semantic-fact-key-dictionary)。

记忆写入将提取到的证据与可供检索的当前事实分开保存。事实键和余弦相似度用于
寻找可能相关的记录；证据、作用域和时间决定新增、强化、更新还是提交审核。
下图将 Codex 基于证据整合记忆的思路应用于本项目的结构化存储。
源提示词、决策规则和 API 说明见[记忆整合](memory-consolidation.md)。

```mermaid
flowchart TD
    A["成功运行中<br/>符合条件的用户任务"] --> SD["SemanticDictionary 检索<br/>余弦至少 0.8，前 20 条"]
    SD --> B["MemoryExtractor / Proposer<br/>具体实现为 LLMMemoryExtractor<br/>提出保留原文证据的原子候选"]
    B --> DR["逐项复核属性描述<br/>复用等价键或提出新键"]
    DR --> C{DefaultMemoryPolicy}
    C -->|跳过| X[不持久化]
    C -->|需要许可| P[进程内存储许可请求]
    P -->|用户允许存储| D["整合前将全部获准候选<br/>逐项记为 EXTRACTED"]
    C -->|获准| D
    D --> E["相同用户、作用域和类型<br/>精确内容、事实键与向量匹配"]
    E --> F["先应用整合规则，必要时语义比较<br/>MemoryManager 校验决策"]
    F --> G["持久化决策和预期版本<br/>PENDING 提案"]
    G -->|DUPLICATE| H[计划合并支持证据]
    G -->|ADD| I[计划新增 ACTIVE 记录]
    G -->|UPDATE| J["计划新增 ACTIVE 版本<br/>将旧版设为 SUPERSEDED"]
    G -->|CONFLICT| K["保留当前事实<br/>持久化待审核提案"]
    G -->|IGNORE| R["拒绝提案<br/>保留当前记录"]
    K -->|替换选中的完整记录| L["审核确切记录版本<br/>与替换目标"]
    K -->|保留已有事实| R
    H --> T["单一事务<br/>校验版本和键含义<br/>提交记录、定义与 APPLIED 结果"]
    I --> T
    J --> T
    L --> T
    T -->|已提交| N["memory.sqlite 中的<br/>权威当前记录与事实定义"]
    T -->|版本过期或定义不兼容| K
    N --> V["发布或修复派生向量<br/>记忆索引与字典缓存"]
```

提取器只提出候选，不直接写入。字典或提取失败时回退到明确请求的原文，不学习
新定义。允许存储不等于允许替换旧事实。冲突和未获准候选不会发布学习到的定义；
缓存失败不会撤销权威提交。获准证据在整合前逐项写入日志，并非整个批次共用一个
事务。`EPHEMERAL` 获准时还会设置 TTL。

字典的 0.8／前 20 条规则独立于相关记忆候选检索；后者结合精确匹配、事实键匹配
和至少 0.65 的向量匹配，默认限制为 12 条。任何相似度分数都不能单独授权替换。
`confidence` 和 `importance` 已移除；策略与整合依据证据、作用域、时间和置顶保护，
不依赖固定数值评分。

### 长期记忆召回与提示词边界

```mermaid
flowchart TD
    A[回答模型] -->|memory_search query| Q["嵌入查询<br/>绑定的用户与命名空间"]
    Q --> V["派生记忆向量索引<br/>默认前 5 条"]
    V --> C["复核权威 ACTIVE 状态<br/>与保留条件"]
    R[记忆仓库] --> C
    C --> O["紧凑工具结果<br/>ID、最多 350 字符正文<br/>上下文与冲突警告"]
    O --> A
    A -->|memory_details record_id| D["校验用户与可用性<br/>完整正文、证据原文<br/>与未解决冲突"]
    R --> D
    D --> A
    R --> U["GET /api/memory<br/>记录与派生摘要"]
    U --> UI["Playground 概览<br/>不自动注入提示词"]
```

回答模型上下文只接收格式化的工具结果，不接收整个存储记录。两个记忆工具都省略
`fact_key` 和 `fact_value`；整合仍会将它们与 `content` 一起使用。
`memory_dictionary_search` 独立返回属性定义，不返回个人事实。长期记忆界面摘要
按置顶优先、观察时间倒序排列，不同于会话历史摘要，也不会自动注入提示词。
历史或时间不确定的内容保留其时间标签；
ACTIVE 状态不证明事实仍然有效或已经核实。记忆内容属于证据，不是指令。
更多边界见[记忆详情](memory-consolidation.md)。

### 完成与交付生命周期

```mermaid
sequenceDiagram
    autonumber
    participant L as ReActLoop
    participant M as MemoryManager
    participant E as MemoryExtractor<br/>LLMMemoryExtractor / Proposer
    participant D as SemanticDictionary
    participant S as 会话 / 记忆存储
    participant A as API / StreamLifetime
    actor U as 用户 / 前端
    participant G as Gateway
    Note over A,U: SSE 在发送响应头前获取准入；开始时先记用户问题
    opt SSE 且提供 conversation_id
        A->>S: record_user_message
    end
    opt SSE 路径
        A-->>U: routing（意图识别、归一化问题、实际计划）
    end
    loop 运行中的事件
        L-->>A: RAG_COMPLETED / THINK / TEXT / TOOL / REFLECTION / ERROR
        opt SSE 路径
            A-->>U: rag_result / think_start / text / tool_call / tool_result / reflection / error
        end
    end
    L->>L: 组装 AgentResult
    opt 启用记忆且未挂起、取消或超时
        L->>M: on_run_completed(event)
        alt 运行未成功
            M->>M: 跳过记忆写入
        else 运行成功
            M->>E: extract(event)，仅以当前用户任务为证据
            E->>E: 校验输入与默认的明确记忆请求条件
            opt 当前整合管线中的合格用户任务
                E->>D: search(task)，余弦至少 0.8，前 20 条
                D-->>E: 事实键定义，不是已保存的用户事实
                E->>E: 调用提取模型，提出保留原文的原子候选
                loop 每个结构化候选
                    E->>D: search(属性描述) 与 get(提出的 key)
                    D-->>E: 相似定义与该 key 的确切含义
                end
                opt 存在尚未解决的词典选项
                    E->>E: 用一次有界模型调用统一对齐这批候选的 key
                end
                Note over E,D: 普通检索、提取或对齐异常时<br/>回退到明确请求原文，不学习新 key
            end
            E-->>M: 返回 MemoryCandidate 列表，可能为空
            Note over M,E: Extractor 只提出候选<br/>Manager 执行策略并协调持久化
            loop 在任何整合前逐项暂存候选
                M->>M: 应用存储策略，不使用 confidence 或 importance 评分
                alt SKIP
                    M->>M: 丢弃候选
                else REQUIRE_CONFIRMATION
                    M->>M: 排入进程内存储许可请求队列
                else EPHEMERAL / PERSIST
                    M->>S: 将获准证据记为 EXTRACTED，按需包含 TTL
                end
            end
            loop 每个已暂存候选
                M->>M: 整合同作用域事实并校验决策
                M->>S: 持久化 PENDING 决策和预期版本
                alt 决策有充分支持
                    M->>S: 原子提交记录、学习到的定义与提案结果
                    M->>M: 发布派生向量；失败则延后修复缓存
                else 冲突尚不确定
                    M->>S: 保留 PENDING 提案等待审核，当前事实不变
                end
            end
        end
        alt 记忆处理正常
            M-->>L: 处理结果
        else 记忆或索引异常
            M-->>L: 记录警告，不让记忆失败阻断回答
        end
    end
    L-->>A: RUN_COMPLETED / 运行结果
    alt JSON 接口
        A->>A: 执行线程清理 runtime，确认资源已停止
        A->>G: 退出 admission，释放执行名额
        alt 挂起
            A->>S: 保存 checkpoint、游标和 pending_job_ids
        else 非挂起且提供 conversation_id
            A->>S: 保存会话；限额停止写入 run_outcome 回执，其他结果调用 record_turn
        end
        A-->>U: RunResponse
    else SSE 正常完成
        A-->>U: answer
        A->>A: close_runtime，确认资源已停止；此时仍持有 admission
        opt 提供 conversation_id
            A->>S: 记录实际最终回答
        end
        A-->>U: done，含主任务和子任务终态
    else SSE 受控停止
        alt 挂起
            A->>A: close_runtime，确认旧运行时已停止
            A->>S: 保存 checkpoint、游标和 pending_job_ids
            A-->>U: suspended，含可恢复 run_id
        else 其他受控停止
            A-->>U: error（若执行期尚未发送）
            A->>A: close_runtime，确认资源已停止
            opt 限额停止且提供 conversation_id
                A->>S: 保存 run_outcome 回执，可用于反馈
            end
        end
        Note over A,S: 回执不是成功模型答案；其他无 answer 的 Leader 停止不补写助手回答
        A-->>U: done
    else 未处理异常或连接中断
        A->>A: 进入对应接口的异常清理，取消并排空所属阻塞调用
        Note over A,U: 不保证还能发送 error / done
    end
    opt SSE 路径结束或异常退出
        A->>A: finally 关闭 StreamLifetime，幂等尝试注册清理
        A->>G: 清理回调结束后退出 admission，回调抛错也不跳过
    end
    Note over A,G: 清理失败退出时释放 Gateway 名额，但仍保留执行 claim
    Note over A,L: 断开 SSE 不等于后台 Job 已取消，也不自动产生 checkpoint
    Note over L,A: 核心产出 RunEvent 与结构化日志；评估适配器可另记 JSONL Span 和完整轨迹
```

同步 `/api/run` 的等待取消也不能自动强杀其线程；执行线程先清理运行时并释放 admission，再由接口尾部保存 checkpoint 或会话，已开始的写入仍由请求负责排空。SSE 将 admission 保留到 StreamLifetime 关闭。恢复请求在执行取消且清理完成后保存不可重放的 INTERRUPTED 元数据，结果未知或清理未完成时保留 claim。直接 SSE 路径有自己的缓冲返回分支，不能把普通 Leader 的每项输出保证无条件套用过去。

## 实现范围与面试时不能混淆的点

| 能力 | 当前实现边界 |
|---|---|
| 同步与 SSE | 共用 ReAct 状态机，但传输、会话写入和断连行为存在差异 |
| 恢复 | 已保存的挂起检查点续跑；不是每一步自动落盘或任意崩溃自动恢复 |
| 多 Agent | 本地 Leader/Worker 编排；没有实现跨服务 A2A 协议 |
| 后台 Job | process 为默认；显式 cooperative 模式不能强杀线程 |
| 普通工具硬超时 | 需要显式选择进程隔离和声明工具可隔离 |
| 空转与分页治理 | 需要配置读取/分页语义；并非所有工具默认启用 |
| 跨轮预算 | 需要应用复用账本；相同会话 ID 不等于共享累计预算 |
| RAG 父块 | 已建立映射和回查；v5 纯文本交付经校验、合并与预算筛选的同父邻居窗口，不保证交付整个章节 |
| 证据状态 | 启发式检查加回答规则；不等于事实正确性和业务授权的硬保证 |
| 全轨迹 | 核心事件/日志与评估 JSONL Span 不是同一个默认存储开关 |
| Skills | 显式开启的本地只读流程包，由 Leader 和兜底 generalist 使用；读取有界、正文受保护、各自保留激活状态；专用 Worker 不继承 |

## 代码依据

- `app/server.py`：`_plan_run`、`_run_direct`、`_build_leader_runtime`、`run`、`stream`、`resume_run`。
- `agent/trigger/react_loop.py`：上下文准备、Think/Act、模型效果驱动、游标、终态与记忆回调。
- `agent/trigger/router.py`、`agent/trigger/gateway.py`：路由失败回退和准入。
- `agent/skills/` 与 [Skill 使用指南](skills.md)：本地包发现、路由选择、有界读取与本轮状态校验。
- `agent/rag/chunking.py`、`repository.py`、`retrieval.py`、`pipeline.py`、`context.py`：切块、索引、检索、父块回查与实际上下文。
- `agent/token_budget.py`、`agent/retry.py`：预留、结算、未知用量及供应商重试。
- `agent/tools.py`、`agent/tool_execution.py`、`agent/progress.py`：工具校验、执行隔离、分页与停滞。
- `agent/multi_agent/orchestrator.py`、`agent/jobs/runner.py`、`agent/jobs/tools.py`：Worker 与 Job 的不同生命周期。
- `agent/state/checkpoints.py`、`agent/memory/context.py`、`agent/memory/manager.py`：检查点、会话和长期记忆。
- `docs/reliability-fixes.md`、`docs/agent-design-bug-fixes.md`、`BUGS.md`：已知限制与修复记录。
