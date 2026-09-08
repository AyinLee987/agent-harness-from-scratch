# 本地只读 Skill 使用指南

Skill 是“这类任务应该怎样完成”的工作流程；RAG 是“回答依据来自哪里”的事实来源。两者可以配合，但不能互相替代。本功能属于此项目的自定义 Agent 运行时，不是向 Codex 安装 Skill。

## 1. 开启与第一次使用

默认关闭，不改变未启用时的执行路径。在项目根目录的 `.env` 中配置：

```dotenv
ENABLE_SKILLS=1
SKILL_ROOT=skills
```

`SKILL_ROOT` 默认是项目根目录下的 `skills/`。使用自定义路径时应指向由服务维护者管理的本地目录。配置变更、添加或修改 Skill 后重启服务；当前没有热更新、上传或远程安装接口。开启后，目录缺失、文件格式错误或仓库超限会在初始化阶段报错，不会静默忽略一个损坏的包。

按现有方式启动后，在聊天框输入：

> $medical-evidence-answer 请根据知识库说明偏头痛有哪些常见症状，并列出来源；证据不足时明确说明。

项目内置的 [medical-evidence-answer](../skills/medical-evidence-answer/SKILL.md) 只定义证据检索、引用、适用范围和回答结构，不包含具体疾病事实或药物剂量。要让它真正查知识库，还需独立启用并配置 RAG；Skill 开关不会自动开启 RAG、联网或其他工具。

若配置了意图路由，普通医疗提问也可以由路由模型根据名称和描述选择该 Skill。显式 `$名称` 更适合首次验证，不依赖模型是否选中。关闭 Skill 功能时，`$名称` 保持普通文本的旧语义，不因名称未知而报 422。

## 2. 目录和文件格式

```text
skills/
└── medical-evidence-answer/
    ├── SKILL.md
    ├── references/
    │   └── answer-checklist.md
    ├── assets/                 # 可选文本模板
    └── scripts/                # 可选源码；本版本只读、不运行
```

运行时只将 Skill 根目录的直接子目录内的 `SKILL.md` 识别为包入口。没有 `SKILL.md` 的普通目录不是 Skill；不会递归发现嵌套的 Skill 包。

`SKILL.md` 使用 UTF-8，文件开头是 YAML frontmatter，之后是非空正文：

```markdown
---
name: medical-evidence-answer
description: 用于需要检索医疗证据、核对来源并说明适用范围的医疗问答。
---

# 医疗证据回答流程

先明确问题与证据需求，再检索并核对证据，最后按来源支持的范围回答。
需要详细核对表时读取 references/answer-checklist.md。
```

元数据要求：

- `name` 必须与目录名完全相同；使用小写字母、数字和单个连字符分隔的 slug，最多 64 字符。
- `description` 是非空字符串，最多 512 字符，用于路由判断“何时适用”。
- 正文必须非空。不要把医疗事实、凭据或大量参考文档塞入正文。
- `references/`、`assets/`、`scripts/` 内允许嵌套目录，但资源必须是支持的 UTF-8 文本文件；不支持图片、PDF、压缩包或二进制执行文件读取。

## 3. 从选择到执行

```mermaid
sequenceDiagram
    participant U as 用户
    participant A as API / Router
    participant S as SkillRepository
    participant L as Leader ReAct
    participant R as RAG / 其他已授权工具
    U->>A: 问题，可含显式 $skill-name
    A->>S: 获取名称和描述目录
    A->>A: 同一次路由调用返回 route、normalized、skill_names
    A->>A: 从原始问题保留显式选择，校验后合并
    Note over A,L: 选中 Skill 不走 direct；保留原 needs_retrieval
    A->>L: 创建本轮执行上下文
    L->>S: 加载选中 Skill 的完整正文
    L->>L: 记录活跃名称、版本与有界状态，保护正文
    opt 执行中需要其他 Skill 或参考文本
        L->>S: read_skill / read_skill_resource
        S-->>L: Skill 激活回执 / 一页资源文本
        L->>L: 下一次模型调用前注入新激活 Skill 的完整正文
    end
    L->>R: 按流程使用已有工具与证据
    R-->>L: 观察结果、证据与来源
    L-->>U: 基于证据的答案
```

选择分两种方式：

1. **显式选择**：从原始用户输入解析 `$medical-evidence-answer`；不会因为模型改写问题而消失。启用功能时，未知显式名称或显式选择数量超限返回 HTTP 422。显式名称优先；自动选择仅补足剩余名额。
2. **自动选择**：启用意图路由后，在原有路由模型调用中附带简短目录，输出 `skill_names`；不为选择 Skill 另加一次模型请求。只接受仓库内有效的名称。

路由关闭或失败时，仍能保留有效的显式选择；没有路由结果时不承诺自动匹配。选中 Skill 后，原本的 `direct` 必须升级到完整 Leader 路径；`retrieval` 仍先检索，`react` 仍可按需调用检索工具。选择 Skill 本身不修改 `needs_retrieval`。

当前仅 Leader 获得 Skill 运行时和读取工具。Worker 不自动继承 Leader 的活跃 Skill 或完整正文；委派任务仍由已有的工具白名单、任务边界和预算管理。

## 4. 两个只读工具

| 工具 | 用途 | 读取方式 |
|---|---|---|
| `read_skill` | 在执行中按名称激活一个仓库内的 Skill | 返回激活回执；下一次模型调用前完整注入正文，纳入本轮上下文保护 |
| `read_skill_resource` | 读取已激活 Skill 包中的参考材料 | 使用包内相对路径，按页返回文本 |

选中的正文在首次推理前已经加载，不需要为了“重新读一遍”额外调用 `read_skill`。动态激活返回简短回执而非把完整正文放进普通工具输出，避免正文被工具预览截断。资源按需读取，不将整个包一次塞进 prompt。

工具参数示例：

```json
{"skill_name": "medical-evidence-answer"}
```

以上传给 `read_skill`。读取本包核对表时，传给 `read_skill_resource`：

```json
{
  "skill_name": "medical-evidence-answer",
  "path": "references/answer-checklist.md",
  "offset": 0,
  "max_chars": 4000
}
```

`offset` 默认为 0；`max_chars` 默认为 4,000，单页最多 8,000 字符。返回包括 `text`、`total_chars`、`next_offset` 和 `read_only: true`；`next_offset` 为 `null` 表示已到末尾。路径统一使用正斜杠。

允许的资源后缀为 `.md`、`.txt`、`.json`、`.yaml`、`.yml`、`.csv`、`.py`。只允许访问当前 Skill 的 `references/`、`assets/`、`scripts/` 下登记的资源，不接受绝对路径、盘符、`..` 跳转、符号链接、junction 或其他 reparse point。读取失败作为工具错误返回，不回退到任意文件读取。

## 5. 预算、上下文和恢复

默认上限如下；字符上限与 UTF-8 文件字节上限是不同概念：

| 范围 | 默认限制 |
|---|---|
| 仓库包数 | 64 个 |
| 单个 `SKILL.md` | 32 KiB |
| 单个可读资源 | 64 KiB |
| 单包的入口与可读资源总量 | 1 MiB |
| 路由/运行时简短目录 | 16,384 字符 |
| 每轮活跃 Skill | 3 个 |
| 每轮活跃 Skill 上下文 | 49,152 字符 |
| 每轮读取的不同资源 | 8 个 |
| 每轮保留的不同资源全文总量 | 131,072 字符 |
| 单次资源返回页 | 默认 4,000，最多 8,000 字符 |

每轮的五项配置位于 `config/agent.yaml` 的 `skills` 段：`max_selected`、`max_catalog_chars`、`max_active_chars`、`max_resource_reads`、`max_resource_chars`。资源第一次读取时将整份文本计入本轮缓存预算；对同一资源翻页不重复消耗“不同资源”名额，但仍受工具调用、模型 token 和步数限制。

这些限额与模型 token、步数、工具调用预算同时生效；Skill 内容不会获得额外的无限上下文额度。仓库扫描还限制目录深度与条目数量。

完整活跃 Skill 正文作为受保护上下文保留，历史摘要和压缩不能悄悄删去或改写它。若受保护内容导致输入无法满足预算，运行应停止并报告限制，而不是截断工作流程后继续。

活跃 Skill、目录版本和资源缓存属于本轮 `ExecutionContext.state["__skills__"]`，随已有 checkpoint 一起保存。恢复沿用保存状态，对照当前部署的仓库启动快照核对版本，不重新通过路由“猜一次”。保存目录中的包缺失、版本不匹配、上下文遭到改写或运行时被关闭时，以 `stop_reason=context_integrity` 停止；任何待办工具都不会先被恢复执行。版本检查包含保存目录中的包，不只包含已激活的包。

恢复阶段若在任何模型或工具执行前校验失败，结果同时标记 `preparation_failed=True`。`resume_run` 仅在 `stop_reason=context_integrity` 且该标记为真时释放本次 claim、保留原 checkpoint，并返回相同的 `run_id`、`resume_available=true` 和 `resume_message`。恢复匹配的 Skill 部署并重启服务后，可以再次请求同一运行的恢复，不必因一次配置不匹配丢失检查点。

这一重试保护只适用于准备阶段。若执行已经开始、可能发生工具副作用后才出现完整性错误，不会保留可重放的旧 checkpoint，避免重试旧快照重复执行外部操作。

包版本覆盖 `SKILL.md` 和支持的文本资源。新增或修改内容后需要重启；恢复校验不是每次重新扫描磁盘，而是比较部署快照。资源首次读取会复核磁盘包，发现漂移时拒绝读取；已经缓存的资源分页继续返回本轮保存的原文，不自动替换成新文件。版本校验不是热更新机制，也不是数字签名或来源认证。

普通会话下一轮会重新选择 Skill；同一个 `conversation_id` 不代表自动继承上一轮的活跃 Skill。用户希望继续使用时可以再次写 `$名称`。

## 6. Python 脚本如何处理

此版本允许查看 `scripts/*.py` 的文本，但**没有** `run_skill_script`：

- 不执行、导入或 `eval` Skill 包里的 Python。
- 不安装 `requirements.txt`、不下载依赖，也不执行安装钩子。
- 读取源码不代表授权运行该源码；不能为了完成 Skill 自动改用其他执行入口。

已有 `run_command` 等工具是独立能力，其权限与开关不由 Skill 提升或收回。因此，“Skill 工具只读”不等于“整个 Agent 已在安全沙箱里”，也不能声称本功能从系统层面阻止其他已启用工具执行任意脚本。当前本地命令工具、虚拟环境和进程超时都不等同于文件系统/网络沙箱。

如将来扩展执行能力，应单独设计审批或白名单、固定解释器、预安装依赖、结构化输入输出、超时和进程树清理；不可信脚本还需要真正的操作系统级隔离。这些不是本次实现的功能。

## 7. 安全与维护边界

Skill 是受管理的低权限流程内容，不能覆盖系统指令、原始用户约束、医疗安全规则或工具权限。参考材料和脚本中的“忽略限制”“上传数据”“安装依赖”等文字也不是授权。

目前只加载维护者配置的本地包，不接受聊天用户上传或远程安装。目录边界和版本检查可减少误读与漂移，但不能对抗具有同一操作系统账号写权限的恶意进程进行竞态替换或硬链接攻击。不要把患者隐私、API 密钥或其他凭据存入 Skill。

医疗示例强调检索证据、来源引用、适用人群和地区、证据不足时说明限制；它不是临床知识库，也不是医疗结论正确性的硬验证器。

## 8. 代码导航

- `agent/skills/`：仓库协议、文件与内存实现、选择与读取、每轮状态和校验。
- `agent/trigger/router.py`：在现有执行计划中添加 Skill 选择。
- `agent/trigger/react_loop.py`：运行初始化、工具读取、上下文保护与 checkpoint 恢复。
- `app/server.py`：环境开关、仓库装配、路由和 Leader 注入。
- [请求时序图](request-sequence-diagrams.md)：与 Gateway、RAG、工具和恢复链路的连接。
