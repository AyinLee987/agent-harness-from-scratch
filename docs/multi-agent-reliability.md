# Worker execution, delegation contracts, and capability selection

This work addresses items 2, 6, and 7 of the multi-agent review. It retains Leader/Worker thread scheduling and shared token budgets, uses the existing local tool process isolation, and does not depend on A2A or Redis.

## Worker execution time and cancellation

`ExecutionControl(deadline, cancel_event)` is created when a Worker actually starts executing. Its deadline uses `time.monotonic()` and includes Worker initialization and subsequent execution. A delegation contract's `timeout_seconds` can only shorten the server's `run_budget.subagent_timeout_seconds`. Time spent queued in the thread pool precedes the Worker timer; MCP queuing happens during Worker execution and counts against the same deadline.

Every model attempt, retry backoff, MCP queue/call, RAG stage, and retrieval lock wait uses the current remaining time. Advancing to another stage or starting a retry does not reset the Worker's timer. Cancellation and timeout use separate control signals that must propagate through ordinary error classification and RAG degradation branches.

`BoundedToolExecution` chooses an execution mode from explicit application declarations:

- `process_safe_tools`: execute in separate `multiprocessing` spawn child processes. The parent polls the deadline and cancellation, then terminates and reaps the tool and its descendants. Windows uses a Job Object.
- `bounded_tools`: retain shared service objects such as MCP/RAG and run in the current process; adapters must support bounded waits and cancellation.
- In strict mode, tools without a declared execution mode fail before execution. Declaring an arbitrary function by name does not automatically make it honor cancellation.

The server analyst's calculator/datetime tools use process execution; the researcher's actual fetch/RAG tools use local adapters that support control signals. `ReActAgent` accepts optional `execution_control`, preserving compatibility for calls without a control object.

MCP requests explicitly carry a control object and call ID across the Manager's persistent thread/event loop. Cancellation targets only that call, and the synchronous Future completes only after actual coroutine cleanup; shared connections are not closed to interrupt other Workers. Stopping a local request does not mean the remote service has stopped and does not roll back remote side effects.

### What the two states represent

| Field | Meaning |
|---|---|
| `status` | Task outcome: pending/running/succeeded/failed/cancelled/timed_out |
| `execution_state` | Actual execution lifecycle: queued/running/stopping/stopped |
| `finished_at` | Time the task outcome became final |
| `cancel_requested_at` | Time a cancellation or timeout stop was requested |
| `stopped_at` | Time execution and its managed resources were confirmed stopped |
| `usage_complete` | Whether the run has complete accounting, with no execution still active and no unsettled or unknown usage |

A timeout can initially produce `status=timed_out, execution_state=stopping`. Its execution slot stays occupied until resource cleanup is confirmed and the state becomes `stopped`. Late success cannot overwrite cancellation/timeout outcomes, but valid returned usage still enters the ledger. Failed JSON format validation also retains execution usage.

`orchestrator.close(timeout_seconds=2.0)` returns IDs of tasks that have not stopped and records incomplete cleanup. It can be called again to continue confirming cleanup. Its return does not mean arbitrary Python threads have been forcefully terminated.

The HTTP service takes responsibility for incomplete cleanup through `close_worker_runtime`: one shared background cleanup thread retains unfinished orchestrators, periodically retries bounded cleanup, and releases references once stopping is confirmed. The thread exits after all cleanup finishes. Normal requests do not create this thread. This preserves handles to unreaped processes after requests return without creating another cleanup thread for every lingering task.

The server uses shared in-process `WORKER_CAPACITY`, capped at the configured `max(1, gateway.max_concurrency) * run_budget.max_subagents`, to bound the total queued, running, and unreaped tasks across requests. Each root task still has its own `max_parallel_tasks`. Execution left by older requests continues occupying capacity so repeatedly creating orchestrators after requests finish cannot bypass the limit. Settings take effect when the service restarts; disabling the HTTP gateway does not remove this total Worker limit.

Python cannot safely forcefully terminate arbitrary threads. Custom SDKs, factories, and synchronous functions that ignore timeouts, and custom asynchronous operations that refuse cancellation, may remain `stopping`; interpreter shutdown may also wait for residual threads. Code requiring guaranteed forced termination should run in an isolated process with process-private dependencies recreated there. Process startup, operating-system scheduling, and cleanup can also add small delays.

## Delegation requests and output validation

Existing `spawn_subagent(role, task)` calls remain valid. New requests accept an optional `contract`:

```json
{
  "role": "auto",
  "task": "Calculate the gross margin for revenue of 100 and cost of 60, returning a decimal value.",
  "contract": {
    "expected_output": "Provide the gross margin and calculation formula",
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
    "success_criteria": ["The formula and calculation result are correct"],
    "timeout_seconds": 30,
    "max_tokens": 2000
  }
}
```

Omitting `allowed_tools` or setting it to null retains server permissions; an empty array prohibits tools. Requests can only narrow tools, time limits, and token allowances. They cannot set runtime identities such as root/owner or add unregistered tools. `required_tools` and `required_capabilities` must still be satisfied after restrictions are applied.

The first version supports text and JSON. JSON Schema supports object fields, array elements, types, required, additionalProperties, enum/const, and numeric/length bounds; it does not support complex validation such as references, regular expressions, or schema composition. Contracts are limited to 32 KiB, output schemas to 16 KiB, and output under validation to 64 KiB, with additional depth and node limits. Nonfinite numbers and duplicate JSON keys are rejected.

Results retain answer, success, stop_reason, trajectory, and tokens, and add:

- `execution_success`: whether Worker execution succeeded.
- `data`: the JSON value that passed format validation.
- `validation.status`: not_requested/not_checked/passed/failed.
- `validation.errors`: deterministic validation errors.
- `validation.unverified_criteria`: natural-language requirements that have not received semantic validation.

If a Worker finishes normally but omits fields, returns incorrect types, or produces unparseable JSON, the result is `execution_success=true`, `success=false`, and `error_type=contract_validation`. The original answer and usage are retained; the Worker is not automatically called again. Passing format validation does not establish factual or formula correctness, and a natural-language claim of compliance is not validation evidence.

Both `/api/run` and the `/api/stream` done event include subtask selection reasons, validation results, and actual execution states. A response is a snapshot at that time; when `usage_complete=false`, its token count cannot be treated as final, complete billing.

## Selecting Workers by actual capability

`AgentSpec` includes capabilities, aliases, tool_names, capability_tools, output_formats, enabled, and is_fallback. The server constructs role metadata and Workers from the same actual tool inventory. `capability_tools` declares which tools each capability depends on, preventing capability claims from surviving the removal of required permissions.

| Capability | Required tools |
|---|---|
| `web_fetch` | fetch__fetch; accesses known URLs and does not imply search-engine support |
| `medical_evidence` | medical_evidence_search |
| `calculation` | calculator |
| `datetime` | datetime |
| `analysis` | No dedicated tool requirement; general text analysis capability |

A researcher without fetch or RAG is excluded from dispatch. Explicit roles are first checked against hard constraints, without silently switching roles. `role="auto"` first filters by hard constraints, then matches only specialized Workers using Chinese/English capability labels, aliases, and descriptions. If no specialized Worker qualifies or its match score is insufficient, selection chooses the sole eligible fallback Worker. Specialized candidates that are too close still return ambiguous. If the fallback also fails hard constraints, selection returns no_match. Callers without a registered fallback role retain existing behavior.

Duplicate-task, concurrency, and shared-budget constraints apply after automatic selection resolves to an actual role; output contracts also contribute to duplicate-task fingerprints. Before execution, the tools actually supplied by the factory are checked again, and the tool catalog and dispatcher are synchronized. Even if the model insists on calling a removed tool, it will not execute.

## The generalist fallback with all available task tools

Role description:

> A general-purpose fallback Worker with all currently available task tools; prefer other specialized Workers capable of completing the task.

The Worker prompt further requires it to handle only the current delegated task, obey tool permissions and time/token budgets, report results only from actual actions and evidence, and identify failures and incomplete work. The Leader prompt and `is_fallback=true` selection rules both express preference for specialized roles.

- Tool scope: all enabled tools in `REGISTRY` when the run is built, including local file/command tools, tool extension packages, and MCP, plus enabled RAG, memory_search, read_skill, and read_skill_resource.
- Leaf Worker: subtask scheduling tools such as spawn/status/wait/cancel and Job submission/suspension control tools are not registered. Task tools configured as Jobs execute directly in their original form within the Worker and obey its deadline.
- Independent state: RAG uses the Worker's own citation counter. Skills share an immutable catalog and this request's preselection, while active lists and read counts belong to each execution context.
- Tool permissions: `allowed_tools` continues to use intersection only; fallback does not relax `required_tools` / `required_capabilities`. `required_tools` guarantees availability, not that the model actually calls them.
- Selection behavior: explicit `role="generalist"` delegates directly; `auto` prefers capable specialized roles. Failure of an existing Worker does not trigger automatic reruns or switching to generalist.

For example, with local file tools enabled:

```json
{
  "role": "auto",
  "task": "Read the local report.txt and summarize it in three conclusions.",
  "contract": {
    "required_tools": ["read_file"],
    "allowed_tools": ["read_file"],
    "expected_output": "Three conclusions supported by the source text"
  }
}
```

Generalist is selected when specialized Workers lack read_file. If the tool itself is disabled, dispatch is still rejected; no new permission is enabled.

Execution policies remain explicit: built-in tools, tool extension packages, and local file/command tools constructed by `build_registry` are declared process-safe by object identity. MCP, RAG, and memory retain shared objects and propagate execution control. Skills activate in the current context while forwarding pending cleanup state from underlying processes. Custom tools added or replaced at runtime do not inherit process execution permission merely by sharing a name; calls fail before execution when no policy is declared. Custom shared adapters must still implement cancellation and bounded I/O themselves. Python control signals cannot forcibly interrupt native SQLite I/O already in progress; the Worker stays stopping and retains its slot until that I/O returns.

Full tool permission and per-turn schema presentation are separate: generalist reuses the optional `tool_router`; when disabled in the current configuration, all permitted tool schemas are sent. The existing retriever's zero-match fallback and hard per-call context budget still have limitations. This work does not implement a new mechanism for loading schemas on demand.

## Follow-up work

The following still require separate consideration:

8. **Task retry and degradation policies**: choose retries, attempt limits, and alternative Workers by error type, and define idempotency and unknown-result handling for tools with side effects. This work does not automatically rerun contract failures or perform automatic failover.
10. **Trustworthiness of result synthesis**: check evidence, sources, and conflicts across Worker conclusions to determine whether the final conclusion is supported. This version's JSON validation guarantees structure only.

Relevant offline regressions cover actual process cleanup, retained capacity after cleanup failure, cancellation races, per-call MCP cancellation, RAG control signals, streaming model usage, contract errors, missing capabilities, and synchronous/streaming interfaces. Tests use local fake models and require no real model API.

## Validation for this work

On 2026-09-07, the full pytest suite ran against the current workspace on Windows / Python 3.14.7: **862 passed, 5 skipped**, in 69.79 seconds. Real model API keys were cleared in the test subprocess, and the 5 tests requiring real models were skipped; no paid models were called. There was one third-party Chroma deprecation warning. `git diff --check` passed. These offline results were not treated as real-model task success rates, nor was this full regression round claimed to cover all supported platforms and Python versions.

On 2026-09-08, after adding generalist, the full offline pytest suite ran in the same Windows / Python 3.14.7 environment: **1505 passed, 7 skipped**, in 113.40 seconds. After the final selection-reason wording and test-name changes, all 116 relevant regressions continued to pass. Coverage includes preference for specialized roles, fallback hard constraints, every enabled task tool, real file-tool child processes, shared MCP/memory calls, and independent Skill state. Real model API keys were cleared in the test process and no paid models were called; one third-party Chroma deprecation warning remained.
