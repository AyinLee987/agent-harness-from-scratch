# Steering insertion points

This document describes the current implementation, checked on 2026-09-23.
There are **three logical safe-point categories, implemented at five code
locations**. They repeat as the ReAct loop advances; they are not three one-time
checkpoints at the beginning, middle, and end of a request.

## 1. What steering does

Steering adds requirements to an existing `request_run_id`. It does not cancel
the task, edit an in-flight model request, or interrupt a running tool.

Submit `POST /api/runs/{request_run_id}/steer` with a stable `submission_id` and
`text`. The endpoint only writes to the persistent queue. A successful response
means the addition was accepted, not that the model has already received it.
`GET` on the same URL returns the receipts and their current statuses.

For streaming requests, `request_started` supplies the ID before routing and
context preparation. Additions received during those stages wait for the loop.
Intake is separate from context insertion; it is not another safe point.

Source: [steer endpoint](<C:/Users/Li Zhuoyang/Desktop/agent/agent-harness-from-scratch/app/server.py:2134>).

## 2. A concrete example

Suppose the original task is "Compare the two plans", and the addition is
"Include operating costs".

- If the next model call has not started, the new requirement can be included
  when its prompt is prepared or rebuilt.
- If the model is already generating, it finishes its complete reply first.
  The loop then incorporates the addition and supersedes the old answer or
  unstarted tool plan.
- If a tool batch has already started, the batch finishes and its results are
  recorded before the addition is inserted. Existing results remain available
  to the next model call; steering itself does not replay them.
- If final commitment already succeeded, this is too late for the old run:
  a new addition is rejected with HTTP 409.

All continuation remains subject to the request's remaining budget.

## 3. All insertion locations

| Category / location | When it runs | What happens if an addition is found | Source |
| --- | --- | --- | --- |
| A1. Before preparing the next model call | At the beginning of `_think_node`, after routing any unfinished tool batch back to `_act_node` | Insert additions in order, then perform budget checks, context management, and tool selection using the updated requirements | [Line 1139](<C:/Users/Li Zhuoyang/Desktop/agent/agent-harness-from-scratch/agent/trigger/react_loop.py:1139>) |
| A2. Recheck immediately before `CallModel` | After context preparation and `THINK_STARTED`, which can yield control | Discard the unsent prepared prompt, remove the provisional step, and return to `think` to rebuild it; already-spent context-management tokens are not refunded | [Line 1230](<C:/Users/Li Zhuoyang/Desktop/agent/agent-harness-from-scratch/agent/trigger/react_loop.py:1230>) |
| B1. After a complete model response | After recording the response and validating its completion, before acting on tools or a final answer | Insert additions, mark the old draft/plan superseded, and return to reasoning without starting its tools | [Line 1348](<C:/Users/Li Zhuoyang/Desktop/agent/agent-harness-from-scratch/agent/trigger/react_loop.py:1348>) |
| B2. Recheck before committing a tool batch | At entry to `_act_node`, only while `assistant_recorded` is false | Catch additions arriving after B1; discard the still-unstarted batch and return to reasoning | [Line 1433](<C:/Users/Li Zhuoyang/Desktop/agent/agent-harness-from-scratch/agent/trigger/react_loop.py:1433>) |
| C. Before final answer commitment | On the final-answer path, before recording it as `final_answer` and entering `finish` | `CommitAnswer` atomically checks the queue. If a newer addition exists, commitment fails, `_poll_steering` inserts it, and the answer is superseded | [Lines 1409 onward](<C:/Users/Li Zhuoyang/Desktop/agent/agent-harness-from-scratch/agent/trigger/react_loop.py:1409>) |

A1 and A2 implement "before the next model call". B1 and B2 implement "after
the model returns, before its tool batch starts". C implements "before final
answer commitment". The rechecks cover additions arriving while preparation or
event delivery yields control; they do not mutate a call already in progress.

All five locations use the same insertion helper,
[`_poll_steering`](<C:/Users/Li Zhuoyang/Desktop/agent/agent-harness-from-scratch/agent/trigger/react_loop.py:1587>).
It reads items after `ctx.steer_cursor`, appends protected `role="user"`
messages, advances `steer_cursor` and `instruction_version`, and emits
`steer_applied`. "Protected" means retained during context management, not
promoted to system-instruction authority.

Tool selection and compression use
[`effective_requirements()`](<C:/Users/Li Zhuoyang/Desktop/agent/agent-harness-from-scratch/agent/state/context.py:155>):
the original task plus ordered additions, rather than only the first or last
user message. A late arrival after the last pre-call check waits for a later
safe point; it does not retroactively change the prompt sent to the provider.

## 4. The last insertion point and its atomic cutoff

The last normal-completion opportunity is **after the complete final reply
exists, but before `CommitAnswer` succeeds**. It is not the browser's `done`
event, the last visible token, or the closing of the HTTP connection.

`CommitAnswer` delegates to `store.try_finish(request_run_id, steer_cursor)`.
Enqueue and finish are serialized by the same store lock/transaction mechanism.
SQLite uses `BEGIN IMMEDIATE` for both operations; the in-memory store uses a
lock. The check and terminal-state update are not separate unlocked operations.

```mermaid
sequenceDiagram
    participant API as Steer API
    participant S as SteeringStore
    participant L as ReActLoop
    Note over S,L: The model has returned a complete candidate answer
    alt Addition wins the store transaction
        API->>S: enqueue(new addition)
        S-->>API: Accepted receipt
        L->>S: try_finish(steer_cursor)
        S-->>L: false: newer item exists
        L->>S: ReadSteering(after cursor)
        S-->>L: Ordered additions
        Note over L: Insert user messages, supersede draft, continue
    else Final commitment wins the store transaction
        L->>S: try_finish(steer_cursor)
        S-->>L: true: run marked finished
        API->>S: enqueue(new addition)
        S-->>API: SteeringClosedError
        Note over API: Return HTTP 409
    end
```

Source: [effect dispatch](<C:/Users/Li Zhuoyang/Desktop/agent/agent-harness-from-scratch/agent/trigger/react_loop.py:558>),
[finish predicate](<C:/Users/Li Zhuoyang/Desktop/agent/agent-harness-from-scratch/agent/state/steering.py:146>),
and [SQLite transaction](<C:/Users/Li Zhuoyang/Desktop/agent/agent-harness-from-scratch/agent/state/steering.py:233>).

A successful commitment closes steer admission before subsequent answer
delivery and cleanup. This transaction covers queue admission versus logical
completion; it is not a transaction over HTTP delivery or external side effects.
An exact retry of an earlier `submission_id` with identical text still returns
its existing receipt, including its current status, after completion. That is
deduplication, not acceptance of a new addition or reopening of the run.

## 5. Where insertion does not happen

| Arrival time | Handling |
| --- | --- |
| During model generation or streaming | Queue it; do not cancel or modify the in-flight call. Process after a complete valid response, subject to terminal error handling. |
| During an ordinary tool call | Queue it; let that call and the rest of its started batch finish before inserting. |
| Between two tools from the same model response | Still queue it. There is deliberately no steer poll inside the started batch's tool loop. |
| After a full tool batch | The next `_think_node` reaches A1. This is not a separate sixth insertion site. |
| During `wait_subagents` | A queued addition can make the wait return progress early. This is a wakeup, not an insertion site or Worker cancellation. |
| While suspended | Retain the queue. Resume uses the saved instruction and tool cursors before reaching an eligible safe point. |
| After successful final commitment | Reject a new addition with HTTP 409, even if the browser still looks busy. |

The batch becomes committed when its assistant `tool_calls` message is recorded
and `assistant_recorded` becomes true, before its first tool is dispatched.
Once committed, steering cannot discard its remaining calls. Each result is
recorded with its matching `tool_call_id`, then `next_call` advances. Only after
the batch completes does execution return to `think`.

Source: [batch commitment and loop](<C:/Users/Li Zhuoyang/Desktop/agent/agent-harness-from-scratch/agent/trigger/react_loop.py:1432>)
and [result recording](<C:/Users/Li Zhuoyang/Desktop/agent/agent-harness-from-scratch/agent/trigger/react_loop.py:1548>).
These are steering rules: explicit cancellation, fatal errors, and suspension
retain their separate control behavior. Steering does not override them.

## 6. Workers, recovery, and budgets

- **Leader only:** Workers run without the Leader's steering binding. Their
  dispatch version reflects requirements already submitted to the Leader's
  model, not merely the newest queued addition. Returned results retain that
  version so the Leader can decide whether to reuse them.
- **Wait wakeup:** `wait_subagents` first checks whether all requested Workers
  are terminal. Otherwise queued steering can return progress with
  `wait_reason="steering"`; unfinished Workers have `success=null`, not failure.
  The Leader records this tool result and finishes any remaining tools in the
  same batch before injecting the addition.
- **Resume:** Checkpoints preserve messages, `steer_cursor`, instruction version,
  budgets, and the pending tool cursor. An already-started pending batch takes
  priority over steering. A suspended wait may be polled again; its completed,
  recorded tool prefix is not replayed. This is not exactly-once side-effect
  execution across arbitrary crashes. Uncertain execution still needs
  reconciliation; external effects are not rolled back.
- **Budget or error termination:** Acceptance does not guarantee another model
  call. If the run must end before an addition reaches a model, the queued item
  becomes `unprocessed` with a reason. Steering does not reset spent steps or
  tokens, and budget/error exits do not force a final extra reasoning call.

Sources: [Worker dispatch version](<C:/Users/Li Zhuoyang/Desktop/agent/agent-harness-from-scratch/agent/multi_agent/orchestrator.py:257>),
[wait handling](<C:/Users/Li Zhuoyang/Desktop/agent/agent-harness-from-scratch/agent/multi_agent/orchestrator.py:371>),
[checkpoint fields](<C:/Users/Li Zhuoyang/Desktop/agent/agent-harness-from-scratch/agent/state/context.py:233>),
[resume priority](<C:/Users/Li Zhuoyang/Desktop/agent/agent-harness-from-scratch/agent/trigger/react_loop.py:1132>),
and [terminal receipt handling](<C:/Users/Li Zhuoyang/Desktop/agent/agent-harness-from-scratch/agent/state/steering.py:135>).

## 7. Shared entry points and visible statuses

`/api/run` and `/api/stream` drive the same ReAct graph, so the safe-point logic
is shared. The direct-answer agent also uses that loop; when steering supersedes
its response, it can hand off to the full Leader with the checkpoint and consumed
budget retained. Its direct-mode step ceiling can be promoted to the overall
request ceiling; this is not a reset of already-used steps or tokens.

Queue status and event names describe different stages:

| Receipt/event | Meaning |
| --- | --- |
| `queued` | Accepted into the durable queue; not yet submitted to a model. |
| `steer_applied` | Inserted into the loop's protected user context; receipt can still be `queued`. |
| `submitted` / `steer_submitted` | Submitted at the model-call boundary, rather than merely added to local context; this does not promise that the model will satisfy it. |
| `answer_superseded` | The old draft or unstarted plan has been replaced, not executed or finalized. |
| `unprocessed` | The addition was not submitted; show the terminal or rejection reason. |

If the backend is finished but the UI still sends to the old run, a 409 is shown
as "Unprocessed", with the text retained in the card. It is not automatically
resent. After the frontend fully returns to idle, sending text creates a new
turn in the same conversation, not steering for the old run.

Sources: [direct-agent configuration](<C:/Users/Li Zhuoyang/Desktop/agent/agent-harness-from-scratch/app/server.py:1278>),
[shared streaming driver](<C:/Users/Li Zhuoyang/Desktop/agent/agent-harness-from-scratch/app/server.py:3115>),
[submission marking](<C:/Users/Li Zhuoyang/Desktop/agent/agent-harness-from-scratch/agent/trigger/react_loop.py:1619>),
and [frontend receipt handling](<C:/Users/Li Zhuoyang/Desktop/agent/agent-harness-from-scratch/web/playground.html:2094>).

## 8. Verification references

- [Loop regression tests](<C:/Users/Li Zhuoyang/Desktop/agent/agent-harness-from-scratch/tests/test_steering_loop.py>): model-in-flight, pre-tool, between-tool, final-commit race, pre-call rebuild, exhausted budget, and resume cases.
- [Store regression tests](<C:/Users/Li Zhuoyang/Desktop/agent/agent-harness-from-scratch/tests/test_steering.py>): ordering, duplicate identity, concurrent acceptance versus finish, and SQLite persistence.
- [Server regression tests](<C:/Users/Li Zhuoyang/Desktop/agent/agent-harness-from-scratch/tests/test_server_steering.py>): synchronous, streaming, direct-answer, and resume paths.
- [Multi-agent regression tests](<C:/Users/Li Zhuoyang/Desktop/agent/agent-harness-from-scratch/tests/test_multi_agent_steering.py>): non-cancelling wait wakeup and submitted instruction versions.
- [Local live-provider report](<C:/Users/Li Zhuoyang/Desktop/agent/agent-harness-from-scratch/logs/live-steer/9e4c3f02.md>): two successful real-model smoke cases. The report is a local, Git-ignored artifact, not exhaustive proof of every concurrent boundary.

## 9. One-sentence summary

Steering queues requirements durably, injects them only before a model call,
after a complete reply but before its tools, or before atomic final commitment,
while preserving started tool batches, recorded recovery progress, and consumed
budgets.
