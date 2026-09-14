# Discover and recover unfinished tasks

Unfinished requests belong to the authenticated account on the server. A page
refresh no longer requires a browser-held run ID to find them. Metadata is saved
before admission or routing, using `CHECKPOINT_DB_PATH` (default
`data/checkpoints.sqlite`), even when durable Jobs are disabled.

## Playground workflow

1. Select **Disconnect** to close the current foreground request. Cancellation
   signals the execution; resource ownership lasts until cleanup is confirmed.
2. After reconnecting or refreshing, sign into the same account and select
   **Fetch unfinished tasks**. **Refresh** and **Load more** explicitly request
   server state. Opening the page does not fetch or execute tasks automatically.
3. A suspended task with all dependent Jobs in terminal states offers **Resume**.
   This uses its saved checkpoint and original conversation. A task waiting for
   Jobs remains visible; refresh after those Jobs finish.
4. An interrupted task offers **Review and restart**. This restores the original
   task to the composer and opens its conversation. Review or edit it, then use
   **Send** to create a new execution. Selecting the action never runs it.
5. **Dismiss** removes an interrupted record from the list. It does not cancel
   independently running Jobs or undo earlier tool actions.

The UI blocks overlapping submissions and ignores late private responses after
an account or request changes. Task strings are displayed as text. Per-account
conversation history still comes from the existing conversation endpoint.

## API

All endpoints use the existing authentication cookie and request identity checks.
Mutations require `X-Requested-With: AgentPlayground`; the playground also sends
its account identity header to reject stale tabs.

| Endpoint | Behavior |
| --- | --- |
| `GET /api/runs?limit=20&cursor=...` | Return this account's unfinished tasks and `next_cursor`; limit 1–100 |
| `GET /api/runs/{run_id}` | Inspect one owned task without executing it |
| `POST /api/runs/{run_id}/resume` | Atomically claim a suspended checkpoint and return the existing `RunResponse` |
| `DELETE /api/runs/{run_id}` | Delete an unclaimed record; missing records return 404, owned executions return 409 |

The list envelope is `{"runs": [...], "next_cursor": null}`. Each row includes
`run_id`, `task`, `conversation_id`, timestamps, `status`, `pending_jobs`, `ready`,
`resume_available`, `restart_available`, and `message`. It excludes internal
checkpoints, executor tokens, user IDs, and Job result bodies. The read endpoints
do not invoke models or automatically resume anything. Pagination uses stable
descending `(created_at, run_id)` cursors, with the account filter in storage.

| Status | Meaning and action |
| --- | --- |
| `running` | Foreground execution, queued admission, or cleanup still owns the task |
| `suspended` | A saved checkpoint exists; Resume is offered only when `ready` is true |
| `claimed` | One resume attempt owns the checkpoint; concurrent resumes return 409 |
| `interrupted` | Execution stopped without a safe checkpoint; review before starting again |

`resume_available` identifies an unclaimed suspended checkpoint; `ready` also
requires every referenced Job to exist and reach a terminal state. A checkpoint
with no pending Jobs is ready. Failed or cancelled Jobs are terminal observations
for the resumed Agent to handle; they do not indicate successful tool execution.

## Ownership and failure boundaries

The request keeps one durable ID through running, suspension, and repeated
resume/suspension. A separate executor token and revision guard claims, releases,
and completion. SQLite uses transactions, WAL, and an account/cursor index;
separate connections cannot both claim the same checkpoint.

Completed requests leave the unfinished list. Ordinary interruption preserves
the original task, not a partially executed conversation as a replay checkpoint.
A cancelled resume becomes interrupted only after cleanup is confirmed. A
preparation failure that occurred before execution preserves its original
checkpoint. Unknown execution outcomes, cleanup errors, and process crashes keep
ownership blocked for operator reconciliation. There is no claim timeout or
automatic replay that could duplicate side effects.

New stream checkpoints also record whether their user message was already saved.
Resuming those checkpoints appends only the assistant response, preserving an
intentional repeated question while avoiding a duplicated recovered question.

At startup, older checkpoints gain the new schema. Records with a known owner in
the existing authentication resource registry are assigned to that same account.
Unowned historical records are not assigned to an arbitrary user. When auth is
disabled, discovery returns only unowned records; it does not expose account rows.
Use stable auth/checkpoint database paths when restarting the server.

Cancellation does not roll back completed actions. Durable Jobs remain separately
owned and may continue after foreground disconnection. Agent checkpoints also do
not snapshot a CubeSandbox VM: an expired or deleted workspace may lose files and
Python variables even when an Agent task can be resumed. See
[request cancellation](request-cancellation.md) and [CubeSandbox](cubesandbox.md).

## Verification

`test_checkpoint_discovery.py` covers both stores, migration, persistence,
pagination, ownership, and atomic transitions. `test_server_recovery.py` checks
authenticated discovery and actual ASGI execution/disconnection with fake models.
Existing checkpoint claim, cancellation, stream lifetime, authentication, and
playground regressions cover the surrounding execution and interface behavior.
These checks do not require a live model or deployed sandbox cluster.
