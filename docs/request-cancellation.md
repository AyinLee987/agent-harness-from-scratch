# HTTP request cancellation

Foreground agent executions now stop when their HTTP caller disconnects. This
applies to `POST /api/run`, `GET /api/stream`, and
`POST /api/runs/{run_id}/resume`. Restart the backend after updating the code.
The playground already aborts its request when the user stops a turn.

See the [disconnect cleanup sequence diagrams](disconnect-cleanup-sequence.md)
for signal ordering, separate HTTP and Worker capacity, and deferred cleanup.

## Ownership and propagation

`RequestCancellationMiddleware` creates one `ExecutionControl` for each request
and binds it through the complete ASGI application call. Its receive pump is the
only reader of the transport; a one-message queue preserves request-body
backpressure. It observes disconnects during quiet model/tool calls, including
ASGI 2.4, without waiting for another SSE token to expose a broken connection.
Successful response completion does not cancel the run.

On a disconnect before response completion, send failure, receive-pump failure,
or cancellation of the request task, the middleware sets the thread-safe
cancellation event **before** cancelling the async waiter.
Owned thread calls drain before runtime cleanup and admission release. Cancelling
an awaiter alone cannot terminate a Python thread.

Workers retain an explicit reference to their parent's control across executor
boundaries. Each Worker also owns its own event and finite deadline. Parent
cancellation reaches all its Workers; cancelling one Worker cannot cancel its
parent, siblings, or other HTTP requests. The request itself has no new total
deadline; existing provider, Worker, and sandbox limits remain in force.

| Stage | Cancellation behavior |
| --- | --- |
| Gateway queue | Checks cancellation while waiting and releases its queue entry without starting the agent. |
| Router | Preserves cancellation instead of turning it into a fallback route. |
| Async model stream | Cancels the active wait and closes the stream; no later answer is delivered. |
| Synchronous provider call | Stops at the next cooperative checkpoint or configured I/O timeout; retries and later stages do not continue. |
| Worker/tool waits and retry backoff | Check parent cancellation during bounded waits. |
| Process-safe local tools | Terminate and reap their isolated process and descendants. |
| MCP calls | Use the existing cancellation/cleanup path; remote termination still depends on the MCP server. |
| CubeSandbox calls | Use the existing whole-sandbox deletion path and retain the account lease until cleanup is confirmed. |
| RAG and memory | Observe control at existing stage, lock, and I/O boundaries. A native operation already running must return before Python can check cancellation. |

The Leader now uses process isolation for the same explicitly registered pure
and filesystem/CLI tools as Workers. Tool **object identity**, rather than a
matching name, determines whether that declaration applies. This prevents a
replacement tool with parent-memory state from silently losing its writes.
Shared adapters and injected third-party tools retain their in-process behavior;
they must cooperate with `ExecutionControl` to stop promptly.
Each isolated invocation starts a process, so even a short local tool now has
process-startup overhead. This change prioritizes a verifiable stop boundary;
it does not introduce a reusable process pool.

`leader.tool_timeout_seconds` in `config/agent.yaml` defaults to 120 seconds and
limits isolated Leader tools, including process startup. A disconnect requests
termination immediately; it does not wait for this timeout. If the OS cannot
confirm process termination, Leader cleanup retries while retaining HTTP
admission. Worker cleanup retains its separate Worker capacity through the
existing cleanup supervisor. Cleanup does not release capacity merely because
the client has gone away.

## Deliberate boundaries

- Already completed external side effects are not rolled back by cancellation.
- Durable Jobs have a separate lifecycle, job IDs, and explicit cancellation
  endpoint. Cancelling a foreground wait does not cancel an already submitted
  durable Job. Normal suspension and checkpoint/resume continue to work.
- A resumed execution with an unknown outcome retains its checkpoint claim;
  it is not automatically replayed. Once a cancelled execution's cleanup is
  confirmed, its original task is discoverable for explicit review and restart.
  Suspended checkpoints and interrupted tasks are available through
  `GET /api/runs` and the playground's **Fetch unfinished tasks** action. See
  [task recovery](run-recovery.md) for the distinction between Resume and restart.
- Upload/OCR, corpus publication, and account routes are outside this foreground
  middleware. Their existing timeout and capacity policies are unchanged.
- Detection starts when the ASGI server reports connection loss. Network failure
  detection and reverse-proxy behavior can delay that report.
- Arbitrary in-process Python/native code cannot be forcibly killed safely.
  Process isolation or a cancellable adapter is required for a hard stop.
- CubeSandbox propagation is covered with fake providers; this change does not
  establish that a local CubeSandbox cluster has been deployed or tested live.

## Verification

`tests/test_request_cancellation.py` drives actual ASGI requests and disconnects
with deterministic fake models. It covers routing, non-streaming execution,
resume claims, quiet SSE under ASGI 2.3 and 2.4, send failure, gateway queue
cleanup, request isolation, repeated task cancellation, and chunked request-body
delivery. It also starts real isolated tool processes through both the dispatcher
and the server's Leader wiring, verifies their PIDs have exited, and checks that
delayed writes do not happen.

Related execution-control, process, Worker, gateway, retry, MCP, sandbox, stream,
checkpoint, and server tests guard compatibility. No live model request or
production corpus mutation is needed for these checks.

Validation on 2026-09-13: 397 related tests passed in 83.85 seconds, including
22 HTTP cancellation cases. This was a targeted regression run, not a full
repository test run or a live remote-provider termination test.
