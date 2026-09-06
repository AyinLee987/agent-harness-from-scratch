Reliability fixes — 2026-09-05

The six reviewed defects are recorded as BUGS.md #25–30. This change preserves
the ReAct effect boundary and adds regression tests around the state transitions,
resource ownership and actual execution lifetime.

**Execution and resume**

An unfinished tool batch is part of ExecutionContext.state. Resuming runs the
interrupted wait and the remaining tools before another model call. The cursor
advances after recording an observation; completed calls are not replayed.
Older checkpoints infer the pending batch from trailing tool-call messages.

Checkpoint stores expose claim/release_claim/complete_claim with owner and revision
predicates. Concurrent resume gets HTTP 409; completed sequential replay remains
404. GET /api/runs/{id} reports claimed and ready=false while owned. Setup failure
releases the old snapshot; an unknown execution outcome retains its claim.
This deliberately avoids an automatically expired lease letting two live
executors overlap. After a crash an operator must verify the executor has stopped,
reconcile external effects, then release the matching claim. There is no automatic
exactly-once crash recovery in this release.

**Background tools**

Install the updated requirements. JobRunner now defaults to execution_mode="process".
cloudpickle supports Python tool functions and closures, but process memory is
independent: mutations to parent globals are not a result channel. Return a value,
write to an explicitly shared durable backend, or use JobContext heartbeat.

Tools capturing a live HTTP client, lock or other unpickleable object fail before
submission. Construct that client inside the tool. A library caller can choose
JobRunner(execution_mode="cooperative") for bounded, stateful code that needs the
same Python process. This mode cannot forcibly stop a thread.

Configuration under jobs in config/agent.yaml:

- execution_mode: process (or explicitly cooperative)
- max_parallel_jobs: 4
- max_queued_jobs: 64
- startup_timeout_seconds: 10.0 (worker-readiness deadline)
- max_duration_seconds: 3600.0 (starts when child initialization finishes)
- stall_timeout_seconds: 300.0 (tools accepting JobContext)
- dedupe_ttl_seconds: 900.0
- max_result_bytes: 1000000

The startup deadline is checked after the synchronous process launch returns;
it does not bound parent-side serialization or a stalled operating-system spawn
call. Cancelled queued calls keep their admission slot until a worker dequeues
them, preventing repeated submit/cancel from accumulating retained payloads.

A duration timeout includes a bounded process cleanup period. It does not promise
an instantaneous stop at the exact deadline. The parent contains descendants and
reaps the invocation before publishing an owned process job's terminal state.
Cross-runner cancellation records a request; the process owner observes it and
publishes cancellation after cleanup. Orphaned jobs cannot be reported stopped
merely because another service requested cancellation.

Deduplication is scoped to run_id plus tool/arguments. Active work remains reusable
regardless of TTL. Successful results are reusable while their original submission
is within dedupe_ttl_seconds; the TTL does not restart at completion. A fresh run
is a distinct scope. This prevents a
repeated submission from accidentally borrowing another run's execution.

Process mode uses multiprocessing spawn. Executable scripts that create a runner
must put their entry point under if __name__ == "__main__":. Do not load untrusted
cloudpickle payloads; serialization stays within the trusted local runtime.
This execution container manages lifetime, not filesystem/network authorization.

The regular MultiAgentOrchestrator remains a local cooperative runtime; it has not
been replaced with a distributed worker system. A blocked local tool needs its
own I/O timeout, or must be moved behind the background-job process boundary.

**Streams and tool inputs**

StreamLifetime holds admission across initialization, asynchronous body iteration
and ASGI response delivery. Cancellation drains in-flight blocking I/O before
allowing its admission slot to be reused. A request cancelled while waiting to
acquire admission releases any subsequently acquired slot.

Tools validate inputs before execution. Invalid arguments return a recoverable
observation, while a bug inside a correctly called tool remains fatal. Schema
validation handles Optional/Union/Any and checks nested and custom constraints.
job_context belongs to the runtime; the model cannot supply it.

**Verification**

New regression files cover strict resume transcripts, atomic claims across
SQLite connections, stream failure/cancellation boundaries, tool validation,
real process cleanup, and production configuration propagation. Tests use fake
models and temporary stores. No real model API call is required for these fixes.

Final local verification on Windows / Python 3.14:
- Full offline suite: 510 passed, 5 skipped (45.33 seconds).
- Background-job regression subset: 64 passed.
- Mock examples/basic_tools.py and examples/run_eval.py passed; the latter
  completed all 15 evaluation cases.
- git diff --check passed. One third-party chromadb deprecation warning remains.
