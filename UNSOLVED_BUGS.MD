# Unresolved Bugs and Reliability Gaps

Open findings below describe current limits and proposed work, not completed fixes.

## UB-001. External tool execution cannot always be confirmed after interruption

- **Recorded:** 2026-09-18.
- **Status:** Open. This entry records the problem; no runtime fix is implemented here.
- **Scope:** Generic side-effecting tools, checkpoint recovery, and CubeSandbox creation/cleanup.
- **Evidence level:** The generic recovery limitation is confirmed by code inspection. A resource appearing after DELETE returns 404 is a conditional provider-contract risk, not a reproduced CubeSandbox defect.

### Problem and impact

A checkpoint saying that a tool is unfinished means that the local runtime has no
confirmed result. It cannot distinguish a request that never reached the provider
from one that succeeded remotely before its response or local result was saved.
A request being accepted, a resource existing, code running inside that resource,
and successful business-task completion are different states.

Blindly retrying a non-idempotent tool can create duplicate resources or repeat
other external effects. Stopping ReAct, setting a threading.Event, killing a local
Worker, or destroying its sandbox cannot undo an external operation already accepted
or completed. A local lock, Redis key, or checkpoint transaction alone cannot make
the remote effect atomic with local persistence.

### Failure scenarios

**Unknown tool outcome:**

1. A saved checkpoint is about to execute a side-effecting tool such as create_vm.
2. The provider creates vm_123.
3. The local process dies before saving the result.
4. The old checkpoint still lacks confirmation of that tool's completion.
5. Replaying it without remote idempotency or reconciliation can create vm_456.

**Creation completes after cleanup initially finds nothing:**

1. The local reservation with harness_slot=S is committed before the create request.
2. The provider accepts the request; creation remains in progress.
3. The local Worker/process stops and recovery attempts cleanup.
4. Inventory is empty, or deletion of an already known remote ID reports not found.
5. The earlier creation finishes later, after the first cleanup attempt.

These are separate cleanup branches: the implementation does not send DELETE(S)
when S is only a harness_slot. It first queries metadata to discover the real
sandboxID. An empty lookup and a DELETE 404 must not be treated as equivalent evidence.

### Existing protections and their limits

- HTTP resume atomically claims a suspended checkpoint before execution. Claims
  survive restart and do not automatically expire into replay. Unknown outcomes
  remain blocked for reconciliation. This prevents blind concurrent/crash replay
  through that entry point, but does not determine what happened remotely.
- The tool cursor advances after observations are recorded in memory; the runtime
  returns a resumable checkpoint on suspension. It is not a per-operation durable
  journal atomically committed with arbitrary remote effects.
- Direct agent.run(resume_from=...) bypasses the HTTP ownership gate. A model may
  also request another tool invocation within the same run; a run-level claim
  alone does not deduplicate those business operations.
- CubeSandbox reserves a local sandbox_id in SQLite before POST /sandboxes and
  includes it as harness_slot, together with owner/session metadata. This closes
  the local window where remote creation could precede persistence of that label.
- harness_slot is a correlation label, not a PID, a remote idempotency guarantee,
  or proof that the user's code has started or finished.
- If the remote ID is unknown, cleanup persists STOPPING and queries matching
  metadata. An empty result retains the record and capacity. The reaper retries
  with five seconds between passes; a later visible sandbox can then be deleted.
- This conservative policy may retain a reservation indefinitely if no resource
  ever becomes visible. The session remains blocked and capacity remains charged.
- Successful eventual cleanup depends on durable local state, a running reaper,
  eventual inventory visibility, complete matching metadata, and reliable delete
  semantics. One nonempty inventory snapshot does not exclude later duplicates.

### Remaining gaps

1. There is no generic persisted operation protocol that can confirm whether an
   arbitrary external tool was accepted, is running, succeeded, or failed without
   producing an effect. Unknown external results require tool-specific handling.
2. CubeSandbox DELETE currently treats 404/410 as success and may remove the local
   tracking row. This assumes terminal absence. If the provider can report not
   found while creation of that same resource is still pending, a later resource
   can appear after local tracking has been discarded. The provider guarantee
   needed to exclude this sequence has not been verified.
3. The client does not establish remote cancellation tombstones or a create/cancel
   fencing protocol. An empty lookup, even repeated, is not proof that an earlier
   request can no longer execute.
4. Cleanup currently discovers and deletes orphan candidates; it does not turn a
   recovered resource into a confirmed tool result, advance the Agent cursor, or
   automatically release an unrelated checkpoint claim.

### Proposed direction — not implemented

- Persist a stable operation_id before each logical side-effecting operation,
  with tool name, argument fingerprint, owning run/call, attempt history, external
  operation/resource IDs, observed state, and authoritative result evidence.
  Retries must reuse the logical operation ID; run_id alone cannot distinguish
  different writes in the same run.
- Define each tool's capability contract: safe read retry, provider-enforced
  idempotency, authoritative status lookup, cancellation confirmation, and
  compensation support. Acceptance receipts must not be reported as completion.
- Prefer provider-enforced idempotency that covers the actual external effect
  and returns its original result. Reject incompatible parameters under the same
  key and document key retention and retry semantics.
- Query by operation ID when supported. Keep UNKNOWN distinct from an authoritative
  terminal failure with no side effects. An empty query cannot authorize a fresh
  non-idempotent retry while the original request may still arrive or finish.
- For creation cancellation, require a durable remote cancellation intent even
  before a resource exists. Creation and cancellation must coordinate atomically
  through a shared state machine or equivalent fencing; a separate check followed
  by creation would introduce another race. Verify the provider's finality contract
  before treating not-found as completed cleanup.
- Without those provider capabilities, retain conservative blocking, reconciliation
  records, and an explicit operator workflow. Document the safety/availability
  tradeoff instead of promising exactly-once external execution.

### Required regression and acceptance coverage

- Kill a test executor after remote acceptance/success but before local result
  persistence, reopen storage, and verify that no unprotected duplicate write occurs.
- Distinguish not-submitted, accepted/pending, succeeded, terminal no-effect failure,
  and unknown outcomes using provider-controlled receipts, not model assertions.
- Reopen SQLite while creation is pending; let initial inventory queries return
  empty, then expose the resource. Verify retained STOPPING state, blocked capacity,
  eventual cleanup, and capacity release only after valid confirmation.
- Exercise a known remote ID whose DELETE returns 404 before delayed creation.
  Either prove that the real provider forbids this sequence or ensure tracking
  and cancellation state survive it; do not count 404 alone as sufficient evidence.
- Cover delayed/incomplete inventory, multiple late matching resources, metadata
  loss, delete failure, repeated restarts, idempotency-key expiry, and operator
  reconciliation without accidentally replaying an old checkpoint.
- Verify that task status never claims RUNNING or SUCCEEDED solely because a
  harness_slot exists or a create request was accepted.

### Verification already performed

Code inspection and existing targeted regressions cover persisted checkpoint claims,
delayed creation responses, and retained capacity after cleanup failures.
A local-only simulation reopened a temporary SQLite database, retained STOPPING
after an empty lookup, blocked another creation, reopened the database again, and
then found/deleted a late resource using the reference provider.
That simulation did not kill a real Worker or exercise the deployed Cube control
plane. Real provider create/cancel finality and the known-ID 404 sequence remain
unverified. No remediation or full regression-suite pass is claimed by this entry.

### Relevant implementation

- [Checkpoint claims](agent/state/checkpoints.py): claim, release_claim, complete_claim.
- [HTTP recovery](app/server.py): resume_run; [request ownership](app/run_recovery.py).
- [Tool cursor and suspension](agent/trigger/react_loop.py): _tools_node and result checkpoint construction.
- [Sandbox reservations](agent/sandbox/store.py): _reserve and SQLiteSandboxStore.reserve.
- [Sandbox cleanup](agent/sandbox/manager.py): _stop, reap, _reap_loop.
- [Provider protocol](agent/sandbox/provider.py): create metadata, find, kill, and _request missing_ok handling.
- [Recovery policy](docs/run-recovery.md) and [sandbox lifecycle](docs/cubesandbox.md).
