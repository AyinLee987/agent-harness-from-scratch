# Disconnect cleanup sequence

Verified against the local implementation on 2026-09-13. The three diagrams
separate request cancellation, SSE cleanup callbacks, and deferred Worker
cleanup. They describe current behavior rather than adding runtime changes.

## 1. Detection, cancellation, and middleware exit

This request middleware covers POST /api/run, GET /api/stream, and
POST /api/runs/{run_id}/resume. The first branch explicitly distinguishes a
completed response from a foreground request that still needs cancellation.
The send-error branch originates in owned_send, not in a message from the client.

```mermaid
sequenceDiagram
    autonumber
    actor X as Outer caller
    participant T as ASGI transport
    participant P as Receive pump
    participant M as Request middleware
    participant A as Inner ASGI app task

    M->>A: Start app task with request ExecutionControl
    M->>P: Start the single receive pump
    Note over M,A: Every cancel() is idempotent<br/>If event is set, return<br/>Otherwise set event before cancelling the live app task

    alt Pump receives http.disconnect
        T-->>P: http.disconnect
        alt response_complete is true
            P->>P: Exit pump without cancelling
        else Response is not complete
            P->>M: Set disconnected and call cancel(client_disconnected)
            P->>P: Exit pump
        end
    else Pump receives an exception
        T-->>P: receive() raises an exception
        P->>M: Save receive_error and call cancel(receive_failed)
    else Response send fails
        A->>M: owned_send(message)
        M->>T: send(message)
        T-->>M: Raise OSError
        M->>M: Set disconnected and call cancel(send_failed)
        M-->>A: Re-raise the send error
    else Outer caller cancels the middleware task
        X->>M: Task.cancel()
        Note over M: Handle CancelledError below
    end

    opt A subsequent owned_receive() enters with disconnected true
        A->>M: owned_receive()
        M-->>A: Replay http.disconnect
    end

    alt Middleware await raises CancelledError
        M->>M: Snapshot externally_cancelled on handler entry
        M->>M: cancel(request_task_cancelled)
        M->>A: _drain(worker) with AnyIO and asyncio shields
        Note over M,A: Repeated cancellation does not abandon the app task
        A-->>M: App task finishes
        alt receive_error is recorded
            M->>M: Select receive_error for propagation
        else externally_cancelled or not disconnected
            M->>M: Select CancelledError for propagation
        else Clean disconnect with no external cancellation snapshot
            M->>M: Consume CancelledError
        end
    else Middleware await raises ExecutionCancelled
        alt disconnected is true
            M->>M: Consume ExecutionCancelled
        else No transport disconnect was recorded
            M->>M: Select ExecutionCancelled for propagation
        end
    else App returns normally or raises another exception
        M->>M: Keep normal completion or propagate the other exception
    end

    M->>P: finally cancels and drains the receive pump
    P-->>M: Pump has exited
    M-->>X: Return or propagate the selected exception
```

A successful final response-body send sets response_complete. The receive pump
checks that flag specifically for http.disconnect. Its receive-error path stores
receive_error and requests cancellation; owned_send sets disconnected on
OSError and re-raises that error after calling cancel.

The diagram expands the CancelledError handler, not a universal exception
policy: receive_error is re-raised there after _drain(worker). An
ExecutionCancelled signal has its own handler, and other exceptions propagate
through finally. The outer caller can be Uvicorn or another task owner.

externally_cancelled is sampled once on entry to the CancelledError handler,
before draining. Repeated cancellation during _drain is tolerated so it does not
abandon the app task; it does not update that earlier snapshot. Do not infer
that every cancellation arriving later is separately re-propagated.

owned_receive replays http.disconnect only for a call entering after
disconnected is true. It does not wake an earlier messages.get() already waiting
on an empty queue. Task cancellation and the shared control event are separate
from this downstream receive interface.

## 2. SSE resource cleanup and registered recovery callbacks

This diagram follows GET /api/stream. It separates the endpoint's close_runtime
wrapper from the close_worker_runtime helper and from RequestRun. Leader I/O
branches represent whichever operation is active. Workers are separate actors
in the next diagram.

```mermaid
sequenceDiagram
    autonumber
    participant A as SSE endpoint / response
    participant I as Leader calls / tool executor
    participant L as StreamLifetime
    participant C as Endpoint close_runtime
    participant H as close_worker_runtime helper
    participant G as HTTP admission
    participant Q as RequestRun

    A->>L: Register recovery.interrupt callback
    A->>L: acquire(_admission)
    L->>G: Enter admission context
    A->>L: Register close_runtime callback
    Note over A,G: Runtime is running when request cancellation arrives

    alt Async Leader model stream is active
        A->>I: Cancel pending chunk wait and close stream
        I-->>A: Cooperative stream cleanup finishes
    else Isolated Leader tool is active
        I->>I: Observe cancellation and terminate process tree
        I-->>A: Return after reaping or retain pending cleanup handle
    else Owned synchronous Leader call is active
        A->>I: run_in_thread drains the actual thread
        Note over A,G: Keep HTTP slot until thread exit
        I-->>A: Cooperative cancellation or I/O timeout or actual return
    end

    A->>L: finally / response owner calls aclose()
    L->>L: Start or reuse close task and shield it
    L->>C: Execute registered close_runtime callback
    C->>H: close_worker_runtime(orchestrator, execution_policy)
    H->>H: Close Workers and defer unfinished runtime as needed
    loop Leader tool processes still need reaping
        H->>I: cleanup_pending()
        Note over H,G: Keep HTTP admission until Leader reaping is confirmed
    end
    alt Helper raises after its cleanup finally
        H-->>C: Propagate original exception
        C->>Q: preserve_claim()
        C-->>L: Re-raise original exception
    else Helper returns nonempty unfinished IDs
        H-->>C: Return unfinished IDs
        C->>Q: preserve_claim()
        C-->>L: Raise RuntimeError for incomplete Worker cleanup
    else Helper returns no unfinished IDs
        H-->>C: Return empty list
        C-->>L: Return normally
    end
    Note over L,G: ExitStack continues even when a callback raises
    L->>G: Exit registered admission context
    L->>Q: Execute registered recovery.interrupt callback
    alt Request not started or already settled
        Q->>Q: No-op
        Note over Q: Includes preserved claim and completed or suspended records
    else Started and not settled
        Q->>Q: Save INTERRUPTED metadata and release claim
        Note over Q: Preserve original task without a replay checkpoint
    end
```

The registration order is recovery.interrupt, admission, then close_runtime.
ExitStack invokes them in reverse order. StreamLifetime owns and invokes these
callbacks but does not implement claim or interrupted-record business logic.
RequestRun.begin creates an owned record for a new request too; ownership is
not limited to resume requests.

The helper defers unfinished Worker runtimes and returns their IDs. If
runtime.close raises an Exception, it defers the runtime and propagates that
exception. Its finally retries pending Leader process cleanup before control
returns to the endpoint wrapper. The wrapper then preserves recovery ownership
and raises when unfinished IDs remain, or preserves ownership and re-raises a
helper exception.

RequestRun.interrupt is a no-op when the record has not started or is already
settled. That includes completed and suspended records as well as
preserve_claim. Otherwise it saves INTERRUPTED metadata without a replay
checkpoint and releases ownership.

StreamLifetime.close is idempotent and owns one ExitStack. aclose starts or
reuses one background close task and shields that task from its caller's
cancellation. Shielding is not itself a drain loop: the awaiting coroutine can
still receive CancelledError while the close task continues. The response
owner also requests closure when the body generator never starts. Admission
release belongs to the close stack, not to the lifetime of its cancelled waiter.

Arbitrary in-process code that never returns can keep its owned thread draining
indefinitely. An isolated process handle that cannot be reaped keeps Leader
cleanup and HTTP admission occupied. Neither cancellation nor returning a
logical timeout proves that physical resources have stopped.

## 3. Worker resources may outlive HTTP cleanup

HTTP admission and Worker capacity are separate semaphores. The Worker checks
its request's control through an explicit parent reference; this does not make
the Worker thread an isolated child process.

```mermaid
sequenceDiagram
    autonumber
    participant C as Endpoint close_runtime
    participant H as close_worker_runtime helper
    participant O as Orchestrator
    participant W as Worker
    participant E as Request ExecutionControl
    participant S as Cleanup supervisor
    participant K as Worker capacity

    opt Worker checks control after its parent request is cancelled
        W->>E: Follow parent_control during control.check()
        E-->>W: Raise ExecutionCancelled
    end
    C->>H: Close the runtime
    H->>O: close() with bounded wait
    O->>W: Set local cancellation and cancel queued futures
    O->>O: shutdown(wait=False, cancel_futures=True)
    Note over W,K: Started work keeps capacity until execution and resources stop

    alt Worker execution and resource cleanup finish
        W-->>O: Future exits and no pending cleanup remains
        O->>K: Mark STOPPED and release slot once
        O-->>H: Return empty list
    else Workers remain STOPPING
        O-->>H: Return unfinished task IDs
        H->>S: defer(runtime)
    else runtime.close() raises an Exception
        O-->>H: Raise original exception
        H->>S: defer(runtime)
    end

    Note over H,C: Helper first finishes its Leader cleanup finally<br/>Then returns IDs or re-raises the original exception<br/>The endpoint wrapper owns claim handling
    H-->>C: Return or re-raise after Leader cleanup

    opt A runtime was deferred
        Note over S,K: HTTP cleanup may finish while Worker capacity stays occupied
        loop Until execution has exited and resources are reaped
            S->>O: retry_cleanup()
            O->>W: Check exit and retry owned resource cleanup
            W-->>O: Still pending or confirmed stopped
        end
        O->>K: Mark STOPPED and release slot once
        O-->>S: No pending Workers
        S->>S: Drop retained runtime
        Note over S: Shared cleanup thread exits when all runtimes are clean
        Note over C,S: Supervisor does not finalize a preserved recovery claim
    end
```

Supervisor retries can start as soon as defer is called and run concurrently
with the helper's Leader cleanup and endpoint finalization. The diagram shows
that background work separately for readability, not as a strict start order.

The Future callback and retry cleanup path both reach an idempotent STOPPED
transition. The final release can occur from either path. A Future exiting is
insufficient when its execution policy still owns unreaped processes.
WorkerCleanupSupervisor retains the runtime object, not merely a counter, and
uses one shared lazy cleanup thread.

## Disconnect while queued

With a request control bound, gateway acquisition checks cancellation during
bounded waits of at most 50 milliseconds. Its finally removes that request's
queue entry. If acquisition races with cancellation, the post-acquire check
releases the newly acquired slot without starting Agent work. StreamLifetime
also has a late-acquisition release safeguard if its owner already closed.

## Non-streaming and recovery differences

- POST /api/run uses the same request cancellation middleware. Its execute
  thread owns admission with a context manager and closes the runtime before
  leaving that context. run_in_thread drains the real thread before propagating
  cancellation. Session/checkpoint finalization writes can happen after that
  HTTP execution slot has already been released; those writes remain owned
  and are drained before the request task exits.
- POST /api/runs/{run_id}/resume first claims a checkpoint. Cancellation before
  execution releases the unchanged suspended checkpoint. After execution
  begins, a confirmed interruption becomes INTERRUPTED with no replay
  checkpoint. An unknown outcome or unfinished cleanup retains the claim.
- GET /api/stream retains admission through its response lifetime. Once
  cleanup is confirmed, an interrupted request keeps its original task as
  discoverable restart metadata. It does not automatically resume from the
  point where the client disconnected.
- If cleanup failed or Workers were still stopping, preserve_claim keeps the
  record blocked for Resume, restart, and deletion. The cleanup supervisor does
  not subsequently finalize that durable claim; it requires outcome reconciliation.
- Already submitted durable Jobs keep their independent lifecycle. A
  foreground disconnect does not cancel them.
- Shared MCP connections, database stores, and service instances are not all
  closed for one user's disconnect. Per-call cleanup stops this request's
  work. Remote MCP termination depends on the server; completed external
  side effects are not rolled back.
- CubeSandbox calls use their adapter's deletion/cleanup path and retain the
  account lease until cleanup is confirmed. This is separate from the HTTP
  admission and Worker semaphores.

## Persistence depends on when cancellation happens

- With conversation_id, SSE records the user message when event_stream starts.
  A failure before that write completes cannot be described as an already saved
  question.
- Assistant persistence requires reaching the appropriate endpoint tail with a
  final answer. Answer delivery and storage are distinct steps, so a client may
  see an answer before a later disconnect prevents its storage.
- A cancelled or timed-out ReAct result skips its completion memory hook.
  Memory or answer writes completed before cancellation are not rolled back,
  and already started owned writes are drained.
- Durable Jobs remain independent. Existing external side effects and completed
  database writes are not undone by losing the foreground connection.

## Code and verification references

- [Disconnect detection and signal ordering](../app/request_lifetime.py):
  RequestCancellationMiddleware.cancel, read_messages, owned_send, and _drain.
- [Owned blocking calls](../agent/async_utils.py): run_in_thread.
- [SSE cleanup ownership](../app/streaming.py): StreamLifetime and OwnedStreamingResponse.
- [Endpoint registration and cleanup](../app/server.py): run, resume_run, stream.
- [Leader cleanup and Worker supervisor](../app/worker_cleanup.py): close_worker_runtime,
  WorkerCleanupSupervisor.
- [Worker STOPPED transition](../agent/multi_agent/orchestrator.py):
  close, retry_cleanup, _task_stopped, and _mark_execution_stopped.
- [Recovery record ownership](../app/run_recovery.py): RequestRun.interrupt and preserve_claim.
- Existing tests cover [ASGI disconnects and real process reaping](../tests/test_request_cancellation.py),
  [stream lifetime edge cases](../tests/test_stream_lifetime.py),
  [deferred cleanup ownership](../tests/test_worker_cleanup.py), and
  [recovery state after interruption](../tests/test_server_recovery.py).

The preceding source audit ran 11 existing focused cancellation, cleanup, and
recovery cases successfully. This documentation revision adds no runtime changes
or claims about live model, MCP, or remote sandbox termination.
