# PLAN — Phase 0 (measure) + Phase 1 (unblock the single process)

Tech lead: Claude. Implementer: Codex. Read `AGENTS.md` first — its voice, typing, naming,
error, test, README (§12) and BUGS.md (§11) rules apply to every change below.

## 1. Goal

Make one server process measurable and stop it from stalling under concurrent load, without
changing the architecture (still one uvicorn process, still SQLite).

- **Phase 0:** dependency-free Prometheus metrics (`/metrics`), an event-loop lag monitor, a
  latency-simulating mock LLM, and an asyncio load-test script that produces a JSON report.
- **Phase 1:**
  1. Queued requests wait **without holding a thread** (async admission with a bounded queue).
  2. Admitted runs execute on a **dedicated, sized thread pool**, separate from the default pool
     used by short storage calls.
  3. **No blocking storage or client construction on the event loop** in the streaming path and
     `/api/health`.
  4. **Provider HTTP clients are pooled and reused** (sync and async), instead of one client per
     request or per streamed call.

"Done" = every acceptance check in §10 passes, the full existing test suite still passes, and the
README/docs describe the shipped behaviour.

## 2. Tech stack & constraints

- Python: CI matrix 3.10/3.11/3.12; local dev is 3.14. New code must not add 3.11-only APIs
  (`asyncio.timeout`, `TaskGroup`, `except*`); use `asyncio.wait_for`. Note: the repo already calls
  the 3.11-only `Task.cancelling()` in `app/request_lifetime.py:125`; that pre-existing issue is
  **out of scope** — do not touch it, do not claim 3.10 compatibility was verified.
- FastAPI / Starlette / anyio / httpx / openai as already declared in `requirements.txt`
  (`openai>=1.0`; local install is 2.53). Use only SDK APIs present in both 1.x and 2.x
  (`OpenAI(...)`, `AsyncOpenAI(...)`, `.close()`, `await .close()`).
- Test command is `python -m pytest -q tests` (running from the repo root without `tests` also
  collects copies under `data/` and fails collection). Baseline before this work:
  **3368 passed, 37 skipped, 1 xfailed**.
- **No new runtime dependencies.** In particular no `prometheus_client`, no `locust`/`k6`.
- Windows and Linux must both work (no `fork`, no POSIX-only signals in new code).
- The working tree has uncommitted user work on branch `refact`. Do **not** commit, stash, reset,
  or revert anything. Only edit the files listed in §3. A snapshot of the pre-change tree exists at
  `refs/backup/pre-phase01`.
- Preserve every existing guarantee documented in `agent/async_utils.py`, `app/streaming.py`,
  `app/request_lifetime.py`, `agent/trigger/gateway.py`: an admission slot is released only after
  the worker thread that uses it has really exited, including after client disconnects and repeated
  cancellation.
- Behaviour with `gateway.enabled: false` stays "admit everything immediately".
- Library defaults (dataclass/constructor defaults) stay backward compatible; new limits are turned
  on in `config/agent.yaml`, not by changing code fallbacks.

## 3. Files to create / modify

```
agent/
  metrics.py                 NEW  dependency-free metrics registry + Prometheus text renderer
  loop_monitor.py            NEW  EventLoopLagMonitor
  llm_clients.py             NEW  LLMClientPool (+ default-pool accessors)
  run_executor.py            NEW  RunExecutor (sized ThreadPoolExecutor with gauges)
  async_utils.py             MOD  executor selection via ContextVar; use_executor()
  trigger/gateway.py         MOD  QueueFull, AdmissionTicket, async waiting, max_queue, metrics
  trigger/__init__.py        MOD  re-export QueueFull, AdmissionTicket
  llm.py                     MOD  pooled clients in OpenAILLM/DeepSeekLLM/BailianLLM; LatencyMockLLM; LLM metrics
  retry.py                   MOD  per-attempt metrics in call_with_retry
  trigger/react_loop.py      MOD  move validate/reserve/mark-steer off the event loop in _aperform
  __init__.py                MOD  re-export new public names (sorted, AGENTS.md §10.4)
app/
  config.py                  MOD  GatewayConfig.max_queue; new ServerConfig; load it
  metrics_http.py            NEW  MetricsMiddleware + install_metrics()
  streaming.py               MOD  StreamLifetime.acquire_ticket()
  server.py                  MOD  _admit(); run/stream/resume rewiring; lifespan; health; mock_latency provider; run metrics
  auth.py                    MOD  count storage-busy rejections
  sandbox.py                 MOD  count storage-busy rejections
config/agent.yaml            MOD  gateway.max_queue; new `server:` section
.env.example                 MOD  METRICS_*, MOCK_LLM_* variables
PLAN.md                      (this file; leave it in place)
scripts/loadtest.py          NEW  asyncio + httpx load generator with JSON report
docs/load-testing.md         NEW  how to run the load test, metrics glossary, baseline table
README.md                    MOD  observability/concurrency section (AGENTS.md §12)
BUGS.md                      MOD  entry for the event-loop-blocking steering write (AGENTS.md §11)
tests/
  test_metrics.py            NEW
  test_loop_monitor.py       NEW
  test_llm_clients.py        NEW
  test_run_executor.py       NEW
  test_latency_mock_llm.py   NEW
  test_server_metrics.py     NEW
  test_gateway.py            MOD  async admission cases
  test_stream_lifetime.py    MOD  acquire_ticket cases
  test_steering_loop.py      MOD  off-loop regression test
  test_checkpoint_claims.py  MOD  patch `_admit` instead of `_admission`
  test_request_cancellation.py MOD only if needed for the new admission path (keep every assertion)
  test_loadtest_script.py    NEW
  test_agent_config.py       MOD  GatewayConfig.max_queue / ServerConfig loading + validation
app/worker_cleanup.py        MOD  only if an accessor for the module supervisor is needed (§4.13 item 8)
web/README.md                MOD  only if playground-visible behaviour/docs change (AGENTS.md §12)
NOT to be edited: tests/test_provider_token_budget.py, tests/test_model_completion.py,
  tests/test_experience_service.py, app/request_lifetime.py (see §2 and §4.7)
```

## 4. Class-by-class spec

### 4.1 `agent/metrics.py` (NEW)

Module docstring: why a dependency-free registry exists (no `prometheus_client`; tiny surface; text
format 0.0.4 only; single process).

```python
DEFAULT_BUCKETS: Tuple[float, ...] = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0,
                                      10.0, 30.0, 60.0, 120.0, 300.0)
MAX_SERIES_PER_METRIC = 1000
```

**`class Counter`** — monotonically increasing value per label set.
- `__init__(self, name: str, help: str, labelnames: Sequence[str], registry: "MetricsRegistry")`
- `labels(self, **labels: str) -> "_CounterChild"` — label names must equal `labelnames` exactly,
  else `ValueError`. Values are coerced with `str()`.
- `inc(self, amount: float = 1.0) -> None` — only valid when `labelnames` is empty
  (`ValueError` otherwise). `amount < 0` → `ValueError`.
- `_CounterChild.inc(amount=1.0)`.

**`class Gauge`** — settable value.
- same constructor; `labels(**)` → child with `set(v)`, `inc(v=1)`, `dec(v=1)`; unlabeled
  `set/inc/dec` on the parent.

**`class Histogram`** — cumulative buckets + `_sum` + `_count`.
- `__init__(..., buckets: Sequence[float] = DEFAULT_BUCKETS)` — buckets sorted, strictly increasing,
  finite, non-empty (`ValueError`); `+Inf` is implicit.
- `labels(**)` → child with `observe(value: float)`; parent `observe` when unlabeled.
- `time(self, **labels) -> ContextManager[None]` — observes elapsed `time.perf_counter()` seconds on
  exit, including on exception.

**`class MetricsRegistry`**
- Fields: `_lock: threading.Lock`, `_metrics: Dict[str, object]` (insertion-ordered),
  `_callbacks: Dict[str, Tuple[str, Callable[[], float]]]`, `_dropped: int`.
- `counter(name, help, labelnames=()) -> Counter`
- `gauge(name, help, labelnames=()) -> Gauge`
- `histogram(name, help, labelnames=(), buckets=DEFAULT_BUCKETS) -> Histogram`
  - Registering an existing name with the **same type and labelnames** returns the existing metric
    (module re-import safe). Different type/labels → `ValueError`.
  - `name` must match `^[a-zA-Z_:][a-zA-Z0-9_:]*$` (`ValueError`).
- `gauge_callback(name, help, fn: Callable[[], float]) -> None` — a gauge sampled at render time;
  re-registering replaces `fn` (lifespan restarts in tests). An exception or non-finite value from
  `fn` is skipped for that render (never breaks `/metrics`).
- `unregister_callback(name) -> None` — idempotent.
- `render(self) -> str` — Prometheus text format: `# HELP`, `# TYPE`, then samples; label values
  escaped (`\\`, `\"`, `\n`); histogram emits `_bucket{le=...}` (cumulative), `_sum`, `_count`.
  Ends with `agent_metrics_dropped_series_total <n>`.
- `sample(self, name: str, **labels: str) -> Optional[float]` — test helper: current value of a
  counter/gauge child, or `_count` for a histogram child; `None` if absent.
- Series cap: when a metric already has `MAX_SERIES_PER_METRIC` children, a new label set is not
  created; the call becomes a no-op on a detached child and `_dropped += 1`.
- Everything thread-safe under `_lock` (children share the registry lock). `render()` copies the
  callback list under the lock, **releases it**, then invokes the callbacks — never call user
  callbacks while holding `_lock` (re-entry and lock-order deadlocks, e.g. a callback reading a
  gateway lock while another thread holds that lock and records a metric).

Module-level: `METRICS = MetricsRegistry()` — the process default. All instrumentation below uses
`METRICS`.

### 4.2 `agent/loop_monitor.py` (NEW)

**`class EventLoopLagMonitor`** — measures how late the event loop wakes up.
- `__init__(self, interval_seconds: float = 0.5, registry: MetricsRegistry = METRICS)`;
  `interval_seconds` must be finite and > 0 (`ValueError`).
- `async def start(self) -> None` — creates one background task on the running loop; idempotent.
- `async def stop(self) -> None` — cancels and awaits the task; idempotent; never raises
  `CancelledError` to the caller.
- `_run()` loop: `before = loop.time(); await asyncio.sleep(interval); lag = max(0, loop.time() - before - interval)`;
  observe `agent_event_loop_lag_seconds` (histogram, buckets
  `(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5)`) and set gauge
  `agent_event_loop_lag_last_seconds`.

### 4.3 `agent/run_executor.py` (NEW)

**`class RunExecutor(concurrent.futures.ThreadPoolExecutor)`** — a sized, instrumented thread pool.
It **must subclass `ThreadPoolExecutor`**: `loop.set_default_executor()` raises
`TypeError: executor must be ThreadPoolExecutor instance` for anything else (verified on 3.14).
- `__init__(self, max_workers: int, *, name: str, registry: MetricsRegistry = METRICS)`;
  `max_workers >= 1` (`ValueError`); `super().__init__(max_workers, thread_name_prefix=name)`.
- Fields: `_stats_lock`, `_active: int`, `_queued: int`, `name`.
- `submit(self, fn, /, *args, **kwargs)` (full signature) — under `_stats_lock` increment
  `_queued`; call `super().submit(wrapper)`; if that raises (e.g. after shutdown), roll the
  increment back and re-raise. `wrapper` moves queued→active on start and decrements active in
  `finally`. Add a done-callback: if the future was cancelled **before it started**
  (`future.cancelled()` and the wrapper never ran), decrement `_queued`. Every task is accounted
  exactly once.
- `shutdown(self, wait=True, *, cancel_futures=False)` — idempotent; unregisters gauge callbacks;
  delegates to super.
- Properties `active`, `queued`, `max_workers` (= `self._max_workers`).
- Gauge callbacks (unlabeled, name embeds the executor name; one naming scheme only):
  `agent_executor_<name>_active_threads`, `agent_executor_<name>_queued_tasks`.

Two instances exist in the server: `name="io"` (installed as the loop's default executor) and
`name="run"` (admitted agent runs).

### 4.4 `agent/async_utils.py` (MOD)

Add:
```python
_executor: ContextVar[Optional[concurrent.futures.Executor]] = ContextVar("run_executor", default=None)

@contextmanager
def use_executor(executor: Optional[Executor]) -> Iterator[None]: ...   # set/reset token

def current_executor() -> Optional[Executor]: ...
```
Change `run_in_thread`:
- If `current_executor()` is `None`: unchanged (`asyncio.to_thread`).
- Else: `context = contextvars.copy_context()`; define
  `def call(): _executor.set(None); return function(*args, **kwargs)` and submit
  `loop.run_in_executor(executor, context.run, call)`; wrap it as the `worker`
  (`asyncio.ensure_future`), then the **existing** shield/drain/cancel logic applies unchanged.
  - Context propagation is mandatory: auth `current_user`, steering, execution control, log context
    and token-budget scopes are all ContextVars.
  - Clearing the executor selection **inside** the worker's copied context is the
    nested-submission guard: if synchronous code in a run thread ever drives an event loop that
    calls `run_in_thread`, that call goes to the default pool instead of submitting back into the
    (possibly full) run pool and deadlocking. Test it with a 1-thread run pool (§8).
- Do not change `StreamLifetime.aclose()`'s own `asyncio.to_thread` cleanup path, and do not route
  Worker (`MultiAgentOrchestrator`) execution through this pool — it keeps its own executor.
- Docstring: document that the executor is chosen by context so the run's effect calls (tools,
  context management) inherit the run pool without threading a parameter through every call.

### 4.5 `agent/trigger/gateway.py` (MOD)

New exception: `class QueueFull(GatewayError)` — "the wait queue is at `max_queue`; nothing started".

New dataclass-like class **`AdmissionTicket`** (plain class, `eq=False` semantics):
- Fields: `trace_id: str`, `queued_ms: float`, `_release: Callable[[], None]`, `_lock`,
  `_released: bool`.
- `release(self) -> None` — idempotent, thread-safe; calls `_release` exactly once.
- `released` property.
- `__enter__` returns self; `__exit__(*exc)` calls `release()` and returns `False` (so it can be
  pushed onto an `ExitStack`).

**`ConcurrencyGuard`** (keep public API: `acquire(blocking=False, timeout=None)`, `release()`,
`available`):
- Keep the `threading.BoundedSemaphore`.
- Add `_waiters: Deque[Tuple[asyncio.AbstractEventLoop, asyncio.Event]]` under a
  `threading.Lock`.
- `release()`: release the semaphore, then pop the **first** async waiter (if any) and
  `loop.call_soon_threadsafe(event.set)`; a `RuntimeError` from a closed loop is ignored and the
  next waiter is tried. This is a wake-up hint, not a hand-off: the slot is only ever taken by a
  successful `acquire(blocking=False)`, so no slot can be lost to a cancelled waiter.
- `async def acquire_async(self, *, deadline: float, control: Optional[ExecutionControl]) -> bool`
  - first: `control.check()` if control; one immediate `acquire(blocking=False)` → `True`.
  - loop: `remaining = deadline - time.monotonic()`, if `<= 0` → `False` (deadline is checked
    **before** every retry, so an overdue waiter never takes a freshly released slot);
    `control.check()`; try `acquire(blocking=False)` → `True`;
    register `(loop, event)` at the tail of `_waiters`;
    `await asyncio.wait_for(event.wait(), timeout=min(0.05, remaining))` (timeout is not an error —
    it bounds how stale a cancellation/deadline check can be);
    always remove its own waiter entry in `finally` (identity match).
  - On `CancelledError` the waiter is removed and nothing was acquired; re-raise.
  - Must use `self.acquire(blocking=False)` (not the semaphore directly) so existing tests that
    monkeypatch `concurrency_guard.acquire` still observe the async path.
- Add `waiting` property → `len(_waiters)` (for metrics only).

**`RequestQueue`**: add `max_size: Optional[int] = None` constructor arg (`None` = unbounded,
`>= 1` otherwise, `ValueError`). `enqueue()` raises `QueueFull` when `size >= max_size`
(check-and-append under the same lock).

**`AgentGateway`**:
- Constructor gains `max_queue: Optional[int] = None` → `RequestQueue(queue_timeout, max_size=max_queue)`.
- Existing sync `admit()` stays (library users and `run()` use it). It now also records metrics
  (below) and can raise `QueueFull` from `enqueue`.
- New `async def admit_async(self, trace_id: Optional[str] = None) -> AdmissionTicket`:
  1. `trace_id = trace_id or self._trace_id_factory()` (exactly like sync `admit`);
     `control = get_execution_control()`; `control.check()` if present (pre-cancelled consumes
     nothing — same as sync).
  2. Rate limit → `RateLimitExceeded`.
  3. `queued = self._queue.enqueue(trace_id)` (may raise `QueueFull`).
  4. `try: acquired = await self._concurrency_guard.acquire_async(deadline=queued.enqueued_at + self._queue.queue_timeout, control=control)`
     `finally: self._queue.release(queued)`.
  5. Not acquired → `QueueTimeout`.
  6. After acquisition, `control.check()`; if it raises, release the slot then re-raise.
  7. Return `AdmissionTicket(trace_id, queued_ms, release=self._concurrency_guard.release)`.
  - Any `BaseException` after a successful acquire and before returning the ticket must release
    the slot. Use **one** post-acquisition `try/except BaseException: release; raise` guard that
    covers the control check, metric recording and ticket construction; metric recording must never
    be able to skip the release (wrap metric calls so they cannot raise).
- Metrics (both `admit` and `admit_async`), via `agent.metrics.METRICS`:
  - histogram `agent_gateway_admission_wait_seconds{outcome}` with outcome in
    `admitted|rate_limited|queue_full|timeout|cancelled`;
  - counter `agent_gateway_admissions_total{outcome}`.
  - Gauges (`free_slots`, `queued`) are registered by the server, not here (§4.11).

Docstring of `admit()` must be updated: the "blocks a thread" trade-off now applies only to the sync
form; the server uses `admit_async`.

### 4.6 `agent/llm_clients.py` (NEW)

**`class LLMClientPool`** — owns long-lived OpenAI SDK clients so requests reuse HTTP connections.
One pool belongs to one server lifespan and is bound to that lifespan's event loop.
- `__init__(self, loop: asyncio.AbstractEventLoop)` — the owning loop (the lifespan's running loop).
- Fields: `_lock: threading.Lock`, `_loop`, `_sync: Dict[key, OpenAI]`, `_async: Dict[key, AsyncOpenAI]`,
  `_closed: bool`. No weak references, no per-loop dictionaries.
- Key = `(api_key, base_url or "", float(timeout), int(max_retries))`. Never log the key.
- `sync_client(self, *, api_key, base_url, timeout, max_retries) -> Optional[OpenAI]` — create once
  under the lock, return the cached instance. Returns **`None` after `close()`**, and the caller
  then falls back to its own unpooled client (so a late caller during shutdown still works).
  The SDK import stays lazy (inside the method).
- `async def async_client(self, *, api_key, base_url, timeout, max_retries) -> Optional[AsyncOpenAI]`
  - Returns `None` (caller falls back to today's per-call create/close) when: the pool is closed,
    or the running loop is not `self._loop` (other loops — e.g. tests calling `asyncio.run` — never
    share this pool's async clients).
  - Cache hit → return it. Cache miss → construct **off the event loop**:
    `await run_in_thread(self._create_async, key, ...)` where `_create_async` builds the
    `AsyncOpenAI` and inserts it into `_async` **inside the worker**. `_create_async` holds a
    per-key `threading.Lock` and re-checks the cache before constructing, so concurrent misses build
    only one client. Because insertion happens in the worker, a cancelled caller cannot abandon the
    client: it is still cached and closed at `aclose()`.
- `def close(self) -> None` — sync clients only; marks closed; idempotent.
- `async def aclose(self, *, close_sync: bool = True) -> None` — must run on `self._loop`; marks
  closed, `await client.close()` for every async client (each in its own try/except, log and
  continue), then if `close_sync` run `close()` via `asyncio.to_thread`. Idempotent.
- Module functions: `set_default_client_pool(pool: Optional[LLMClientPool]) -> None`,
  `get_default_client_pool() -> Optional[LLMClientPool]` (module-level variable guarded by a lock).

### 4.7 `agent/llm.py` (MOD)

**`OpenAILLM`**
- Constructor gains keyword `client_pool: Optional[LLMClientPool] = None`. Resolve
  `pool = client_pool or get_default_client_pool()`.
- New private helper used by **all three** constructors (OpenAILLM, DeepSeekLLM, BailianLLM):
  `def _make_client(self, *, api_key: str, base_url: Optional[str], pool) -> Any` —
  `client = pool.sync_client(...) if pool else None`; if `client is None` build the current
  unpooled `OpenAI(api_key=..., base_url=..., **client_kwargs(self.retry_policy))`.
  Sets `self._client`, `self._client_pooled: bool`, `self._client_pool`.
  `DeepSeekLLM`/`BailianLLM` call `_make_client` instead of `OpenAI(...)` and accept the same
  `client_pool` keyword. Keep the SDK import lazy.
- **Compatibility with fixtures that bypass `__init__`** (e.g. `object.__new__(OpenAILLM)` + a fake
  `_client` in `tests/test_provider_token_budget.py:18-28`, `tests/test_model_completion.py:18`,
  `tests/test_experience_service.py:303-315`): every new attribute is read with
  `getattr(self, "_client_pooled", False)` / `getattr(self, "_client_pool", None)`, and missing
  attributes mean "unpooled, current behaviour". Do not edit those fixtures; their
  client-close assertions must keep passing.
- `close()`: pooled → no-op (the pool owns the client); else unchanged.
- `astream()`: credentials come from `self._client.api_key` / `self._client.base_url` exactly as
  today. If pooled: `aclient = await pool.async_client(...)`; if that returns `None`, or unpooled →
  today's create/close-per-call behaviour. A pooled `aclient` is **not** closed in `finally` (the
  `stream` still is).
- Metrics in `chat()` and `astream()`: counter `agent_llm_tokens_total{kind}` (`prompt`,
  `completion`) from the final usage; in `astream()` histogram
  `agent_llm_stream_first_token_seconds` (time from request start to first text/tool chunk) and
  histogram `agent_llm_stream_seconds{outcome}` (`ok|error|cancelled`).

**`LatencyMockLLM(MockLLM)`** (NEW, same module) — MockLLM answers, realistic provider timing.
- `__init__(self, *, min_ms: int = 2000, max_ms: int = 10000, token_delay_ms: int = 20, seed: Optional[int] = None, **kwargs)`
  — validate `0 <= min_ms <= max_ms`, `token_delay_ms >= 0` (`ValueError`). `random.Random(seed)`
  under a lock.
- `model = "mock-latency"`.
- `chat(messages, tools=None)`: draw a latency; wait with `get_execution_control().wait(seconds)` if a
  control exists, else `time.sleep`; return `super().chat(...)`.
- `astream(messages, tools=None)`: real streaming (overrides `BaseLLM.astream`, so the loop's
  `_streams()` treats it as streaming): compute the reply with `super().chat` (cheap), `await
  asyncio.sleep(first_token_latency)`, then yield the content split into ~4-character pieces with
  `await asyncio.sleep(token_delay_ms/1000)` between them, then any tool calls, a `usage` event
  and a `finish` event — exactly the event shapes `OpenAILLM.astream` yields.
- Also add `astream_with_budget` that delegates to `astream` (signature identical to OpenAILLM's),
  so the budgeted streaming path is exercised.

### 4.8 `agent/retry.py` (MOD)

In `call_with_retry`, around each attempt: histogram `agent_llm_attempt_seconds{operation,outcome}`
and counter `agent_llm_attempts_total{operation,outcome}`, outcome in
`ok|retryable_error|permanent_error|deadline`. Metric failures must never change retry behaviour
(wrap recording in `try/except Exception: pass`).

### 4.9 `agent/trigger/react_loop.py` (MOD) — `_aperform`, streaming `CallModel` branch only

Today, on the event loop: `self._validate_model_context(...)` (can read the experience repository)
and `self._mark_steer_submitted(ctx)` (a SQLite `BEGIN IMMEDIATE` write with a 30 s lock timeout).
Move **only these two** into worker threads. **`reserve_model_call` stays on the loop**: it acquires
a token-budget reservation, and `run_in_thread` discards a worker's result when the caller is
cancelled, which would leak that reservation (react_loop.py ~719 can only release a handle it
received). Its CPU cost is measured by Phase 0 (lag metric) and revisited later with data.

1. `self._validate_model_context(ctx, effect.messages)` →
   `await run_in_thread(self._validate_model_context, ctx, effect.messages)`. It acquires nothing,
   so a lost result on cancellation is harmless; its exceptions propagate as today.
2. Steering mark: remove the in-loop `if not model_started: self._mark_steer_submitted(ctx); model_started = True`.
   Instead, **inside the existing accounting `try:`** (the one whose `except BaseException` releases
   `pending_call` when `not model_started`), and **before** the first `pending_call.iteration_scope()`:
   ```python
   if control is not None:
       control.check()
   await run_in_thread(self._mark_steer_submitted, ctx)
   model_started = True
   ```
   So a cancellation during marking still releases the undispatched reservation
   (`PendingCall.release()` refuses reservations already marked started — token_budget.py ~300).
   Ordering is preserved: the provider request starts on the first `_next_stream_chunk`, after marking.
3. Do not change `_perform_effect` / the sync driver (they already run in threads).
4. Add a short comment explaining why (event-loop blocking; link the BUGS.md entry number).
5. Tests (§8): cancellation during marking releases the reservation (ledger back to its prior
   value) and leaves steering consistent; neither call runs on the loop thread.

### 4.10 `app/config.py` + `config/agent.yaml` (MOD)

- `GatewayConfig.max_queue: Optional[int] = None` (validate: `None` or int `>= 1`, in a
  `__post_init__`, `ValueError` with a clear message).
- New
  ```python
  @dataclass(frozen=True)
  class ServerConfig:
      io_threads: int = 32                    # default executor size (short storage/IO calls)
      execution_threads: Optional[int] = None # None -> 2 * gateway.max_concurrency (or 32 if gateway disabled)
      metrics_enabled: bool = False
      loop_lag_interval_seconds: float = 0.5
  ```
  with `__post_init__` validation (ints >= 1, interval finite > 0, bool type check).
  Add `server: ServerConfig` to `AgentConfig` and `server=_build(ServerConfig, raw.get("server"))`
  in `load_agent_config`.
- `config/agent.yaml`: under `gateway:` add `max_queue: 64` with a comment (requests beyond this
  many waiters get 503 immediately). Add a commented `server:` section:
  `io_threads: 32`, `execution_threads: null`, `metrics_enabled: false`,
  `loop_lag_interval_seconds: 0.5`.
- Env override: `METRICS_ENABLED` (`1/true/yes`) forces `metrics_enabled` on; `METRICS_TOKEN`, if set,
  is required as `Authorization: Bearer <token>` on `/metrics`. Document both in `.env.example`.

### 4.11 `app/metrics_http.py` (NEW)

- `class MetricsMiddleware` (pure ASGI, like `RequestLoggingMiddleware`):
  for `http` scopes, time the request; after the app returns, read
  `scope.get("route")` → `route.path` (path template) or `"unmatched"`; record histogram
  `agent_http_request_seconds{method,route,status}` and counter
  `agent_http_requests_total{method,route,status}`; `status` is the status code captured from
  `http.response.start` (`"0"` if none was sent). Exceptions are recorded with status `"500"` then
  re-raised. Must not consume or buffer the body (streaming responses pass through untouched).
  Skip `/metrics` itself.
- `def install_metrics(app: FastAPI, config: ServerConfig) -> None`:
  - if `metrics_enabled` (after env override): add `MetricsMiddleware` and a `GET /metrics` route
    returning `PlainTextResponse(METRICS.render(), media_type="text/plain; version=0.0.4")`;
    when `METRICS_TOKEN` is set, compare with `hmac.compare_digest` and return 401 otherwise.
  - when disabled: no route (404) and no middleware.
  - `/metrics` is outside `/api/`, so `AuthenticationMiddleware` does not cover it — this is why the
    token option exists; say so in the docstring and docs.

### 4.12 `app/streaming.py` (MOD)

Add to `StreamLifetime`:
```python
async def acquire_ticket(self, admit: Callable[[], Awaitable[Optional[AdmissionTicket]]]) -> None:
```
- `ticket = await admit()`; on any exception → `await self.aclose()` (same as `acquire`) and re-raise.
- If `ticket is None` (gateway disabled) → return.
- Under `_lock`: if not closed, `self._stack.push(ticket)` and return; if already closed, call
  `ticket.release()` (a late acquisition releases itself).
- There is no await between receiving the ticket and pushing it, so cancellation cannot leak it;
  keep that property and state it in a comment.
Keep the existing sync `acquire()` unchanged (still used by tests and by any sync factory).

### 4.13 `app/server.py` (MOD)

1. **Globals:** `RUN_EXECUTOR: Optional[RunExecutor] = None`, `LLM_CLIENT_POOL: Optional[LLMClientPool] = None`,
   `LOOP_MONITOR: Optional[EventLoopLagMonitor] = None`, `MODEL_NAME: Optional[str] = None`.
   Construct `GATEWAY` with `max_queue=CONFIG.gateway.max_queue`.
2. **`async def _admit(trace_id: Optional[str] = None) -> Optional[AdmissionTicket]`** —
   `None` when `GATEWAY is None`, else `await GATEWAY.admit_async(trace_id)`. Replaces the sync
   `_admission()` contextmanager (delete it; update tests that patch it — see §8).
3. **`_gateway_http_error`**: map `QueueFull` → 503 with `Retry-After: 1`.
4. **`_run_request`:** `execute()` no longer enters admission. New flow:
   ```python
   try:
       ticket = await _admit()
   except GatewayError as exc:
       raise _gateway_http_error(exc) from exc
   measurement = _RunMeasurement("run"); measurement.start()
   stop_reason = "error"
   try:
       with use_executor(RUN_EXECUTOR):
           result, subagents, routing = await run_in_thread(execute)
       stop_reason = result.stop_reason
   except (asyncio.CancelledError, ExecutionCancelled):
       stop_reason = "cancelled"; raise
   finally:
       try:
           measurement.finish(stop_reason)
       finally:
           if ticket is not None:
               ticket.release()
   ```
   `run_in_thread` only returns or raises after the worker thread exits (existing drain), so the
   release in `finally` happens after the thread is done — keep it that way.
5. **`resume_run`:** acquire the ticket **before** calling `execute` (i.e. before the checkpoint
   claim), same pattern as `_run_request`, and remove `with _admission():` from inside `execute`.
   Behaviour change to document in the README: a resume of an unknown/claimed run now consumes a
   rate-limit token and may wait for a slot before returning 404/409. A `GatewayError` now happens
   before any claim, so no claim needs releasing for it.
6. **`_stream_response`:**
   - Replace `await lifetime.acquire(_admission)` with `await lifetime.acquire_ticket(_admit)`.
   - In `_steered_events`, wrap each `__anext__` (and the final `aclose`) in
     `use_executor(RUN_EXECUTOR)` next to the existing `use_steering(...)`, so effect calls of an
     admitted streamed run go to the run pool.
   - `plan = await run_in_thread(_plan_run, task)` (routing can call an LLM) runs under
     `use_executor(RUN_EXECUTOR)`. Its result is a plain `RunPlan`, so a lost result on
     cancellation is harmless.
   - **Out of scope (deliberately):** moving `_build_leader_runtime`, `_direct_agent` and the
     pre-admission `_build_fast_llm()` off the loop. Moving them safely needs a
     cancellation-safe ownership hand-off for the constructed runtime. Instead: (a) the client pool
     is pre-warmed in lifespan (§4.13 item 8), so these calls no longer construct SDK clients on the
     loop; (b) record histogram `agent_runtime_build_seconds{endpoint}` around
     `_build_leader_runtime` in both paths, so Phase 0 shows whether moving it is worth it.
     Mention this as a known limitation in the README.
7. **Run metrics, owned by the lifetime of the run (not by a `with` block around the body):**
   helper class `_RunMeasurement(endpoint)` with `start()` (gauge `agent_runs_in_flight{endpoint}`
   inc, start time), `finish(stop_reason)` (exactly once: gauge dec, histogram
   `agent_run_duration_seconds{endpoint,stop_reason}`). The second and later calls are no-ops.
   - `/api/run` and resume: `start()` right after a successful `_admit()`, `finish(...)` in the same
     `finally` that releases the ticket (`stop_reason` from the result, else `"cancelled"` for
     `CancelledError`/`ExecutionCancelled`, else `"error"`).
   - stream: `start()` immediately after `acquire_ticket` succeeds; register
     `lambda: measurement.finish(last_stop_reason or "interrupted")` with
     `lifetime.add_cleanup(...)` right away, so unstarted bodies, ASGI failures and cleanup errors
     are still finished exactly once. The event stream sets `last_stop_reason` when it knows it.
   - Admission waiting is measured separately by the gateway histogram (§4.5), never included here.
8. **`lifespan`** (startup, in this order, before existing store setup):
   - `loop = asyncio.get_running_loop()`; create `io = RunExecutor(CONFIG.server.io_threads, name="io")`;
     `loop.set_default_executor(io)`.
   - `RUN_EXECUTOR = RunExecutor(execution_threads, name="run")` where `execution_threads =
     CONFIG.server.execution_threads or (2 * CONFIG.gateway.max_concurrency if CONFIG.gateway.enabled else 32)`.
   - `LLM_CLIENT_POOL = LLMClientPool(loop); set_default_client_pool(LLM_CLIENT_POOL)`.
   - Pre-warm (off-loop, failures logged and ignored — misconfiguration must still fail exactly as
     today on first use): `MODEL_NAME = await asyncio.to_thread(lambda: getattr(_build_llm(), "model", "mock"))`
     and `await asyncio.to_thread(_build_fast_llm)`. On failure `MODEL_NAME = None`.
   - Gateway gauges: `METRICS.gauge_callback("agent_gateway_free_slots", ..., lambda: GATEWAY.concurrency_guard.available)`
     and `agent_gateway_queued` (only when `GATEWAY` is not None).
   - `if metrics enabled: LOOP_MONITOR = EventLoopLagMonitor(CONFIG.server.loop_lag_interval_seconds); await LOOP_MONITOR.start()`.

   Shutdown (`finally`). Order matters, and each step gets its own `try/except` (log and continue)
   so one failure cannot skip later steps or the global resets:
   1. Stop `LOOP_MONITOR`.
   2. Drain foreground execution **before** closing stores: `await asyncio.to_thread(RUN_EXECUTOR.shutdown, True)`.
      (Uvicorn has already stopped accepting requests and waited for in-flight ones; this catches
      anything left.)
   3. Existing cleanup (sandbox, job runner, stores, MCP, RAG, memory, experience, sessions, auth),
      unchanged.
   4. Client pool: `idle = await asyncio.to_thread(_CLEANUP_SUPERVISOR.wait_until_idle, 5.0)`
      (`app/worker_cleanup.py` — import the supervisor or add a small accessor function there).
      `await LLM_CLIENT_POOL.aclose(close_sync=idle)`. Async clients must always be closed (the loop is
      ending). Sync clients stay open (log a warning with `pending_count()`) when retained Worker
      runtimes may still use them; the process is exiting anyway.
   5. `set_default_client_pool(None)`; reset `RUN_EXECUTOR`, `LLM_CLIENT_POOL`, `LOOP_MONITOR`,
      `MODEL_NAME` to `None`; unregister the gateway gauge callbacks.
   Do **not** shut down the default `io` executor manually (asyncio does it at loop close).
9. **`health`**: no `_build_llm()` on the event loop. Use `MODEL_NAME`; if `None`, compute it with
   `await run_in_thread(...)`. Add `"executor": {"active": ..., "queued": ..., "max_workers": ...}`
   when `RUN_EXECUTOR` exists and `"max_queue"` inside the gateway block.
10. **`_llm_for`**: new provider `"mock_latency"` → `LatencyMockLLM(min_ms=int(env MOCK_LLM_MIN_MS or 2000),
    max_ms=int(env MOCK_LLM_MAX_MS or 10000), token_delay_ms=int(env MOCK_LLM_TOKEN_DELAY_MS or 20),
    seed=env MOCK_LLM_SEED as int or None)`. Update the "Unknown model provider" message list.
    Document in `config/agent.yaml` comments and `.env.example`.
11. `install_metrics(app, CONFIG.server)` next to the other `install_*` calls.

### 4.14 `app/auth.py`, `app/sandbox.py` (MOD)

Wherever `storage.BUSY_ERRORS` is caught and turned into 503, increment counter
`agent_storage_busy_total{component}` (`auth` / `sandbox`). No behaviour change otherwise.

### 4.15 `scripts/loadtest.py` (NEW)

CLI (argparse), asyncio + `httpx.AsyncClient`, no other deps:
```
python scripts/loadtest.py --base-url http://127.0.0.1:8000 --scenario mixed \
    --concurrency 50 --duration 60 [--ramp 10] [--task "calculate 2 + 2"] \
    [--username U --password P] [--metrics-token T] [--output reports/loadtest-<ts>.json]
```
- Scenarios: `run` (POST `/api/run`), `stream` (GET `/api/stream?task=...`, read until `event: done`
  or connection end), `reads` (GET `/api/health`, `/api/tools`, `/api/runs`), `mixed`
  (60% stream / 20% run / 20% reads by a seeded RNG).
- Auth: if `--username` given, POST `/api/auth/login` (JSON) once and reuse the cookie; always send
  `X-Requested-With: AgentPlayground`.
- `--concurrency` virtual users, each looping until `--duration` elapses; `--ramp` seconds to start
  them linearly.
- Per request record: scenario, status (or exception class), latency; for stream also
  time-to-first-byte and time-to-first `event: token` (if any).
- Report JSON: config, per-scenario `{count, errors_by_status, rps, p50, p90, p95, p99, max}`,
  stream TTFB percentiles, and — if `/metrics` is reachable — a before/after diff of
  `agent_gateway_admissions_total`, `agent_event_loop_lag_seconds_count/_sum`,
  `agent_storage_busy_total`. Also print a short human-readable table.
- Exit code 0 even if requests fail (it is a measurement tool); non-zero only for usage errors or
  if the server is unreachable at start.
- Pure helper functions (`percentile(values, q)`, `summarize(records)`, `parse_prometheus(text)`)
  must be importable for unit tests.

### 4.16 `docs/load-testing.md` (NEW) and README

- How to start the server with the mock provider (`models.react.provider: mock_latency` via an
  `AGENT_CONFIG_PATH` copy, or env), `METRICS_ENABLED=1`, run the script, read the report.
- Metric glossary (every metric name in this plan, labels, meaning, what "bad" looks like).
- A baseline-results table template (columns: commit, scenario, concurrency, p50, p99, error %,
  max loop lag) — leave values empty; say they must be filled by a real run.
- README: add a short "Concurrency & observability" section (admission flow, executors, metrics,
  load test link, the resume admission-order change, `max_queue`), per AGENTS.md §12. Describe only
  shipped behaviour.

## 5. Data flow after the change

```
POST /api/run
  RequestCancellationMiddleware (ExecutionControl in ContextVar)
  -> _run_request
       await _admit()                       # event loop; no thread while queued
          RateLimiter -> RequestQueue(max_queue) -> ConcurrencyGuard.acquire_async (poll + wake hint)
       with use_executor(RUN_EXECUTOR):
          await run_in_thread(execute)       # RUN_EXECUTOR thread, context copied
             _plan_run -> _build_leader_runtime -> orchestrator.run_leader (Workers on their own pool)
       finally: ticket.release()             # only after the thread has exited
  short storage calls (recovery.begin, steering.register, session writes) -> default "io" executor

GET /api/stream
  _stream_response -> recovery.begin/steering.register (io executor)
    -> lifetime.acquire_ticket(_admit) -> ticket pushed onto StreamLifetime's ExitStack
    -> event_stream -> _steered_events: each anext under use_steering + use_executor(RUN_EXECUTOR)
         ReActLoop.aiter_run -> _aperform
            CallModel(streaming): _prepare_streamed_call (thread) -> _mark_steer_submitted (thread)
                                  -> pooled AsyncOpenAI stream on the loop
            tools / ManageContext / ReadSteering / CommitAnswer -> run_in_thread (RUN_EXECUTOR)
    -> lifetime.aclose() releases ticket after runtime cleanup
```

## 6. Data formats

- `/metrics`: Prometheus text exposition 0.0.4.
- `config/agent.yaml`: `gateway.max_queue: int|null`; `server: {io_threads, execution_threads,
  metrics_enabled, loop_lag_interval_seconds}`; `models.<tier>.provider: mock_latency`.
- Env: `METRICS_ENABLED`, `METRICS_TOKEN`, `MOCK_LLM_MIN_MS`, `MOCK_LLM_MAX_MS`,
  `MOCK_LLM_TOKEN_DELAY_MS`, `MOCK_LLM_SEED`.
- `/api/health` adds `gateway.max_queue` and `executor: {active, queued, max_workers}`.
- Load-test report JSON as in §4.15 (document the schema in `docs/load-testing.md`).
- 503 for `QueueFull` with `Retry-After: 1`; body `{"detail": "<message>"}` like the other gateway errors.

## 7. Error handling & edge cases (each needs a test where marked ✱)

1. ✱ Client disconnects while waiting in `admit_async` → waiter removed, queue size back to 0, no
   slot consumed, `ExecutionCancelled`/`CancelledError` propagated.
2. ✱ Cancellation lands after the slot was acquired but before the ticket is returned → slot released.
3. ✱ Disconnect during execution → slot is released only after the run thread exits (existing
   `test_request_cancellation.py` cases must still pass unchanged in their assertions).
4. ✱ `max_queue` reached → `QueueFull` (503) without waiting, rate-limit token already consumed
   (document it), queue size unchanged.
5. ✱ Queue timeout counts from enqueue time, which is now at the start of admission, not after
   a thread became free (no hidden executor backlog before the timer). Authentication and the
   recovery/steering writes still happen before admission.
6. ✱ Late ticket after `StreamLifetime` closed → released immediately.
7. ✱ A woken waiter that loses the race to a sync `admit()` just waits again (no lost slot,
   `available` returns to max after all exits).
8. ✱ `run_in_thread` with an executor propagates ContextVars (user, execution control, steering).
9. ✱ `RunExecutor.submit` after shutdown → `RuntimeError`; active/queued counters return to 0 after
   exceptions.
10. ✱ `LLMClientPool` returns the same client for equal keys, different for different keys; async
    clients differ per loop; `OpenAILLM.close()` with a pool does not close the shared client;
    `astream` with a pool does not close the shared async client.
11. ✱ Metrics: label mismatch → `ValueError`; series cap increments dropped counter; callback that
    raises is skipped; render escapes label values.
12. ✱ `/metrics` 404 when disabled; 401 with wrong token; 200 text when enabled.
13. ✱ Streaming `CallModel` path: `validate_context` and `mark_submitted` do **not** run on the
    event-loop thread (regression test for the BUGS.md entry). `reserve_model_call` deliberately
    stays on the loop (§4.9).
14. Gateway disabled → `_admit()` returns `None`, everything else works.
15. `METRICS_ENABLED` unset and config false → no `/metrics` route, no HTTP metrics middleware,
    no lag-monitor task. In-process counters/histograms are still recorded (cheap); "disabled" does
    not mean zero overhead.
17. ✱ Nested submission: with a 1-thread run pool, a function running on the run pool that
    calls `asyncio.run(...)` whose coroutine awaits `run_in_thread(...)` completes (goes to the
    default pool) instead of deadlocking.
18. ✱ `RunExecutor` accounting: a task cancelled before it starts and a rejected submission both
    leave `queued == 0`.
19. ✱ Client pool: concurrent async cache misses build one client; a caller cancelled during
    construction still leaves the client cached and closed by `aclose()`; `async_client` on a
    foreign loop returns `None`; `sync_client` after `close()` returns `None`.
20. ✱ Stream metrics: a body that is never started still finishes its measurement exactly once.
16. Loop-lag monitor stop during shutdown never raises.

## 8. Tests

Follow AGENTS.md §9 (pytest, plain asserts, fakes over mocks, call route functions directly with
`asyncio.run` where real HTTP is not needed). Metric assertions use **deltas** on the global
`METRICS` (read with `METRICS.sample(...)` before/after), never absolute values.

- `tests/test_metrics.py` — counter/gauge/histogram semantics; `time()`; label validation; duplicate
  registration rules; render format golden snippet (HELP/TYPE/bucket/sum/count, escaping);
  callback gauge incl. raising callback; series cap.
- `tests/test_loop_monitor.py` — start/stop idempotent; a deliberately blocking `time.sleep(0.2)`
  inside the loop produces a lag observation ≥ 0.15 s.
- `tests/test_run_executor.py` — submit/active/queued counters; exception path; shutdown rules;
  works as `loop.set_default_executor`; `run_in_thread` + `use_executor` runs on the pool thread
  (`threading.current_thread().name` prefix) and propagates a test ContextVar; cancellation still
  drains (reuse the pattern from `test_stream_lifetime.py::test_cancelled_admission_releases_a_late_acquisition`).
- `tests/test_gateway.py` (add) — async admission happy path; FIFO-ish wake: two waiters, release one
  slot, the first waiter gets it; cancellation while waiting (edge 1); cancellation-after-acquire
  (edge 2, monkeypatch `concurrency_guard.acquire` like the existing sync test); `QueueFull`;
  `QueueTimeout` from arrival; mixed sync+async waiters never lose a slot (edge 7); metrics outcome
  counters increment.
- `tests/test_stream_lifetime.py` (add) — `acquire_ticket` success, failure → closed, late ticket
  after close released, `None` ticket.
- `tests/test_llm_clients.py` — edge 10 using a fake `OpenAI`/`AsyncOpenAI` (monkeypatch the
  `openai` module attributes with small fake classes recording `close`). Never hit the network.
- `tests/test_latency_mock_llm.py` — latency bounds respected with a seed and small ms values;
  `chat` honours execution-control cancellation during the wait; `astream` yields text pieces,
  `usage`, `finish` in that order; `_streams(LatencyMockLLM())` is `True`.
- `tests/test_server_metrics.py` — `install_metrics` on a fresh `FastAPI()` app via
  `TestClient`: disabled → 404, enabled → 200 + content type, token enforcement; middleware records a
  request with the route template label; `health()` does not call `_build_llm` when `MODEL_NAME`
  is set (monkeypatch `_build_llm` to raise); `QueueFull` maps to 503 with `Retry-After`.
- `tests/test_steering_loop.py` (add) — edge 13: a fake steering store and a fake
  context provider record `threading.current_thread() is threading.main_thread()` /
  whether `asyncio.get_running_loop()` succeeds inside `mark_submitted`/`validate_context`;
  drive one streamed call with a streaming fake LLM; assert neither ran on the loop thread.
- `tests/test_checkpoint_claims.py` — replace `monkeypatch.setattr(server, "_admission", nullcontext)`
  with an async fake: `async def _no_admit(*_a, **_k): return None` patched as `server._admit`; the
  "admission" failure phase patches `_admit` with an async function raising `QueueTimeout`. Keep the
  assertions; note the claim is now never taken in the admission-failure phase (the existing
  assertions — claim_owner None, checkpoint unchanged, later resume succeeds — still hold).
- `tests/test_request_cancellation.py` — must pass; only adapt if a test patches removed internals,
  and never weaken an assertion.
- `scripts/loadtest.py` helpers — `tests/test_loadtest_script.py` (NEW, add to §3 list) for
  `percentile`, `summarize`, `parse_prometheus`.

## 9. Implementation order (each milestone ends green: `python -m pytest -q tests`)

1. **M1 metrics core:** `agent/metrics.py`, `agent/loop_monitor.py` + tests.
2. **M2 executors:** `agent/run_executor.py`, `async_utils.use_executor` + tests.
3. **M3 gateway async admission:** `QueueFull`, `AdmissionTicket`, `ConcurrencyGuard.acquire_async`,
   `RequestQueue.max_size`, `AgentGateway.admit_async`, metrics, exports + tests.
4. **M4 config:** `GatewayConfig.max_queue`, `ServerConfig`, yaml, `.env.example` + tests in
   `tests/test_agent_config.py` (see its `:117` YAML-loading test for the pattern).
5. **M5 server wiring:** `StreamLifetime.acquire_ticket`, `_admit`, run/stream/resume changes,
   lifespan executors (io + run only — the client pool is wired in M7), health,
   `_gateway_http_error(QueueFull)`, run measurements; update
   `test_checkpoint_claims.py`; full suite green (pay special attention to
   `test_request_cancellation.py`, `test_stream_lifetime.py`, `test_gateway.py`,
   `test_checkpoint_claims.py`, `test_server_steering.py`).
6. **M6 off-loop streaming fixes:** `react_loop._aperform` changes + regression test + BUGS.md entry.
7. **M7 client pool:** `agent/llm_clients.py`, `OpenAILLM/DeepSeekLLM/BailianLLM` changes, lifespan
   wiring, LLM metrics, retry metrics + tests (`tests/test_llm_model_env.py` etc. must stay green).
8. **M8 Phase-0 tooling:** `LatencyMockLLM`, `mock_latency` provider, `app/metrics_http.py`,
   `install_metrics`, storage-busy counters, `scripts/loadtest.py`, `docs/load-testing.md` + tests.
9. **M9 docs:** README section, `.env.example`, `config/agent.yaml` comments; verify every new
   command and link.
10. **M10 smoke run (§10.3).**

## 10. Acceptance checklist

1. `python -m pytest -q tests` — all tests pass. Baseline was 3368 passed / 37 skipped / 1 xfailed;
   report the new counts. No new skips, no weakened or deleted assertions.
2. `python -c "import app.server"` succeeds with no `.env` changes.
3. Smoke load test (Windows-compatible, run from the repo root), with a temporary config copy that
   sets `models.react.provider: mock_latency` and `models.fast.provider: mock`,
   `MOCK_LLM_MIN_MS=200 MOCK_LLM_MAX_MS=800`, `METRICS_ENABLED=1`, auth disabled in that temporary
   config, `gateway.max_concurrency: 4`, `gateway.max_queue: 8`:
   - start `python -m uvicorn app.server:app --port 8765` in the background;
   - `python scripts/loadtest.py --base-url http://127.0.0.1:8765 --scenario mixed --concurrency 30 --duration 20 --output <tmp>/report.json`;
   - expected: report written; some 503s are allowed (queue full); **reads** p99 < 1 s
     (proves queued runs no longer starve the server); `/metrics` returns
     `agent_gateway_admissions_total` with `admitted` and `queue_full` outcomes and a
     `agent_event_loop_lag_seconds` histogram; `/api/health` responds while the load runs.
   - stop the server; delete the temporary config. Put the summary table in your final message.
   - Write data to a temporary directory: point every `*_DB_PATH` env var at a temp dir for the
     smoke run so the user's `data/` files are not touched.
4. `git diff --stat refs/backup/pre-phase01` plus `git status --short` (new untracked files) list
   only files allowed by §3.
5. README/docs updated; every command in `docs/load-testing.md` actually runs.
