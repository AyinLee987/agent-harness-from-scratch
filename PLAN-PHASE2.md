# PLAN — Phase 2 (v2, after Codex review): protect the LLM provider, add per-user fairness, make load tests honest

Tech lead: Claude. Implementer: Codex. Read `AGENTS.md` and `PLAN.md` (Phase 0+1, shipped) first;
every rule there still applies unless this file overrides it. v2 changes after review: atomic
admission, one idempotent permit completion, no blanket refunds, explicit token-budget handling of
gate rejections, recomputed attempt timeouts, Retry-After never shortened, simpler breaker (no
half-open probe), per-user lease ownership, application-level outcomes in the load tool, open-loop
mode cut.

## 1. Goal

1. **Provider gate per model tier** (`react`, `fast`): requests/minute (RPM), tokens/minute (TPM) and
   in-flight limits shared by every run in the process.
2. **`Retry-After` honoured**: a provider 429/503 carrying `Retry-After` pauses the whole tier and the
   retry never happens before that deadline.
3. **Circuit breaker per tier**: after N consecutive provider failures, calls fail fast for a fixed
   window, then the breaker closes again.
4. **Per-user fairness**: a per-user cap on queued+admitted runs and a per-user rate limit.
5. **Honest load reports**: the load tool honours `Retry-After` and reports application outcomes
   (a 200 whose run did not succeed is not a success); the latency mock injects deterministic faults.

**Out of scope (deliberate):** model fallback; distributed (Redis) limits — the gate is process-local;
embedding/RAG endpoints are not gated; open-loop (arrival-rate) load mode; a half-open probing breaker.

## 2. Constraints

As `PLAN.md` §2 (Python 3.10 syntax, no new dependencies, Windows+Linux, no git state changes, never
weaken a test, `python -m pytest -q tests`). Baseline: **3517 passed, 37 skipped, 1 xfailed**. Codex
cannot run Python; the lead runs tests — re-read every function you modify and the tests that cover it.
Library defaults stay backward compatible: no gate → identical behaviour except §4.2's Retry-After rule.
`agent/provider_gate.py` must not import anything from `agent.trigger` (import cycle
`llm → provider_gate → trigger/__init__ → react_loop → llm`).

## 3. Files

```
agent/provider_gate.py          NEW  ProviderLimits, ProviderGate, Permit, PermitOutcome, BreakerState, errors, rough_tokens
agent/retry.py                  MOD  retry_after_of(); Retry-After-aware waits; optional gate per attempt; dispatched flag
agent/token_budget.py           MOD  release (not unknown) the reservation when the error says nothing was dispatched
agent/trigger/react_loop.py     MOD  streaming effect: same rule for an undispatched gate rejection
agent/llm.py                    MOD  gate= on OpenAILLM/DeepSeekLLM/BailianLLM/LatencyMockLLM; gated chat/astream; deterministic mock faults
agent/trigger/gateway.py        MOD  RateLimiter deque (time sampled inside lock); per-user leases; UserLimitExceeded
agent/trigger/__init__.py       MOD  re-export UserLimitExceeded
agent/__init__.py               MOD  re-export new public names (sorted, AGENTS.md §10.4)
app/config.py                   MOD  ProviderLimitsConfig in ModelConfig; GatewayConfig per-user fields
config/agent.yaml               MOD  models.<tier>.limits; gateway.per_user_*
app/server.py                   MOD  PROVIDER_GATES; tier passed to _llm_for; subject to admission; health; 429 mapping
scripts/loadtest.py             MOD  honour Retry-After; application outcomes for run + stream
docs/load-testing.md, README.md, .env.example   MOD  docs
BUGS.md                         MOD  only if a real bug is found
PLAN-PHASE2.md                  (this file)
tests/test_provider_gate.py     NEW
tests/test_retry.py, tests/test_token_budget.py, tests/test_gateway.py, tests/test_latency_mock_llm.py,
tests/test_agent_config.py, tests/test_server_metrics.py (or NEW tests/test_server_provider_gates.py),
tests/test_loadtest_script.py, tests/test_server_model_env.py (only to accept the new `tier` argument
in its `_llm_for` replacement — keep every assertion), tests/test_steering_loop.py or
tests/test_unified_execution.py (streaming gate-rejection case)          MOD/ADD tests
```
NOT to edit: `tests/test_provider_token_budget.py`, `tests/test_model_completion.py`,
`tests/test_experience_service.py`, `tests/test_llm_clients.py` (its `RuntimeError` expectations must
still hold), `app/request_lifetime.py`. Read every new attribute with `getattr(self, "_gate", None)`.

## 4. Spec

### 4.1 `agent/provider_gate.py` (NEW)

Docstring: process-local by design (Phase 3 replaces it with a shared implementation behind the same
methods). Limits are token buckets: they allow bursts up to one minute's capacity, they are not strict
rolling-minute ceilings. When several tiers or processes share one provider account, divide the
account limits across tiers **and** processes.

```python
@dataclass(frozen=True)
class ProviderLimits:
    rpm: Optional[int] = None
    tpm: Optional[int] = None
    max_inflight: Optional[int] = None
    max_wait_seconds: float = 30.0
    breaker_failures: int = 5          # 0 disables the breaker entirely
    breaker_open_seconds: float = 30.0
    max_retry_after_seconds: float = 60.0
    default_output_tokens: int = 1024
```
Validation in `__post_init__` (`ValueError` naming the field): optional ints `>= 1`;
`breaker_failures >= 0`; floats finite and `> 0`; `default_output_tokens >= 1`.

```python
class BreakerState(str, Enum): CLOSED = "closed"; OPEN = "open"
class PermitOutcome(str, Enum):
    SUCCESS = "success"            # provider answered
    PROVIDER_FAILURE = "provider_failure"  # retryable, not 429: 5xx, timeout, connection error -> counts toward breaker
    THROTTLED = "throttled"        # provider 429 -> no breaker count; Retry-After published separately
    REJECTED = "rejected"          # permanent 4xx -> neutral for the breaker
    CANCELLED = "cancelled"        # control signal / task cancellation -> neutral
```
Errors (subclass `agent.retry.TransientLLMError`):
- `ProviderThrottled` — local capacity not available within the allowed wait. Attributes
  `retry_after: float`, `reason: str` (`rpm|tpm|inflight|cooldown`), `dispatched: bool = False`.
- `ProviderUnavailable` — breaker open. Attributes `retry_after: float`, `dispatched: bool = False`.

`rough_tokens(messages, tools=None, output_tokens=0) -> int` — `len(json.dumps(messages, ensure_ascii=False, default=str)) // 3`
(+ tools likewise) + `output_tokens`, minimum 1. Called **only when a gate exists**.

**`class Permit`**
- Fields: `_gate`, `estimate: int`, `_lock`, `_done: bool`, `dispatched: bool = False`.
- `mark_dispatched(self) -> None` — set immediately before the HTTP request is sent.
- `complete(self, outcome: PermitOutcome, *, usage_tokens: Optional[int] = None) -> None` — **idempotent,
  the only completion operation**:
  1. token accounting: not dispatched → refund the whole estimate; dispatched and `usage_tokens` known
     → adjust the TPM bucket by `estimate - usage_tokens` (can go negative = debt); dispatched and unknown
     → keep the estimate (never refund dispatched work);
  2. breaker update via `_gate._on_outcome(outcome)` (only if dispatched);
  3. release the in-flight slot.
  All three under the gate lock in one step, so no intermediate state is observable. A second call is a
  no-op (log at debug).

**`class ProviderGate`**
- `__init__(self, name: str, limits: ProviderLimits, *, clock=time.monotonic, registry=METRICS)`.
- State under one `threading.Lock` (never held while sleeping, awaiting, logging or recording metrics):
  request bucket (capacity `rpm`, refill `rpm/60`/s), token bucket (capacity `tpm`, refill `tpm/60`/s,
  may be negative), `_inflight: int`, `_cooldown_until: float`, breaker `state`, `failures: int`,
  `opened_until: float`.
- `_try_admit(self, estimate: int, now: float, deadline: Optional[float]) -> Tuple[Optional[Permit], float, str]`
  — under the lock, **atomically**: `deadline` passed → raise `ProviderThrottled(reason="cooldown" if cooling else "rpm", retry_after=0)`;
  breaker `OPEN` and `now < opened_until` → raise `ProviderUnavailable(retry_after=opened_until-now)`;
  `OPEN` and expired → `CLOSED`, `failures = 0` (transition metric recorded after unlocking);
  `now < _cooldown_until` → return `(None, wait, "cooldown")`; RPM bucket < 1 → `(None, wait, "rpm")`;
  TPM bucket < `min(estimate, tpm)` → `(None, wait, "tpm")` (an estimate larger than `tpm` needs a full
  bucket); `_inflight >= max_inflight` → `(None, 0.05, "inflight")`; else debit RPM by 1, TPM by
  `estimate`, `_inflight += 1` and return `(Permit, 0, "")`. Nothing is debited unless all checks pass.
- `acquire(self, estimate: int, *, deadline: Optional[float] = None) -> Permit` — sync. Loop: check
  execution control (`control.check()`); `_try_admit`; got a permit → return it. Otherwise
  `give_up_at = min(start + max_wait_seconds, deadline or inf)`; `now + wait > give_up_at` → raise
  `ProviderThrottled(reason, retry_after=wait)`. Else wait `min(wait, 0.25, give_up_at - now)` via
  `control.wait(...)` when a control exists, else `time.sleep`. Record `agent_provider_wait_seconds`
  and throttle counters after the loop, outside the lock.
- `async acquire_async(...)` — identical logic with `await asyncio.sleep(...)`; holds no thread. A
  `CancelledError` while waiting leaves nothing to undo (nothing was debited).
- `note_retry_after(self, seconds: float) -> None` — `seconds` finite and `> 0` else ignored;
  `_cooldown_until = max(_cooldown_until, now + min(seconds, max_retry_after_seconds))`. Must not be
  called while holding the lock (it takes the lock itself).
- `_on_outcome(outcome)` — called by `Permit.complete` with the lock held: `PROVIDER_FAILURE` →
  `failures += 1`, and if `breaker_failures > 0 and failures >= breaker_failures and state is CLOSED` →
  `OPEN`, `opened_until = now + breaker_open_seconds`; `SUCCESS` → `failures = 0`; others neutral.
  A result arriving while `OPEN` does not change `opened_until`. `breaker_failures == 0` → no-op.
- `snapshot() -> Dict[str, Any]` — `{name, state, failures, inflight, cooldown_remaining, open_remaining, requests_available, tokens_available}` (numbers rounded).
- Metrics (wrapped so they never raise): counter `agent_provider_throttled_total{tier,reason}`,
  counter `agent_provider_breaker_transitions_total{tier,to}`, histogram `agent_provider_wait_seconds{tier}`,
  gauge callbacks `agent_provider_<tier>_inflight`, `agent_provider_<tier>_breaker_open`.

### 4.2 `agent/retry.py` (MOD)

- `retry_after_of(exc, *, now: Callable[[], float] = time.time) -> Optional[float]` — from
  `exc.response.headers` (case-insensitive mapping or object with `.get`): `retry-after-ms` (finite
  number ≥ 0, milliseconds → seconds); if absent or malformed, `retry-after` as seconds (finite ≥ 0) or
  an HTTP-date (`email.utils.parsedate_to_datetime`, seconds until it via injected `now`, clamp at 0).
  Anything else → `None`. No `openai` import.
- `call_with_retry(..., gate: Optional[ProviderGate] = None, estimated_tokens: int = 1, usage_of: Optional[Callable[[T], Optional[int]]] = None)`:
  - **Retry-After (all callers):** after a failed attempt with `ra = retry_after_of(last)`:
    `not_before = monotonic_now + ra`. Before the next attempt wait `max(policy.backoff_for(k), not_before - now)`.
    If that wait exceeds the remaining total deadline, or `ra > (gate.limits.max_retry_after_seconds if gate else 60.0)`,
    stop now with `TransientLLMError` — never retry before the provider's deadline. Policy backoff is
    otherwise unchanged (no cap below it).
  - With a gate, per attempt, inside the existing loop (SDK `max_retries=0` stays):
    1. `permit = gate.acquire(estimated_tokens, deadline=<earliest of total-deadline and control deadline>)`.
       `ProviderThrottled`/`ProviderUnavailable` from `acquire` propagate at once (not retried here, not
       recorded as a provider attempt) — with `exc.dispatched = any_dispatched` set first (see below).
    2. **Recompute** `attempt_timeout` after acquisition from the remaining total deadline and
       `control.timeout(...)`; if exhausted → `permit.complete(CANCELLED)` (undispatched → full refund)
       and raise the existing deadline `TransientLLMError`.
    3. `permit.mark_dispatched(); any_dispatched = True`, call `fn(attempt_timeout)`.
    4. Outcome mapping in one `try/except/finally` whose `finally` always calls `permit.complete(...)`:
       success → `SUCCESS` with `usage_of(result)`; `ControlSignal`/`BaseException` not `Exception` →
       `CANCELLED` (usage from `exc.usage` if present); retryable with status 429 → `THROTTLED` then
       `gate.note_retry_after(ra)` after `complete` returns; other retryable → `PROVIDER_FAILURE` (and
       `note_retry_after` if the response carried one, e.g. 503); non-retryable → `REJECTED`.
  - `any_dispatched` (per call): every `TransientLLMError`/`PermanentLLMError` raised by this function
    gets attribute `dispatched = any_dispatched` (gate errors included). Without a gate,
    `any_dispatched` is true once `fn` was called — identical to today's meaning for budgets.

### 4.3 Token budget and streaming (MOD)

- `agent/token_budget.py` `budgeted_chat` (and any sibling path that turns an exception into unknown
  usage, e.g. near `token_budget.py:410` and `:115`): if the exception has
  `getattr(exc, "dispatched", True) is False`, **release** the reservation exactly like the existing
  "call never started" path instead of recording unknown usage. Every other exception keeps today's
  behaviour (existing tests at `test_token_budget.py:310` and `:424` must still pass).
- `agent/trigger/react_loop.py` streaming `CallModel` effect: in the existing `except BaseException`
  accounting block, treat `getattr(exc, "dispatched", True) is False` like `not model_started`
  (release the undispatched reservation). Nothing else changes in the loop.

### 4.4 `agent/llm.py` (MOD)

- `gate: Optional[ProviderGate] = None` keyword on `OpenAILLM`, `DeepSeekLLM`, `BailianLLM`,
  `LatencyMockLLM`, stored as `self._gate`; read with `getattr(self, "_gate", None)`.
- Sync `chat()` of each provider: only when gated, compute
  `estimated = rough_tokens(messages, tools, output_limit if output_limit is not None else gate.limits.default_output_tokens)`
  (`output_limit` = the effective per-request cap the method already computes) and pass
  `gate=gate, estimated_tokens=estimated, usage_of=lambda r: (r.usage.prompt_tokens + r.usage.completion_tokens) if getattr(r, "usage", None) else None`.
  Ungated: call exactly as today. `embed()` is never gated.
- `astream()` — only in the real-SDK branch and only when gated (the chat-fallback branch is untouched,
  so no double acquisition):
  - `permit = await gate.acquire_async(estimated, deadline=…)`; gate errors propagate (already
    `TransientLLMError` with `dispatched=False`).
  - `permit.mark_dispatched()` immediately before `create(...)`.
  - Track `usage_tokens` from the usage chunk as it arrives.
  - `finally:` exactly one `permit.complete(...)`: normal end → `SUCCESS`; `CancelledError`/
    `GeneratorExit`/control signal → `CANCELLED`; exception `exc`: if `is_retryable(exc)` → `THROTTLED`
    (429) or `PROVIDER_FAILURE`, then `note_retry_after` after completing, and re-raise as
    `TransientLLMError(...) from exc` with `dispatched=True`; non-retryable recognised status →
    `REJECTED` and re-raise the original; an unrecognised exception → `CANCELLED` (breaker-neutral)
    with any known usage, and re-raise the original unchanged (keeps the `RuntimeError` expectations in
    `test_llm_clients.py` and `test_provider_token_budget.py`).
  - Ungated streams: unchanged.
- `LatencyMockLLM` faults: `error_rate: float = 0.0`, `error_kind: str = "mixed"` (`429|503|mixed`),
  `retry_after_seconds: float = 1.0`, `retry_policy: Optional[RetryPolicy] = None`, `seed`.
  - Deterministic: the k-th call fails iff `rng.random() < error_rate` with the seeded RNG
    (`error_rate=1.0` always fails). `mixed` alternates 429/503 per failure. A 429 carries header
    `retry-after: <retry_after_seconds>`; a 503 carries none.
  - `_MockProviderError(Exception)` exposes `status_code` and `response` with `status_code` and
    `headers` (dict), so `is_retryable`/`retry_after_of` classify it like the SDK.
  - `chat()` → `call_with_retry(lambda timeout: self._attempt(messages, tools, timeout), policy=…, gate=…, …)`;
    `_attempt` sleeps the drawn latency but **at most `timeout`** (then raises a fake
    `APITimeoutError`-named exception), then injects the fault or returns `MockLLM.chat(...)`.
  - `astream()` gated like OpenAILLM; the fault is raised before the first chunk and converted the
    same way (retryable → `TransientLLMError`).

### 4.5 `agent/trigger/gateway.py` (MOD)

- `RateLimiter.acquire`: sample `time.monotonic()` **inside** the lock; `collections.deque` with
  `popleft()` while expired. Same API and semantics.
- `class UserLimitExceeded(GatewayError)` — `retry_after: float`, `reason: str` (`concurrency|rate`).
- `AgentGateway.__init__` gains `per_user_max_inflight=None`, `per_user_rate_limit=None`,
  `per_user_rate_window_seconds=60.0`, `max_tracked_users=10000`. State under its own lock:
  `_user_inflight: Dict[str,int]`, `_user_hits: Dict[str, deque]`.
- `admit(...)` and `admit_async(...)` gain keyword `subject: Optional[str] = None`. With a subject:
  1. `control.check()` first (pre-cancelled consumes nothing).
  2. **User lease** `_take_user_lease(subject)` (one locked step): prune that user's expired hits; rate
     exceeded → `UserLimitExceeded("rate", retry_after=time until the oldest hit expires)`; inflight at
     cap → `UserLimitExceeded("concurrency", retry_after=1.0)`; else append a hit, increment inflight,
     return a `_UserLease` object with an idempotent `release()` (decrement, delete key at 0).
     Table saturation: when tracking a **new** subject would exceed `max_tracked_users` after pruning
     users whose hits all expired and inflight is 0, fail open (no per-user limit for that subject),
     count `agent_gateway_user_table_saturated_total`. Never evict an entry with unexpired hits or
     inflight > 0.
  3. Everything after the lease (global rate limiter, queue, waiting, ticket construction) runs inside
     `try: … except BaseException: lease.release(); raise`.
  4. Sync `admit()`: release the lease in the same outer `finally` that releases the global slot.
     Async: build the ticket with a release callable that releases the global slot **then** the captured
     lease; transfer ownership only after the ticket object exists (§4.5.3 covers failures before that).
  - `subject=None` → no per-user logic at all.
- Admission metric outcomes gain `user_rate_limited`, `user_concurrency`.
- `snapshot_users() -> {"tracked": int, "inflight": int}` (no ids).

### 4.6 Config (MOD)

- `ProviderLimitsConfig` (YAML mirror of `ProviderLimits`, same defaults) with `to_limits(tier)`
  turning `ValueError` into `"Invalid models.<tier>.limits: …"`.
- `ModelConfig.limits: ProviderLimitsConfig = field(default_factory=ProviderLimitsConfig)`;
  `_build_models` builds it explicitly from `data.get(tier, {}).get("limits")`.
- `GatewayConfig.per_user_max_inflight / per_user_rate_limit / per_user_rate_window_seconds` + validation.
- `config/agent.yaml`: under `models.react` and `models.fast` a `limits:` block (`rpm: null`,
  `tpm: null`, `max_inflight: null` with the comment "your provider account limit ÷ tiers sharing it ÷
  server processes"; `breaker_failures: 5`, `breaker_open_seconds: 30`, `max_wait_seconds: 30`,
  `max_retry_after_seconds: 60`); `gateway.per_user_max_inflight: 4`, `per_user_rate_limit: 60`,
  `per_user_rate_window_seconds: 60` (comment: applies only when auth is enabled).

### 4.7 `app/server.py` (MOD)

1. `PROVIDER_GATES = {"react": ProviderGate("react", CONFIG.models.react.limits.to_limits("react")), "fast": …}`
   at import (no threads or sockets).
2. `_llm_for(spec, tier=None)` passes `gate=PROVIDER_GATES.get(tier)` to OpenAILLM, DeepSeekLLM,
   BailianLLM and LatencyMockLLM (never MockLLM); `_auto_llm(spec, tier=None)` likewise.
   `_build_llm` → `"react"`. `_build_fast_llm`: explicit fast resolution → tier `"fast"`; when it copies
   `CONFIG.models.react` for an auto provider, it must keep the **fast** limits by building with tier
   `"fast"` (the gate comes from the tier, not from the copied spec); its `_build_llm()` fallback stays
   the react gate. Keep `_build_fast_llm` as the injection point tests patch.
   `mock_latency` reads `MOCK_LLM_ERROR_RATE` (0), `MOCK_LLM_ERROR_KIND` (`mixed`),
   `MOCK_LLM_RETRY_AFTER_SECONDS` (1) and passes `retry_policy=RETRY_POLICY`.
3. `GATEWAY` gets the per-user fields. `_admit()` passes `subject=_admission_subject()`
   (`current_user.get().user_id` if bound else `None`), captured once at admission.
4. `_gateway_http_error`: `UserLimitExceeded` → 429, `Retry-After: max(1, ceil(retry_after))`,
   detail "Too many concurrent runs for this account." / "Too many runs for this account; retry later."
5. `/api/health`: `"providers": {tier: gate.snapshot()}` always; `gateway.users` only when the gateway
   is enabled (the disabled-gateway payload keeps its current shape).

### 4.8 `scripts/loadtest.py` (MOD)

- Honour `Retry-After` by default (`--no-honor-retry-after` disables): after a 429/503 with the header
  the virtual user sleeps `min(header, 30)` s.
- Application outcomes: `run` — parse the JSON body; success iff HTTP 200 and the response says the run
  finished (`stop_reason == "finished"`; read `RunResponse` in `app/server.py` for the exact fields).
  `stream` — read SSE until the terminal event, parse its data JSON and use its stop reason / success
  field (read the stream code for the exact terminal event name and payload). Each record gets
  `outcome ∈ {success, app_failure, rejected, http_error, exception}` (`rejected` = 429/503).
- Report per scenario: keep existing fields; add `outcomes` counts and `success_rps`. Metric deltas add
  `agent_provider_throttled_total` and `agent_provider_breaker_transitions_total`.
- Keep `tests/test_loadtest_script.py:113` working: new CLI fields read with `getattr(args, name, default)`.

### 4.9 Docs

README "Provider protection & fairness" subsection; `docs/load-testing.md` new flags, fault env vars,
token-bucket semantics, quota division, empty Phase 2 result rows for the lead; `.env.example`.

## 5. Data flow

```
call_with_retry attempt k
  wait max(backoff, Retry-After deadline)     (give up if beyond budget or cap)
  gate.acquire  -- atomic: deadline, breaker, cooldown, RPM, TPM, in-flight; all-or-nothing
     reject -> ProviderThrottled / ProviderUnavailable (dispatched = any earlier attempt dispatched)
  recompute timeout -> mark_dispatched -> provider call
  finally permit.complete(outcome, usage)    (settle tokens, breaker, release slot; once)
  429 -> note_retry_after (tier-wide cooldown)

budgeted_chat / streaming effect: error with dispatched=False -> release reservation (not unknown usage)

admission (auth on): user lease (rate, inflight) -> global rate -> queue -> slot -> ticket(global, lease)
```

## 6. Edge cases (✱ = test required; injected clocks, total sleeping per test ≤ 0.5 s)

1. ✱ Atomic admission: RPM available but in-flight full → nothing debited; cancellation while waiting
   (sync control cancel, async task cancel) → nothing debited, nothing leaked.
2. ✱ Cooldown or breaker opening while a caller waits → that caller is rejected/keeps waiting; it never
   dispatches through an open breaker.
3. ✱ Deadline already passed with free capacity → `ProviderThrottled`, nothing debited.
4. ✱ TPM: estimate > capacity needs a full bucket; known usage lower → refund diff; higher → debt;
   dispatched + unknown usage → estimate kept; undispatched → full refund.
5. ✱ `Permit.complete` twice → second is a no-op; slot released exactly once.
6. ✱ Breaker: 5 × `PROVIDER_FAILURE` → OPEN → `ProviderUnavailable` without dispatch → after the window
   CLOSED with failures reset; 429/REJECTED/CANCELLED never count; `breaker_failures=0` never opens.
7. ✱ Retry-After: seconds, `retry-after-ms`, HTTP-date, malformed ms falling back to seconds, garbage,
   negative, `inf`/`nan`; retry waits ≥ header; header beyond budget/cap → immediate `TransientLLMError`;
   a 429 on one caller delays a second caller of the same gate.
8. ✱ Recomputed timeout: gate wait consumes most of the total deadline → attempt gets only the rest
   (gated variants of `test_review_fixes.py:344` / `test_execution_control.py:82` scenarios).
9. ✱ Budgets: gate rejection on attempt 1 → reservation released (`dispatched=False`); attempt 1
   dispatched + failed, attempt 2 rejected by the gate → unknown usage kept (`dispatched=True`); same for
   a streaming gate rejection.
10. ✱ Streaming: retryable SDK error → `TransientLLMError`; unknown `RuntimeError` unchanged; usage chunk
    then failure → known usage settled; cancellation → permit completed `CANCELLED`, slot released.
11. ✱ Per-user: cap counts queued+admitted; second run of the same user → 429 `concurrency`; other user
    unaffected; lease released after global rate rejection, queue full, queue timeout, cancellation in
    queue, ticket-construction failure, and normal ticket release; sync `admit()` releases it too;
    `subject=None` skips everything; saturation fails open without evicting live entries.
12. ✱ RateLimiter deque: time sampled inside the lock; all existing gateway tests unchanged and green.
13. ✱ Mock faults deterministic with a seed; `error_rate=1.0, error_kind=503` opens the breaker after 5
    attempts; the mock respects the attempt timeout.
14. ✱ Health: providers block present; disabled-gateway payload shape unchanged; no user ids.
15. ✱ Load tool: Retry-After honoured; `outcomes` classification for run JSON and SSE terminal events.

## 7. Implementation order (the lead runs `python -m pytest -q tests` after each batch)

- **Batch A:** `provider_gate.py` + tests → `retry.py` + tests → `token_budget.py`/`react_loop.py`
  dispatched handling + tests → `llm.py` gate wiring + mock faults + tests → gateway per-user + deque +
  tests. STOP and report.
- **Batch B:** config + yaml + tests → server wiring + health + 429 + tests (incl. `test_server_model_env.py`
  signature) → load tool + tests → docs. STOP. The lead runs §8.2–8.3.

## 8. Acceptance

1. `python -m pytest -q tests` green; report counts vs 3517/37/1.
2. Smoke A (throttling): Windows recipe from `docs/load-testing.md` with
   `models.react.limits: {rpm: 60, max_inflight: 2}`, `MOCK_LLM_ERROR_RATE=0.2`, `MOCK_LLM_ERROR_KIND=mixed`,
   `--scenario mixed --concurrency 20 --duration 30`: `agent_provider_throttled_total` > 0, retryable
   attempts recorded, no 500s, reads p99 < 1 s, outcomes split reported.
3. Smoke B (breaker): `MOCK_LLM_ERROR_RATE=1.0`, `MOCK_LLM_ERROR_KIND=503`, 20 s: at least one
   `agent_provider_breaker_transitions_total{to="open"}`, runs end as `app_failure` quickly after it
   opens, reads p99 < 1 s.
4. `git status --short` / `git diff --stat refs/backup/pre-phase2` show only §3 files.
