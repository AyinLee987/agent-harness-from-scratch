# Bugs

A record of real bugs found in this codebase — root cause, how each was
found, the fix, and the regression test guarding it. Kept separate from the
README's Roadmap (which tracks missing *features*, not defects) so a defect
already diagnosed here doesn't get silently rediscovered later.

## SKILL-1. Context compression could shorten system and protected instructions

- **Found**: 2026-09-08, while adding run-scoped workflow skills.
- **Root cause**: ContextCompressor.compress_messages included system in its compressible roles despite promising to preserve it, and did not check _protected_context. Short-term window protection alone could not keep a procedure intact through the second compression stage.
- **Fix**: Never compress system or protected messages. Run context providers also validate their complete, version-bound messages after both management stages and stop on mutation rather than using a partial procedure.
- **Regression**: tests/test_skill_runtime.py::test_protected_skill_and_system_messages_survive_both_compression_stages, test_compressor_never_modifies_protected_assistant_or_tool_messages, and mutation cases in tests/test_skill_runtime_security.py.
- **Boundary**: This preserves application-managed instructions; it is not authentication against an attacker controlling the process or entire checkpoint store.

## SKILL-2. A rejected resume could lose its original checkpoint

- **Found**: 2026-09-08, testing a suspended run after disabling or changing its Skill deployment.
- **Root cause**: The resume endpoint completed/deleted every non-suspended checkpoint, including context preparation failures that executed no new model or tool action.
- **Fix**: Explicitly propagate preparation_failed through Agent and multi-agent results. A preparation-stage context_integrity failure releases the original claim and returns resume_available, allowing the matching deployment to be restored. Failures after execution starts retain the existing completion semantics to avoid replaying side effects. Orphaned provider metadata is rejected before pending tools run.
- **Regression**: tests/test_server_skills.py covers changed/disabled Skill deployment, retained checkpoint and successful retry; tests/test_skill_runtime_security.py covers missing provider manifests and zero pending side effects.

## Format

Each entry:

- **Found**: date + how it surfaced (a real error, a manual repro, a review)
- **Symptom**: what was actually observed
- **Root cause**: the actual mechanism, not just the trigger
- **Fix**: what changed, file:line, commit
- **Regression test**: the test that now guards it
- **Status**: `Fixed` / `Open` / `Won't fix` (with why, if the latter)

---

## 1. `ShortTermMemory` windowing could split a `tool_calls` message from its own tool responses

- **Found**: 2026-08-30, from a real `openai.BadRequestError` reported while
  delegating a subagent through the running server:
  `Messages with role 'tool' must be a response to a preceding message with
  'tool_calls'`.
- **Symptom**: mid-conversation, delegating a subagent (or any multi
  tool-call step) could 400 out of nowhere on a later LLM call, with no
  obvious relation to what was actually being asked at that moment.
- **Root cause**: `ShortTermMemory.manage()` (`agent/state/memory.py`)
  trimmed old messages with a naive tail-slice by message count — keep the
  last `window` messages, summarize everything before that into one system
  message. It had no concept of "this assistant message and the N tool
  messages right after it are one atomic unit." When a delegation step
  (assistant + parallel `spawn_subagent` tool_calls + their tool results)
  happened to straddle that cut line, the assistant message got folded into
  the summarized half while its tool responses survived into the kept half
  — leaving "orphaned" `tool` messages with no `tool_calls` message in front
  of them. Every OpenAI-compatible chat API rejects that shape outright.
  Reproduced directly against `ShortTermMemory.manage()` with 5 prior turns
  + a 2-call delegation step + 5 more turns (24 messages, `window=12`) —
  reliably cut right between the assistant's `tool_calls` message and its
  two tool responses.
  Pre-existing in `agent/state/memory.py`, used identically by `ReActLoop`
  (`/api/run`) and the SSE reimplementation (`/api/stream`) — not introduced
  by the conversation-continuity work, but made easier to hit by it:
  replayed prior-turn history raises a run's starting message count before
  a new task even begins, and multi-agent delegation produces several
  messages per step — both push the 12-message default window closer
  sooner.
- **Fix**: partition messages into atomic units first (`_tool_call_groups`,
  `agent/state/memory.py`) — an assistant message with `tool_calls` plus
  every `tool` message immediately following it is one unit, everything
  else is its own unit — then build the kept window from whole units off
  the tail instead of a raw message-count slice. The kept window can now
  run slightly over `window` messages when the boundary unit is itself
  larger than one message; that's the correct trade-off over shipping a
  malformed request. Commit `c7c218a`.
- **Regression test**:
  `test_short_term_memory_never_separates_a_tool_calls_message_from_its_tool_responses`
  (`tests/test_agent.py`) — reproduces the exact reported shape and asserts
  no `tool` message in the managed output lacks a preceding assistant
  message declaring its `tool_call_id`.
- **Status**: Fixed.

---

## 2. `/api/stream`'s `conversation_id` resolved to an unusable `Query` object instead of `None` when called directly

- **Found**: 2026-08-30, while adding tests for the new `conversation_id`
  parameter on `/api/stream` — an existing test broke with
  `TypeError: Object of type Query is not JSON serializable`.
- **Symptom**: any test (or other code) calling the `stream()` route
  function directly — bypassing FastAPI's request-parsing layer, which is
  how every server test in this repo is written (see `AGENTS.md` §9) —
  without passing `conversation_id` explicitly would get the unresolved
  `fastapi.Query(...)` sentinel object as the value, not the declared
  default of `None`.
- **Root cause**: `conversation_id: Optional[str] = Query(None, ...)` only
  resolves its default through FastAPI's dependency-injection layer when a
  real HTTP request comes in. A bare Python call to the function — exactly
  what this project's own test convention does — never goes through that
  layer, so the parameter keeps whatever object was written as the type
  hint's default: the `Query(...)` field-info object itself, which is
  truthy and not a string, breaking every downstream `if conversation_id:`
  check and any attempt to serialize it.
  Real HTTP traffic through the actual ASGI app was never affected — only
  this repo's direct-call testing style.
- **Fix**: use a plain `conversation_id: Optional[str] = None` instead of
  wrapping it in `Query(...)` (`app/server.py`) — functionally identical for
  real requests (still an optional query string parameter), and directly
  callable in tests without dependency resolution. Commit `e76d12a`.
- **Regression test**: the whole `/api/stream` test block in
  `tests/test_server_conversation.py` exercises the route function directly
  with `conversation_id` omitted; any regression to a `Query(...)`-wrapped
  default fails immediately with the same `TypeError` this bug originally
  produced.
- **Status**: Fixed.

---

## 3. Windows `pytest` failed outright on `tmp_path` fixtures

- **Found**: 2026-08-30, running the existing test suite before adding new
  tests — `PermissionError` on
  `C:\Users\Li Zhuoyang\AppData\Local\Temp\pytest-of-Li Zhuoyang`.
- **Symptom**: any test using the `tmp_path`/`tmp_path_factory` fixtures
  (e.g. `test_sqlite_repository_persists_structured_lifecycle`) failed on
  this machine before any test code even ran, purely from pytest trying to
  create its own basetemp directory.
- **Root cause**: environment/permissions on this Windows user profile's
  default temp directory, not a code defect — but it silently blocked an
  unrelated slice of the test suite from ever running, which is a real risk
  in its own right (a broken test looks the same as a test nobody ran).
- **Fix**: `pytest.ini` — `addopts = --basetemp=.pytest-tmp`, routing
  pytest's scratch directory into the repo checkout (gitignored) instead of
  the OS temp dir. Commit `d2faaf1`.
- **Status**: Fixed (workaround, not a code change — flagging here mainly
  so a future "why does pytest fail immediately on a fresh Windows clone"
  question doesn't need re-diagnosing).

---

## 4. Every provider call inherited the SDK's 600-second timeout and two invisible retries

- **Found**: 2026-09-05, during a review pass over the production request
  path. Not from a failure in the wild — which is precisely the problem:
  the failure mode this creates is *slow*, not loud, so it would have shown
  up first as "the agent sometimes just hangs" with nothing in the logs.
- **Symptom**: three distinct behaviours, all invisible from inside the
  agent:
  1. **A hung provider held one ReAct step for ten minutes.** Nothing in
     the loop could catch it: `max_steps` counts steps and `max_tokens`
     counts tokens, so neither guardrail has any concept of wall-clock
     time. A `/api/run` caller saw a request that neither answered nor
     failed.
  2. **A permanently-broken request was retried anyway.** The `400` from
     BUGS.md #1 (`Messages with role 'tool' must be a response to a
     preceding message with 'tool_calls'`) is deterministic — the same
     malformed transcript fails identically every time — but the SDK sent
     it three times before surfacing it, turning one fast failure into
     three slow ones.
  3. **A run that only succeeded on the SDK's second internal attempt was
     indistinguishable from one that succeeded first try.** Nothing was
     logged between `llm.call.started` and `llm.call.completed`, so a
     provider degrading steadily produced no signal at all until it
     degraded past the point of working.
- **Root cause**: none of the three client constructors
  (`OpenAILLM.__init__`, `DeepSeekLLM.__init__`, `BailianLLM.__init__` in
  `agent/llm.py`, plus `OpenAICompatibleEmbeddingProvider.__init__` in
  `agent/memory/embeddings.py`) passed `timeout` or `max_retries` to
  `OpenAI(...)`. The `openai` SDK defaults are `timeout=600.0` and
  `max_retries=2`. Both defaults are reasonable for a script and wrong for
  an agent loop: an agent makes many calls per request and multiplies any
  per-call latency by its step count, and it owns a retry decision the SDK
  cannot make (the SDK cannot tell a malformed-transcript `400` — a bug to
  fix — from a `429` — a condition to wait out).
  A fourth issue was latent in any naive fix: adding a retry loop *on top*
  of the SDK's own multiplies rather than replaces it (3 attempts × 2 SDK
  retries = 9 real HTTP requests for one logical call), and the SDK's
  attempts stay invisible to the outer loop's logging and deadline.
- **Fix**: new `agent/retry.py` — a `RetryPolicy` dataclass (per-attempt
  `timeout_seconds`, `max_attempts`, exponential backoff with jitter, and a
  `total_deadline_seconds` ceiling across all attempts) plus
  `call_with_retry()`, which classifies failures instead of retrying
  blindly:
  - retryable (`408/409/425/429/5xx`, and connection/timeout exception
    classes that carry no status at all) → backoff and retry;
  - non-retryable (`400/401/403/404/405/413/422`) → raise
    `PermanentLLMError` immediately, one HTTP request spent;
  - unrecognized → treated as **not** retryable, matching the dispatcher's
    fail-closed stance in `agent/trigger/dispatch.py`.
  `client_kwargs(policy)` returns `{"timeout": ..., "max_retries": 0}` and
  is applied at all four construction sites, so the SDK's own retries are
  disabled and this module's policy is the only one in play.
  Errors are a two-tier taxonomy mirroring `agent/errors.py`'s:
  `TransientLLMError` (provider unavailable, budget exhausted — the request
  was fine) vs `PermanentLLMError` (the request itself was rejected).
  `ReActLoop._think_node` now catches `TransientLLMError` and ends the run
  with `stop_reason="llm_unavailable"` instead of letting it propagate out
  of `run()` — an escaping exception discarded the whole trajectory, every
  tool observation already collected, and the token accounting.
  `PermanentLLMError` deliberately still propagates: a request the provider
  rejects outright is a defect to fix, and degrading around it would hide
  it behind a plausible-looking partial answer.
  Tuned in `config/agent.yaml`'s new `retry:` section (defaults: 60s per
  attempt, 3 attempts, 180s total).
  Streaming (`DeepSeekLLM.astream`) gets the timeout but deliberately not
  the retries — a stream that fails partway has already yielded tokens the
  caller forwarded to a browser, so a second attempt would re-emit them as
  duplicates. Documented in the method's docstring rather than left implied.
- **Regression test**: `tests/test_retry.py` (14 tests) — notably
  `test_a_rejected_request_is_never_retried` (a `400` must cost exactly one
  HTTP request), `test_client_kwargs_disables_the_sdks_own_retries` (guards
  the multiplicative-retry trap), and
  `test_the_total_deadline_stops_retrying_even_with_attempts_left`. Plus
  `test_an_unavailable_provider_ends_the_run_without_discarding_the_trajectory`
  and `test_a_rejected_request_still_propagates_as_a_bug_to_fix` in
  `tests/test_agent.py`.
- **Status**: Fixed.

---

## 5. `AgentGateway` was never wired into the server, and its request queue only ever grew

- **Found**: 2026-09-05, while wiring the gateway into `app/server.py` for
  the first time. The queue defects were latent until then — the class had
  unit tests, but nothing in the production path had ever constructed one.
- **Symptom**: two separate problems.
  1. **The gateway did nothing.** `agent/trigger/gateway.py` implemented
     rate limiting, a concurrency cap, request queuing, and per-request
     trace ids; README's Roadmap listed it as done. But `grep AgentGateway
     app/` returned nothing: `/api/run` called
     `await asyncio.to_thread(execute)` directly and `/api/stream` had no
     admission control at all. The server had no rate limit and no bound on
     concurrent agent runs — N simultaneous requests meant N Leaders, each
     free to spawn up to `run_budget.max_subagents` Workers.
  2. **`RequestQueue` leaked one entry per request.** `AgentGateway.run()`
     called `self._queue.enqueue(trace_id)` on every request but only ever
     called `dequeue()` on the *timeout* path. An admitted request was
     never removed, so `_queue` grew without bound for the process's
     lifetime and `size` was meaningless as a saturation signal. Worse, the
     one path that did remove an entry called `dequeue()`, which pops the
     *oldest* item — not the request that actually timed out.
- **Root cause**: (1) the gateway was built as a library component and the
  wiring step was never done — the Roadmap checkbox tracked the class
  existing, not the request path using it. (2) `enqueue`/`dequeue` were
  modelled as a FIFO work queue, but the queue's actual job here is to
  *track who is currently waiting*, which is a set-like membership problem,
  not a FIFO. With FIFO semantics there is no correct place to call
  `dequeue()`, which is why the success path simply didn't.
- **Fix**:
  - `RequestQueue.dequeue()` → `RequestQueue.release(req)`, removing the
    exact handle `enqueue()` returned; `_QueuedRequest` is now
    `@dataclass(eq=False)` so `list.remove` matches on identity rather than
    on field equality. `AgentGateway.admit()` pairs `enqueue`/`release` in
    a `try/finally` so both the admitted and the timed-out path release.
  - New `AgentGateway.admit()` context manager is now the real primitive
    (rate limit → queue → concurrency slot → yield `Admission`);
    `run()` became a thin wrapper over it. This exists because the server's
    unit of work is a Leader run returning `MultiAgentRunResult`, which
    carries subagent results that `GatewayResult` has no field for —
    forcing it through `run()` would have silently dropped them.
  - `app/server.py`: module-level `GATEWAY` built from a new
    `gateway:` section in `config/agent.yaml` (`enabled: false` restores
    the old admit-everything behaviour), an `_admission()` helper both
    endpoints wrap themselves in, and `_gateway_http_error()` mapping
    `RateLimitExceeded` → **429** and `QueueTimeout` → **503**, both with
    `Retry-After`. `/api/stream` claims its slot *before* the response
    starts (so a rejection is a real HTTP error, not an SSE stream whose
    first event is an error) and holds it until the generator finishes.
    `/api/health` now reports `free_slots`/`queued`.
  - Admission is acquired inside the worker thread, since
    `ConcurrencyGuard.acquire` blocks; the trade-off (a queued request
    occupies a thread while it waits) is documented on `admit()` rather
    than left for a reader to discover.
- **Regression test**: `tests/test_gateway.py` — notably
  `test_admitted_requests_are_removed_from_the_queue`,
  `test_releasing_removes_that_request_and_not_merely_the_oldest`,
  `test_a_request_that_cannot_get_a_slot_in_time_is_rejected_and_not_leaked`,
  and `test_run_endpoint_returns_429_when_the_gateway_rate_limits` (which
  fails outright if the gateway is ever unwired again).
- **Status**: Fixed.

---

## 6. All MCP tool calls were serialized process-wide, and queued calls reported false timeouts

- **Found**: 2026-09-05, reading `MCPManager._worker` while reviewing the
  multi-agent latency numbers. The published `benchmarks/multi_agent_latency`
  speedups (2.33x/4.00x/6.50x at k=2/3/6) did not exercise this path — those
  Workers used local tools only — so a real fan-out over MCP tools would not
  have matched them.
- **Symptom**: two Workers running concurrently and each calling an MCP tool
  took turns instead of overlapping: total latency was the *sum* of their
  call durations, not the max. And the second call frequently failed with
  `MCP tool fetch__fetch timed out.` even when the server was healthy and
  the call itself was fast.
- **Root cause**: `MCPManager` runs one background thread owning one asyncio
  event loop, fed by a queue — a sound design (it keeps the async-ness
  inside the module, so `ToolRegistry`/`ToolDispatcher`/`ReActLoop` never
  had to become async). But `_worker` handled a `"call"` item by *awaiting*
  it inline inside the `while True` loop:

  ```python
  kind, payload, future = await self._queue.get()
  ...
  result = await asyncio.wait_for(session.call_tool(...), timeout=...)
  ```

  so the next queue item could not even be read until the current call
  finished. One slow call blocked every other call in the process,
  regardless of which server it targeted.
  The false timeout followed directly: the caller-side wait was
  `future.result(timeout=config.call_timeout + 1.0)`, a budget sized for
  *executing* the call, while the future's real wall-clock life also
  included however long it sat behind other calls. A call that had never
  been sent hit its caller-side timeout and was reported as
  `"MCP tool ... timed out"` — indistinguishable in the logs from a
  genuinely slow tool, which is what made the underlying serialization hard
  to see.
- **Fix**: `agent/mcp/client.py` — `_worker` now dispatches each call as its
  own task (`asyncio.create_task(self._run_call(...))`) and tracks it in an
  `in_flight` set, so the loop returns to `queue.get()` immediately and
  calls genuinely overlap. Per AGENTS.md §8, the new unbounded resource got
  an explicit limit in the same change: `MCPServerConfig.max_concurrent_calls`
  (default 4, per server rather than global — a local stdio process and a
  hosted HTTP endpoint tolerate very different loads) enforced by an
  `asyncio.Semaphore`, and `MCPServerConfig.slot_wait_timeout` (default 30s)
  bounding the wait for one.
  The two waits are now reported as the different things they are: exceeding
  `call_timeout` says the call "exceeded its Ns call timeout", while
  exceeding `slot_wait_timeout` says it "waited Ns for a free slot ... and
  was never sent". The caller-side backstop was corrected to
  `slot_wait_timeout + call_timeout + 5.0` — the sum of the deadlines the
  worker actually enforces — and is now only a guard against a dead worker
  thread, not a deadline in its own right.
  `close` cancels in-flight tasks and gathers them before tearing the
  sessions down, so shutdown can't race a call still holding a session.
  **No architectural change was needed**: the event loop, the queue, and the
  thread bridge were already right; the bug was awaiting in the wrong place.
  The synchronous `MCPManager.call()` signature is unchanged, so nothing
  above this module was touched.
- **Regression test**: `tests/test_mcp.py` —
  `test_concurrent_calls_overlap_instead_of_taking_turns` (4 × 0.3s calls
  must finish in well under the 1.2s a serialized run would take, and the
  fake client must observe 4 overlapping),
  `test_per_server_concurrency_is_bounded_by_max_concurrent_calls`, and
  `test_a_call_that_never_gets_a_slot_says_so_rather_than_claiming_a_timeout`.
- **Status**: Fixed.

---

## 7. A deliberately cancelled job was reclassified as a fatal tool error

- **Found**: 2026-09-05, reading the log output of a passing test
  (`test_cancellation_actually_reaches_inside_the_tool`). The test was
  green; the captured log said `job.failed` with a `FatalToolError`
  traceback. The assertion and the logs disagreed, and the logs were right
  about something the assertion wasn't checking.
- **Symptom**: cancelling a long-running job logged it as a failure with a
  full traceback, and `JobRunner._execute`'s `except JobCancelled` branch
  never ran — the job only ended up in the right state by accident,
  because `JobRunner.cancel` had already marked it `CANCELLED` and
  `_finish` refuses to overwrite a terminal verdict.
- **Root cause**: `JobCancelled` was a plain `Exception`. It is raised
  *inside* the tool by `JobContext.raise_if_cancelled()`, so on the way
  out it passed through `FunctionTool.run`, whose whole job is to classify
  any unrecognized exception into the two-tier tool taxonomy — turning it
  into a `FatalToolError` before the runner ever saw it. Cooperative
  cancellation is control flow, not a tool failure, but nothing in the type
  hierarchy said so, so the classifier did the only thing it could.
- **Fix**: added `ControlSignal` to `agent/errors.py` — a hierarchy
  deliberately disjoint from `ToolCallError`, for a tool telling the loop
  to do something other than continue when nothing has gone wrong.
  `FunctionTool.run` and `ToolDispatcher.dispatch` now re-raise it
  untouched (the dispatcher logs `tool.call.signalled` rather than
  `tool.call.failed`). `JobCancelled` and `SuspendRun` both subclass it.
  Without this, `SuspendRun` — the signal the entire long-running-job
  design rests on — would have hit exactly the same wall: a suspension
  request reclassified into a fatal error one layer before the loop could
  act on it.
  AGENTS.md §6 gained the rule, since this is a new hierarchy rather than
  an application of an existing one.
- **Regression test**:
  `test_a_cancelled_job_is_not_reported_as_a_failure` (`tests/test_jobs.py`)
  asserts on the captured log rather than only on the final status, since
  the status was already correct for the wrong reason.
- **Status**: Fixed.

---

## 8. `LocalCommandTool`'s timeout kills only the direct child, orphaning its descendants

- **Found**: 2026-09-05, from a design review of what it would take to
  support long-running tools, then confirmed with a standalone repro on
  this Windows machine (see below). Not observed in production traffic, but
  the default configuration is squarely exposed: the CLI tool is opt-in
  (`ENABLE_LOCAL_CLI=1`), yet once on, the default allowlist is
  `git,rg,python,python.exe,pytest` (`app/server.py:177`) — `pytest` and
  `python` spawn children as a matter of course (this repo's own suite
  launches MCP stdio servers), and `git` spawns a pager/credential helper.
  Only `rg` is reliably a leaf. Default timeout is 30s
  (`AGENT_CLI_TIMEOUT_SECONDS`) and the default workspace root is the repo
  itself, so `run_command(["pytest"])` against this very checkout is both
  the most likely first use and a direct trigger.
- **Symptom**: when an allowlisted command exceeds its timeout, the tool
  returns `Command timed out after Ns` and the run continues cleanly — but
  any process the command itself spawned keeps running, unattached and
  unreachable, until it finishes on its own or the machine reboots. For a
  command tree like `npm` → `node` → workers, or `git` → pager/credential
  helper, or `python script.py` → a worker pool, the reported timeout is a
  lie: the expensive part is still burning CPU.
- **Root cause**: `LocalCommandTool.run()` (`agent/local_tools/tools.py:260`)
  launches with a plain `subprocess.Popen` — no `start_new_session=True`
  (POSIX) and no `CREATE_NEW_PROCESS_GROUP`/Job Object (Windows) — so the
  spawned process shares this process's group and gets no kill-group label
  of its own. The timeout handler then calls `process.kill()`
  (`tools.py:290`), which signals exactly one PID. Descendants are not
  reachable from that call: killing the parent immediately reparents them
  (to `init`/PID 1 on POSIX; on Windows the PPID field dangles), so even a
  after-the-fact `children(recursive=True)` walk would find nothing —
  the parent-pointer chain is the only index into the tree, and killing
  the parent is precisely what destroys it. A process tree is a linked
  list that breaks; killing a group needs a label the kernel maintains on
  every member (process group / Job Object / cgroup), applied at spawn
  time, not a tree walked at kill time.
  Secondary effect: the two `drain` reader threads (`tools.py:281-286`)
  read from pipes whose write ends the surviving grandchildren still hold,
  so `stream.read()` never sees EOF. `reader.join(timeout=1)` stops that
  from hanging the run, but the threads and their pipe handles leak.
- **Repro** (dependency-free, run from anywhere; mirrors `tools.py:260-294`
  exactly): `Popen` a `python -c` that itself `Popen`s a `time.sleep(300)`
  child and prints the grandchild's pid, let it exceed a 1s timeout, call
  `process.kill()`, then check the grandchild with `tasklist /FI "PID eq N"`.
  Observed on this machine 2026-09-05:
  ```
  child alive after kill      = False
  GRANDCHILD alive after kill = True
  ```
  Swapping the single `process.kill()` for
  `taskkill /PID <pid> /T /F` on the same script gives
  `GRANDCHILD alive after kill = False`.
- **Fix**: not applied yet. Intended change, both verified in the repro
  above: spawn with a kill-group label —
  `start_new_session=True` on POSIX, `creationflags=CREATE_NEW_PROCESS_GROUP`
  on Windows — and in the `TimeoutExpired` handler kill the group rather
  than the pid: `os.killpg(os.getpgid(process.pid), SIGKILL)` on POSIX,
  `taskkill /PID <pid> /T /F` on Windows. Note `taskkill /T` still walks
  the tree, so it inherits the same race for processes spawned between
  enumeration and kill; it works here because it runs while the parent is
  still alive. A Windows Job Object with
  `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` is the airtight version and is the
  right move if this tool ever runs untrusted or deeply-nested commands.
- **Regression test**: none yet. The repro above is the shape to port —
  assert the grandchild pid is gone after the timeout path runs.
- **Status**: Open. The same defect class blocks the planned long-running
  tool work (a `job_id`-addressed runner has to be able to actually kill
  what it started), so this is worth fixing as part of that rather than in
  isolation.

---

# External review, 2026-09-05

Entries #9-#22 come from one external code review (an independent model was
pointed at the working tree and asked to find defects); #23 and #24 were
found while fixing #22. Every claim in
that report was re-derived here before being acted on — each has a standalone
repro that ran against the pre-fix code, and the repros are what the
regression tests were written from. Nothing was taken on the report's word.

Two things worth recording about the review itself. It grouped what are
really *three symptoms of one root cause* (the SSE endpoint being a
hand-written copy of `ReActLoop`, now #22) as three separate findings, so the
headline count was higher than the number of independent defects. And two of its
findings were correctly *observed* but wrongly *framed* — see #21, which is a
contract that needed stating rather than behaviour that needed changing, and
#20, where the skip logic was defensible and the return value was not.

---

## 9. Every container parameter was advertised to the model as its element type

- **Found**: 2026-09-05, external review; confirmed by calling `_json_type`
  directly on `list[int]` and `dict[str, int]`.
- **Symptom**: a tool declaring `names: list[str]` published a schema saying
  `{"type": "string"}`. A model following that schema sends `"alice"` where
  the tool binds a list, which surfaces as a `TypeError` from inside the
  tool — routed to the dispatcher's `invalid_arguments` retry path, so the
  model is told to "check the arguments and retry" against the same wrong
  schema. It retries, fails identically, and burns its retry budget. The
  measured mapping was `list[int] -> integer`, `dict[str, int] -> string`,
  `List[str] -> string`.
- **Root cause**: `_json_type` (`agent/tools.py`) had one branch for
  *anything* with a `get_origin()`, and that branch implemented `Optional[X]`
  / `Union[...]` semantics — "use the first non-`None` type argument". Every
  generic collection has an origin, so every generic collection was treated
  as a Union of its type parameters. `Optional[int] -> integer` is correct;
  `list[int] -> integer` is the same line of code being wrong. The bug was
  invisible in this repo's own tools because none of them take a container
  parameter — it only bites someone extending the kit, which is exactly the
  audience `@tool`'s auto-schema exists for.
- **Fix**: `_json_type` → `_json_schema`, returning a full schema fragment
  rather than a bare type string, with the cases separated:
  Union/Optional (both `typing.Union` and the 3.10+ `X | None` spelling,
  which has a *different* origin) → first non-`None` member; sequences →
  `{"type": "array", "items": ...}`; mappings → `{"type": "object",
  "additionalProperties": ...}`; `Literal[...]` → an `enum`, which is the
  single most useful thing a tool schema can tell a model. A heterogeneous
  `tuple[int, str]` gets an untyped array rather than a confident lie.
  Recursive, so `Mapping[str, list[int]]` describes both levels.
- **Regression test**: `tests/test_review_fixes.py` —
  `test_a_container_parameter_keeps_its_container_type`,
  `test_optional_still_describes_the_wrapped_type` (guards the case that was
  already right), `test_a_heterogeneous_tuple_is_not_described_as_a_typed_array`,
  `test_a_tools_generated_schema_reflects_its_annotations`.
- **Status**: Fixed.

---

## 10. Malformed tool-call JSON became an empty call that tools happily executed

- **Found**: 2026-09-05, external review; confirmed by driving
  `OpenAILLM.chat` with a fake client returning a truncated `arguments`
  string.
- **Symptom**: a provider that truncated or garbled a tool call's arguments
  produced a call with **no** arguments. For a tool whose parameters all
  have defaults, that is a perfectly valid call, so it *ran* — with defaults
  the model never chose, returning a plausible observation. Measured:
  `'{"text": "target-A'` → `{}` → `send()` executed and returned
  `"sent to default-target"`. Nothing in the transcript told the model its
  call had been malformed, so it had no reason to correct anything.
- **Root cause**: `except json.JSONDecodeError: args = {}` in all three
  places tool calls are decoded (`OpenAILLM.chat`, `DeepSeekLLM.chat`,
  `DeepSeekLLM.astream` in `agent/llm.py`; `BailianLLM` inherits the first).
  `{}` was chosen as a safe default, and it would be — for a tool with
  required parameters, binding fails and the dispatcher's existing retry
  path handles it. The defect only appears when every parameter has a
  default, which is precisely when the empty call is indistinguishable from
  a real one. A "safe" fallback that is silently *valid* is worse than an
  error.
- **Fix**: new `agent.llm.parse_tool_arguments()`, used by all three sites.
  It returns `{}` only for a genuinely empty payload (a real no-argument
  call) and otherwise returns the **raw text** when it will not decode.
  A non-dict then lands in `ToolDispatcher.dispatch`'s existing, already
  tested `not isinstance(arguments, dict)` branch — a recoverable error that
  tells the model and gives it a retry. The message now includes the text
  that failed to parse, since "must be a JSON object" is unhelpful when the
  model believes it sent one. `ToolCall.arguments` is typed `Any` with the
  reason documented on the field.
  Deliberately no new error class: the right handling already existed, the
  parse failure just was not being routed to it.
- **Regression test**: `tests/test_review_fixes.py` —
  `test_unparseable_tool_arguments_are_not_flattened_to_an_empty_call` and
  `test_a_tool_with_all_defaults_is_not_run_on_malformed_arguments`, which
  asserts the tool body never ran (the assertion the original code would
  have passed without).
- **Status**: Fixed.

---

## 11. Job deduplication treated "Alpha" and "alpha" as the same work

- **Found**: 2026-09-05, external review; confirmed by comparing
  `fingerprint()` output for two case-differing argument dicts.
- **Symptom**: submitting a long-running tool with `text="Alpha"` and then
  `text="alpha"` returned the *same* `job_id`, so the second submission was
  handed the first one's result. Case-sensitive URL paths, query strings,
  file contents and identifiers were all affected.
- **Root cause**: `fingerprint()` (`agent/jobs/runner.py`) lowercased the
  entire canonicalized argument JSON. Its own docstring said why: it was
  "canonicalized the same way loop detection canonicalizes a call", copied
  from `_detect_loop` in `agent/trigger/react_loop.py`.
  That is the actual defect — not the `.lower()` itself, but reusing a
  *heuristic's* canonicalization as an *idempotency key*. `_detect_loop`
  over-matching costs at worst one early stop, so lowercasing there is a
  reasonable way to catch equivalent spellings. This key decides whether to
  return a cached result instead of doing the work, so over-matching returns
  the wrong answer. Same code, different contract.
- **Fix**: dropped `.lower()`; `sort_keys=True` stays, so key *order* is
  still normalized and value case is not. The docstring now says explicitly
  that it deliberately no longer matches `_detect_loop`, and why — otherwise
  the next person to notice the divergence "fixes" it back.
- **Regression test**: `tests/test_review_fixes.py` —
  `test_the_job_fingerprint_is_case_sensitive`,
  `test_the_job_fingerprint_still_ignores_key_order` (the property that had
  to survive), `test_case_differing_submissions_are_two_jobs` end-to-end
  through `JobRunner.submit`.
- **Status**: Fixed.

---

## 12. A heartbeat could resurrect a job that had already been cancelled

- **Found**: 2026-09-05, external review; confirmed with a hand-interleaved
  repro, then re-confirmed through the real `JobRunner._heartbeat`.
- **Symptom**: `cancel(job_id)` returned a job marked `CANCELLED`, and a
  progress heartbeat arriving immediately afterwards moved it back to
  `RUNNING`. The caller had already been told the job was cancelled. The
  same shape applied to the duration watchdog and to `_execute`'s initial
  `RUNNING` transition — a job cancelled between `submit()` and the worker
  thread picking it up was marked running again.
- **Root cause**: every state transition in `JobRunner` was
  `store.get()` → mutate the snapshot → `store.put()`, with an
  `if job.terminal: return` guard between the get and the put. That guard
  reads a value another thread is free to change before the put lands: a
  textbook check-then-act race. `JobStore` offered only unconditional `put`,
  so there was no way to express "write this **only if** the stored row is
  still non-terminal" — the check had to live in the caller, where it cannot
  be atomic. `_finish` already had a comment explaining that a terminal
  verdict must win; the comment was right and the mechanism could not
  enforce it.
- **Fix**: moved the condition into the store, where it can be atomic.
  `JobStore` gained two primitives, implemented in both `InMemoryJobStore`
  (under its existing `RLock`) and `SQLiteJobStore` (one statement with a
  `status NOT IN (terminal)` predicate):
  - `put_if_not_terminal(job) -> bool` — compare and write together;
  - `heartbeat(job_id, at=, progress=) -> bool` — a *partial* update, so a
    heartbeat cannot carry a stale copy of any other field back into the
    store even in principle.
  `_heartbeat`, `_finish`, `_time_out`, `cancel` and `_execute` all use
  them. `cancel` additionally re-reads and returns what is actually stored
  when it loses the race, rather than the object it optimistically built.
- **Regression test**: `tests/test_review_fixes.py`, parametrized over both
  store implementations — `test_a_heartbeat_cannot_resurrect_a_cancelled_job`,
  `test_a_job_cancelled_before_its_worker_starts_stays_cancelled`,
  `test_put_if_not_terminal_refuses_to_overwrite_a_terminal_verdict`, plus
  the positive cases so the guard cannot be "fixed" by making it always
  refuse.
- **Status**: Fixed.

---

## 13. Reading a memory could undo its deletion

- **Found**: 2026-09-05, external review; confirmed against
  `InMemoryMemoryRepository` and re-confirmed through `MemoryManager.recall`.
- **Symptom**: a memory deleted (tombstoned, expired, or superseded) while a
  concurrent `recall()` was in flight came back `ACTIVE`, with `deleted_at`
  cleared. Once the vector index was rebuilt, the deleted content was
  searchable again. For a subsystem whose entire purpose is policy-controlled
  retention, a delete that a *read* can undo is the worst available failure.
- **Root cause**: `MemoryManager.recall()` stamps `last_accessed_at` on every
  hit, and did it as `repository.get()` → mutate → `repository.update()`.
  `update()` replaces the whole record, so the write carried the entire
  pre-deletion snapshot — status, `deleted_at`, `deletion_reason` and all —
  back over the delete. The `record.status != ACTIVE` check ran against the
  stale read, so it could not see the delete either.
  Secondary, and independent of any race: this rewrote every field of every
  hit to change one timestamp, so a ten-result recall cost ten full-row
  writes.
- **Fix**: `MemoryRepository.touch_if_active(record_id, accessed_at=)`,
  implemented in both repositories — a conditional partial update that writes
  only the access timestamps and only while the record is still `ACTIVE`. The
  SQLite version carries `status=?` in the `WHERE` clause, so a delete that
  commits first leaves the UPDATE matching zero rows.
  It returns the updated record or `None`, and `recall()` drops any hit that
  returns `None` — which also correctly handles the ordinary (non-racing)
  case of the vector index lagging behind a deletion, since the index is
  derived data and is allowed to lag while the repository is not.
- **Regression test**: `tests/test_review_fixes.py`, parametrized over both
  repositories — `test_touching_a_deleted_memory_does_not_revive_it`,
  `test_touching_an_active_memory_stamps_it`,
  `test_touching_a_missing_memory_returns_none`.
- **Status**: Fixed.

---

## 14. `ReActAgent`'s attributes were copies, so writing one silently did nothing

- **Found**: 2026-09-05, external review; confirmed by asking
  `AgentGateway.run()` for `max_steps=1` and watching the agent run 5 steps.
- **Symptom**: `AgentGateway.run(agent, task, max_steps=1)` ran the agent to
  its *original* budget. No error, no warning, no log line — the override was
  accepted and ignored. Measured: requested 1, executed 5 steps and 5 LLM
  calls.
- **Root cause**: `ReActAgent` is a thin facade over `ReActLoop`, and its
  `__init__` assigned `self.max_steps = max_steps` (and fourteen other
  attributes) as plain copies, with the comment "Expose attributes for
  backward compatibility". Reading them worked. Writing one changed the copy
  while `ReActLoop.run()` went on reading `self.max_steps` on the *loop*.
  `AgentGateway.run` does exactly that — save, overwrite, run, restore —
  which is a reasonable thing to do to an object whose attribute is real.
  Every one of the fifteen copied attributes had the same defect; `max_steps`
  is just the one something actually wrote to.
  Not reachable from HTTP: `/api/run` passes `max_steps` into
  `_build_leader_runtime`, which constructs a fresh agent. The Python API is
  affected, which includes anything a reader of the README would write.
- **Fix**: replaced the copies with generated properties that read *and*
  write through to `self._loop` (`agent/agent.py`). Identical read API, and
  writes now land. Generated from a `_DELEGATED` tuple rather than written
  out fifteen times, so a future attribute cannot be added to one list and
  forgotten in the other.
- **Regression test**: `tests/test_review_fixes.py` —
  `test_writing_a_facade_attribute_reaches_the_loop` (both directions) and
  `test_the_gateways_per_request_step_override_is_applied_and_restored`,
  which asserts the override took effect *and* was restored afterwards.
- **Status**: Fixed.

---

## 15. `total_deadline_seconds` bounded sleeping, not elapsed time

- **Found**: 2026-09-05, external review; confirmed with a fake clock.
- **Symptom**: a policy with `total_deadline_seconds=10.0` accepted a result
  that arrived at **18.1s**. The deadline reliably stopped a run whose
  *backoff* would exceed it (which is what BUGS.md #4's test checked) and did
  nothing about a run whose *attempts* did.
- **Root cause**: `_remaining()` was consulted in exactly one place — inside
  `if attempt > 1:`, compared against the next backoff. Nothing bounded an
  attempt itself. Each attempt carried `timeout_seconds` (60s by default),
  configured once on the SDK client at construction time, so the real worst
  case was `max_attempts × timeout_seconds + backoff` — with the defaults,
  ~183s against a declared 180s ceiling, and unboundedly worse for a policy
  with a short deadline and a long per-attempt timeout. BUGS.md #4 claimed
  this ceiling existed; it was half-implemented.
- **Fix**: `call_with_retry`'s `fn` now takes one argument — **this attempt's
  timeout** — computed as `min(timeout_seconds, remaining)`, and the loop
  raises before making a call at all if the budget is already spent. The four
  provider call sites pass it straight through to the SDK's per-request
  `timeout=` (`agent/llm.py`, `agent/memory/embeddings.py`), since only the
  SDK can enforce a deadline on a socket it owns.
  `client_kwargs`' client-wide `timeout` stays as the default for anything
  not routed through `call_with_retry`, with its now-secondary role noted.
  Measured after the fix: per-attempt budgets `[10.0, 0.9]` against a 60s
  `timeout_seconds`, giving up at exactly 10.0s.
- **Regression test**: `tests/test_review_fixes.py` —
  `test_each_attempt_is_capped_by_the_remaining_total_budget` (asserts both
  the clamped budgets handed to each attempt and the wall-clock ceiling) and
  `test_an_attempt_gets_the_policy_timeout_when_no_total_deadline_is_set`.
  `tests/test_retry.py`'s existing 15 tests were updated to the new `fn`
  signature.
- **Status**: Fixed.

---

## 16. A turn that called two tools recorded one, and could report a failure as a success

- **Found**: 2026-09-05, external review; confirmed with a single turn
  issuing `echo` (succeeds) and `fails` (raises `RecoverableToolError`).
- **Symptom**: the trajectory recorded `action = {"name": "echo"}` and
  `observation = "hi\nERROR calling 'fails': boom"`. The second tool's name
  and its failure were both gone as *structured* data — the error text
  survived only as a suffix on the first call's output. Downstream:
  `SubagentResult.tool_call_summary()` reported `[{"tool": "echo", "ok":
  true}]`, so a Leader reading a Worker's card saw one clean call where two
  had run and one had failed. `EvalHarness`'s `expect_tool` check and
  trajectory score read the same flattened view, and `_tools_used` (which
  feeds the tool selector's "never hide a tool already used" guard) missed
  the second tool entirely.
  The loop's own failure handling was *not* affected — forced reflection
  triggers off the observations, so it fired correctly. The defect is in the
  persisted trajectory and everything that consumes it.
- **Root cause**: `Step` modelled one action per step
  (`action`/`observation` singular), which was true when it was written and
  stopped being true once parallel tool calls were supported. `_act_node`
  bridged the gap by assigning `step.action = tool_calls[0]` and joining
  every observation into one string — a lossy projection with no way back.
- **Fix**: `Step.tool_calls`, one `{id, name, arguments, observation, ok}`
  entry per call, written by `Step.record_tool_call()` which also keeps
  `action`/`observation` in sync so existing consumers (the UI, checkpoints,
  `_detect_loop`) are untouched. `Step.from_dict` back-fills a single entry
  from the flattened view, so trajectories and checkpoints written before
  this change still read as one shape.
  Consumers moved to the per-call records: `_tools_used`,
  `SubagentResult.tool_call_summary` (which keeps the flattened path as a
  fallback for old data), `EvalHarness._used_expected_tool` and
  `_trajectory_score`. `reflection.forced` now logs `failed_tools` rather
  than implying the first call was the one that failed.
- **Regression test**: `tests/test_review_fixes.py` —
  `test_every_tool_call_in_a_turn_is_recorded_separately`,
  `test_a_workers_tool_summary_reports_both_calls`,
  `test_the_flattened_view_is_still_populated_for_existing_consumers`,
  `test_a_pre_existing_trajectory_without_per_call_records_still_summarizes`,
  `test_a_legacy_step_backfills_one_call_record_on_restore`,
  `test_the_tool_selector_never_hides_a_second_tool_from_the_same_turn`.
- **Status**: Fixed. The SSE path still records no steps at all — that is
  #22, and is deliberately not patched here.

---

## 17. `expect_tool` was computed and then dropped from the pass/fail score

- **Found**: 2026-09-05, external review.
- **Symptom**: a task declaring `expect_tool: "calculator"` passed on
  substring match alone. An agent that answered "42" from the model's own
  weights, never calling the tool the task exists to exercise, scored
  identically to one that used it. Since the headline number in the README is
  the rule-based success rate, this inflated exactly the comparisons
  (all-tools vs. BM25 selection vs. delegation) the eval exists to make.
- **Root cause**: `_used_expected_tool` existed and was correct, but was
  wired only into `_trajectory_score` (a separate, secondary average).
  `_rule_score` checked substrings and `stop_reason == "finished"` and
  returned. The README described rule scoring as including the tool check;
  the code did not.
- **Fix**: `_rule_score` now fails a task whose `expect_tool` was not called
  (`used is not False`, so a task that declares no expected tool is
  unaffected). `_tool_names()` extracted so the tool check reads per-call
  records — see #16, without which this fix would still miss a tool called
  second in a parallel turn.
- **Regression test**: `tests/test_review_fixes.py` —
  `test_a_task_that_skipped_its_expected_tool_does_not_pass`,
  `test_a_task_without_an_expected_tool_is_unaffected`,
  `test_the_expected_tool_is_found_in_a_multi_call_turn`.
- **Status**: Fixed. **The published eval numbers predate this** and were
  computed with the looser rule; they need re-running before being quoted
  anywhere.

---

## 18. The LLM judge scored "I cannot say whether this would pass" as a pass

- **Found**: 2026-09-05, external review.
- **Symptom**: `_judge_score` returned `True` for any reply containing the
  substring `"pass"` anywhere. A refusal to grade, a hedge, or a verdict with
  reasoning attached ("this does not pass the bar") all scored as passes.
  `"FAIL"` happened not to contain the substring, which is the only reason
  the metric produced plausible-looking numbers at all.
- **Root cause**: `"pass" in (resp.content or "").strip().lower()` — a
  containment test standing in for parsing an enumerated verdict. It also
  silently conflated "the judge said FAIL" with "the judge did not answer the
  question", which are different facts and only one of them is about the
  agent.
- **Fix**: match the first token against `{"pass", "fail"}` after stripping
  punctuation and formatting. Anything else is a *grading* failure: it logs
  `eval.judge.invalid_verdict` and scores `False`, because an ungradeable
  reply must not silently count as a success. The prompt now asks for exactly
  one word.
- **Regression test**: `tests/test_review_fixes.py` —
  `test_the_judge_reads_a_verdict_not_a_substring`, parametrized over the
  replies that used to be misread.
- **Status**: Fixed.

---

## 19. CI claimed Python 3.9 support that `pip install` could never have delivered

- **Found**: 2026-09-05, external review; confirmed by reading the installed
  `mcp` package metadata (`Requires-Python: >=3.10`) and by checking whether
  anything transitively provides FastAPI.
- **Symptom**: two independent packaging defects, both of which mean a green
  local run says nothing about a clean environment.
  1. `.github/workflows/ci.yml` ran a matrix including `"3.9"`, and
     `requirements.txt` depended unconditionally on `mcp>=2.0,<3`, which
     declares `Requires-Python: >=3.10`. The 3.9 leg could not have got past
     `pip install -r requirements.txt`.
  2. Five test modules import `fastapi.testclient`, and FastAPI was not in
     `requirements.txt` at all. `mcp` pulls in `starlette`, `uvicorn` and
     `sse-starlette` but **not** `fastapi` (verified against the installed
     dependency metadata), and `TestClient` needs `httpx`, which is also not
     a FastAPI dependency. Locally both happened to be installed.
- **Root cause**: the optional dependencies carried
  `; python_version >= "3.10"` markers, which made 3.9 look *feature-reduced*
  (no `openai`, no `chromadb` — both genuinely optional) rather than
  unsupported. That framing hid the fact that a core dependency had the same
  floor. The FastAPI omission is the ordinary version of the same problem:
  the server was added to a repo that already had it installed.
- **Fix**: dropped 3.9 from the CI matrix and stated the 3.10 floor at the
  top of `requirements.txt`; the now-redundant `python_version` markers were
  removed rather than left to imply 3.9 is partially supported. Declared
  `fastapi`, `uvicorn` and `httpx` explicitly, with a comment naming what
  needs each.
- **Regression test**: none — a dependency-declaration defect can only be
  caught by installing into a clean environment, which is CI's job. Fixing
  the matrix is what makes CI able to catch the next one.
- **Status**: Fixed. Splitting into `core` / `server` / `dev` extras is the
  right next step and is not done; everything still installs together.

---

## 20. Re-publishing a document's earlier body was silently skipped

- **Found**: 2026-09-05, external review; confirmed against both repository
  implementations.
- **Symptom**: publish v1=alpha, then v2=beta, then v3=alpha (a rollback).
  The third call returned `skipped=True` along with the **superseded** v1
  document, and v2 remained the active version. The caller was told the
  content was already indexed — true but irrelevant — and handed a document
  that was not the effective one. A legitimate rollback did nothing, and said
  so in a way that read like success.
- **Root cause**: the dedupe check in `RAGIngestionService._ingest_text`
  matched on `(checksum, logical_id, chunker_version)` and ignored both
  `status` and `version`. In a corpus where documents are versioned and
  superseded, a document's identity is not its bytes: version, effective
  dates and provenance are all part of it. Matching on content alone answers
  "have I seen these bytes" when the question is "is this the live version".
  This is the one finding where the report's framing was off — it read as
  "the skip is wrong". The skip is a reasonable optimisation; the wrong part
  was skipping against a *non-live* row, and returning it as though it were
  current.
- **Fix**: the skip now requires the match to be `ACTIVE` **and** at the same
  `version` — i.e. a genuine re-ingest of what is currently live. Anything
  else publishes a new version normally, and the result carries a warning
  naming the version whose body it duplicates, so an operator can see a
  rollback happened rather than inferring it.
  `find_by_checksum` was made deterministic in the same change: with
  identical content now legitimately present at several versions, "any
  matching row" was ambiguous, and the two implementations disagreed
  (in-memory returned insertion order, SQLite returned `rowid DESC`). Both
  now prefer the `ACTIVE` row.
- **Regression test**: `tests/test_review_fixes.py`, parametrized over both
  repositories —
  `test_republishing_a_superseded_body_as_a_new_version_is_not_skipped` and
  `test_reingesting_the_live_version_is_still_skipped` (the behaviour that
  had to survive).
- **Status**: Fixed.

---

## 21. `max_tokens` ignored the prompt, so one call could overshoot it without limit

- **Found**: 2026-09-05, external review.
- **Symptom**: `max_tokens=1` with a call reporting 101 tokens of usage
  finished successfully, `stop_reason="finished"`, `tokens=101`.
- **Root cause**: `ctx.over_budget()` compares `tokens_used` — tokens already
  *spent* — against the ceiling, and runs at the top of `_think_node`. A run
  one token under its limit was therefore free to issue a call with an
  arbitrarily large prompt; the overshoot was bounded only by the model's
  context window.
  The report filed this as a defect. It is half a defect: a *post-hoc*
  ceiling is the correct design for an anti-runaway guardrail, which is what
  `ExecutionContext` documents this as, and no ceiling can be exact because
  nothing knows the completion size before the call. But "unbounded
  overshoot" is not a contract anyone would choose, and it was never written
  down.
- **Fix**: `_think_node` now also projects the *input* cost before calling —
  `tokens_used + _prompt_tokens(managed, offered)` — and stops the run if
  that alone would breach the ceiling. `_prompt_tokens` counts the offered
  tool schemas as well as the transcript, because a 56-tool registry is
  several thousand tokens of prompt on every step and omitting it
  systematically under-counts exactly the runs most at risk.
  This makes the overshoot bounded by the completion size rather than
  unbounded. The contract is now stated where it is enforced: a ceiling with
  a known overshoot, not a hard cap. A true cost cap needs a per-run budget
  aggregated across Workers, which is a separate piece of work.
- **Regression test**: `tests/test_review_fixes.py` —
  `test_a_call_whose_prompt_alone_blows_the_budget_is_not_made` (asserts the
  model was never called), `test_a_generous_budget_still_runs_normally`,
  `test_the_offered_tool_schemas_count_toward_the_projected_prompt`.
- **Status**: Fixed.

---

## 22. The SSE endpoint is a hand-written copy of `ReActLoop`, and has drifted

- **Found**: 2026-09-05, external review (filed there as three separate P1s);
  all three confirmed by driving `_stream_leader_steps` directly with a fake
  streaming LLM.
- **Symptom**: three defects, one cause.
  1. **The event loop blocks for the duration of every tool call.**
     `_stream_leader_steps` is an `async` generator that calls the
     synchronous `dispatcher.dispatch()` inline. Measured: with a tool
     sleeping 300ms, a coroutine scheduled to wake at 30ms woke at **342ms**.
     Every other request on the process is stalled for as long as any
     streaming run's tool takes — and MCP calls, subagent delegation and
     `run_command` are all seconds, not milliseconds.
  2. **A run that suspends on a long-running job crashes the stream.** The
     act phase catches `FatalToolError` only. `SuspendRun` is a
     `ControlSignal` (see #7) and propagates straight out of the generator.
     Measured: `uncaught_error=SuspendRun`, no `suspended` event emitted, no
     checkpoint saved. The client sees a stream that stops mid-run, and there
     is no run id to resume — the work is stranded, jobs still running.
  3. **Reported metrics are wrong.** The loop uses a local `step_idx` and
     never calls `ctx.new_step()`, but the final stats report
     `len(ctx.steps)`. Measured: 2 model calls, `done.steps = 0`. Token
     accounting is `estimate_tokens_simple(full_content)` — output text only,
     so the transcript, the tool schemas and the tool arguments are all
     uncounted. Measured: a ~1000-token prompt recorded as **5** tokens.
     `/api/stream` therefore also has no working token budget, since
     `over_budget()` reads a number that barely moves.
- **Root cause**: one cause, not three. `/api/run` executes through
  `ReActLoop`; `/api/stream` re-implements the same state machine inline in
  `app/server.py` so it can yield SSE events between phases. Everything added
  to the loop since has had to be added twice, and the copies have drifted:
  forced reflection was ported (with cross-referencing comments, which is why
  it is still correct in both), while step recording, suspension and token
  accounting were not. #16's per-call trajectory records are the newest thing
  the SSE path does not have.
  The structural problem is that streaming is an *output* concern being
  solved by duplicating *control flow*.
- **Fix**: applied, as the refactor it needed rather than three patches
  (patching the symptoms separately would have produced a fourth copy of the
  logic to keep in sync). `ReActLoop` now emits a run-event stream both
  endpoints consume, and the ~170-line hand-written loop in `app/server.py`
  is gone. Six steps, the first four behaviour-preserving by construction —
  each landed with the whole existing suite passing and **no test changed**:

  1. `agent/trigger/events.py` — `RunEvent` plus the effect vocabulary.
  2. `StateGraph.iter_steps()` yields `(name, node)` and takes the resulting
     state back, so the *caller* owns node execution while the graph keeps
     owning routing. `compile()` is now that plus a two-line runner, so the
     two cannot disagree about edges.
  3. Nodes became generators. This is the step that makes the whole thing
     work and the one the original plan hand-waved ("share the node
     implementations"): `_act_node` contained a blocking
     `dispatcher.dispatch(...)`, an async driver needs `await` there, and a
     `def` cannot `await`. So a node no longer performs its own I/O — it
     `yield`s `CallModel` / `CallTool` / `ManageContext` and is handed the
     result back. One node body, drivable by either driver. Exceptions are
     `throw()`n back in, so each node's own `try/except` around its I/O
     reads exactly as it did when the call was inline — which is where
     `TransientLLMError` still becomes a graceful stop and `SuspendRun` still
     becomes a checkpoint.
     `ManageContext` covers the call that is easiest to forget:
     `ShortTermMemory.manage()` summarizes the overflow window with a *model
     call*, so leaving it in the node body would have left the async driver
     with a blocking provider call it could not see.
  4. `_drive` / `_adrive` (about fifteen lines each) plus `_perform` /
     `_aperform`. The async side runs tool dispatch, context management,
     context-provider preparation and memory writes in `asyncio.to_thread`.
  5. `/api/stream` became a translator: `RunEvent` → `_sse(...)`.
  6. Deleted the duplicate, including the cross-referencing comments that
     existed only to warn that a copy existed. Their disappearance is the
     real deliverable.

  Measured after: the 300ms tool now delays a 30ms coroutine to **35ms**
  (was 342ms); a suspending run emits a `suspended` event carrying a
  `run_id` that `POST /api/runs/{run_id}/resume` accepts, with the
  checkpoint saved before the event is sent; `steps` and `tokens` come from
  the one `ExecutionContext` and a 4000-character prompt is counted rather
  than reported as 5 tokens.

  Two things the streaming path *gained* by no longer being a copy, neither
  of which was in scope: loop detection (a model repeating one identical
  call used to run to the full step budget there), and the same
  `stop_reason` vocabulary as `POST /api/run` (it used to invent a bare
  `"max_steps"` of its own).

  `Usage.estimated` was added in the same change: a streamed reply carries no
  usage block from any provider here, so both halves are estimated —
  reporting an estimate is fine, reporting it as measured is not.

  `app/server.py` is ~250 lines shorter net.
- **Regression test**: `tests/test_unified_execution.py` — one per symptom
  (`test_a_slow_tool_does_not_stall_the_event_loop`,
  `test_a_streamed_run_that_suspends_says_so_and_saves_a_checkpoint`,
  `test_the_streaming_path_reports_the_steps_it_actually_took`), plus the
  properties that had to survive: `test_run_is_exactly_a_drain_of_iter_run`,
  `test_the_sync_and_async_drivers_produce_the_same_run`, and
  `test_events_pair_up_one_per_tool_call`. Plus
  `test_the_streaming_path_now_detects_a_loop_too` in
  `tests/test_server_stream_incomplete_run.py` for the capability it gained.
- **Status**: Fixed. Design and rationale kept in
  `docs/unified-execution-core.md`.

---

## 23. The graph's transition cap fired before the step budget it was protecting

- **Found**: 2026-09-05, while unifying the execution core (#22) — a
  streaming run that should have reported `max_steps` reported
  `max_transitions (200)` instead. Pre-existing on **both** paths, not
  introduced by that work: `run()` has always driven the graph through
  `compile()`, whose cap is the same 200.
- **Symptom**: a long run stopped with
  `stop_reason = "max_transitions (200)"` — a number about the graph engine,
  not about the run. Nothing downstream could act on it: it is not a budget
  reason, not a loop, not a failure anyone configured.
- **Root cause**: `StateGraph.compile()`/`iter_steps()` take
  `max_transitions=200`, a safety net against a graph that cannot terminate.
  But a ReAct *step* costs two transitions (think, act) and three when a
  tool failure forces a reflection turn, so 200 transitions is roughly 66
  steps — and the shipped `leader.max_steps` is **100**. The engine's
  safety net was therefore tighter than the budget it was supposed to be
  protecting, and tripped first on any run that used its full allowance.
  Nothing caught it because no test ran a long enough loop: `MockLLM`
  answers within a couple of steps.
- **Fix**: `ReActLoop._max_transitions()` derives the cap from the budget —
  `max(200, max_steps * 4 + 20)` — and both `iter_run` and `aiter_run` pass
  it. Computed per run rather than at construction, because `max_steps` is
  writable (see BUGS.md #14). `ExecutionContext.over_budget()` remains the
  authoritative guard; the graph cap is back to being what it was meant to
  be, a net for a graph that cannot terminate at all.
- **Regression test**:
  `test_the_graph_transition_cap_never_fires_before_the_step_budget`
  (`tests/test_unified_execution.py`) — a model that never answers, with
  `max_steps=100`, must stop with `budget: max_steps (100) reached` and
  exactly 100 steps.
- **Status**: Fixed.

---

## 24. Six tests were spending real money on every local run

- **Found**: 2026-09-05, immediately after running a manual SSE sanity check
  that returned a real model's answer and a real `call_00_...` tool-call id.
- **Symptom**: `app/server.py` calls `load_dotenv()` at import, and
  `_auto_llm` selects DeepSeek the moment `DEEPSEEK_API_KEY` is present. So
  on any machine with a populated `.env` — the developer's — any test
  reaching a server endpoint without patching the model factory issued live,
  billed API calls. It passed either way, so nothing pointed at it. The
  external review's own run reported "340 passed, 5 skipped … no real model
  was called" precisely because it had disabled `.env` loading; the same
  suite here silently did the opposite.
- **Root cause**: the guard was per-test discipline (`monkeypatch.setattr(
  server, "_build_llm", ...)`) rather than a default. Discipline holds until
  someone adds a test that does not know it needs it — which is exactly what
  happened while writing #22's regression tests.
- **Fix**: `tests/conftest.py` — an autouse fixture pointing the server's
  model factories at `MockLLM` for every test. A test wanting a specific
  fake still overrides it, since its own `monkeypatch` runs later and wins.
  `_build_fast_llm` is patched to *delegate* to `_build_llm` rather than
  returning its own `MockLLM`, mirroring the real `models.fast:
  provider: auto` fallback — otherwise a test patching only `_build_llm`
  would silently lose the fast tier, the exact trap that function's docstring
  already warns about. (One test, `test_conversation_title_...`, caught this
  during the fix.)
  Deliberately narrow: the API keys are **not** unset. `test_tool_scaling*`
  and `test_hierarchical_agent` are *intentionally* live — they measure a
  real model's tool-selection accuracy, which no fake can stand in for — and
  gate themselves on a key being present. Those are a deliberate choice to
  spend money; this guards the accidental case.
- **Regression test**: the fixture is the guard, and it is autouse, so it
  applies to every test written from now on without anyone remembering it.
- **Status**: Fixed. Worth noting separately: those intentional live tests
  still run by default on any machine with a key configured, so a plain
  `pytest` there costs money. Making them opt-in (a marker, or
  `RUN_LIVE_LLM_TESTS=1`) is a reasonable follow-up but is a change to a
  documented design decision, not a defect.

---

## 25. Suspended runs resumed with unanswered tool calls

- **Found**: 2026-09-05, offline review with a strict model-protocol fake.
- **Symptom**: resuming a checkpoint sent an assistant tool-call batch without
  the corresponding tool replies. Later calls in the same batch disappeared.
- **Root cause**: the pending batch and its Step lived in transient graph state.
  SuspendRun ended that driver after writing assistant.tool_calls; restore
  started at think without completing the pending wait.
- **Fix**: keep the batch, step index, cursor and message flag in ExecutionContext.
  Resume re-polls the interrupted wait and completes the original batch before
  another model call. Completed observations never replay their tools. Legacy
  checkpoints reconstruct the unfinished prefix from the transcript; an explicit
  empty tool_calls list is no longer upgraded into a phantom successful call.
  The resumed prompt guard uses the saved context's token budget.
- **Regression test**: tests/test_resume_execution.py covers strict tool-message
  pairing, actual job evidence, repeated suspension, multiple waits, no replay,
  legacy snapshots, reflection, and saved step/token budgets on both drivers.
- **Status**: Fixed. A suspending operation must be safe to poll again; the
  built-in await_jobs is. Arbitrary crash-time side effects are not exactly-once.

---

## 26. Stream failures lost admission cleanup or released it too soon

- **Found**: 2026-09-05, max_concurrency=1 with injected setup and disconnect errors.
- **Symptom**: failed initialization left the next request waiting for a slot.
  Closing a body before its first iteration also skipped the generator's finally.
- **Root cause**: admission was acquired in the route, but its cleanup lived only
  inside a deferred generator. Session writes preceded that generator's try;
  an exception in orchestrator.close skipped the subsequent slot release.
- **Fix**: StreamLifetime owns cleanup across setup, body iteration and ASGI
  response delivery. ExitStack runs every cleanup even if one raises. A late
  semaphore acquisition releases itself when its awaiter was cancelled.
  Blocking execution is drained before cancellation unwinds the stream, so an
  in-flight tool does not keep running behind a newly released admission slot.
- **Regression test**: tests/test_stream_lifetime.py covers setup/storage/cleanup
  failures, unstarted bodies, ASGI send failure, late admission and cancellation.
- **Status**: Fixed. Blocking local I/O must still have its own timeout; awaiting
  its actual termination is necessary to keep admission accounting correct.

---

## 27. Concurrent resume executed the same checkpoint twice

- **Found**: 2026-09-05, two simultaneous resume requests synchronized at execution.
- **Root cause**: load, execute and delete were independently synchronized but the
  entire resume lifecycle had no owner, allowing both requests to run the tail.
- **Fix**: memory and SQLite stores now atomically claim using an owner token and
  revision. Only that owner/version can release with a new suspended snapshot or
  complete the run. SQLite migrates old tables and guards separate connections.
  Claim, execution and finalization run in one worker; cancelling its HTTP awaiter
  does not relinquish ownership while that worker continues. Setup failures
  release the claim; failures after execution starts retain it for reconciliation.
  GET reports claimed runs as not ready; competing resumes receive HTTP 409.
- **Regression test**: tests/test_checkpoint_claims.py covers races, stale owners,
  cancellation, failed setup, unknown execution outcomes and legacy migration.
- **Status**: Fixed. Claims do not expire automatically: after a crash, verify
  the old executor has stopped and reconcile effects before explicitly releasing
  its claim. Successful sequential replays retain the previous HTTP 404 behavior.

---

## 28. Job deduplication only worked for sequential submissions

- **Found**: 2026-09-05, concurrent identical submissions produced two job ids and
  two tool executions.
- **Root cause**: find_reusable and put were separate operations; the runner lock
  was acquired after insertion and did not protect different runner processes.
- **Fix**: store.get_or_create atomically selects or inserts within a run scope.
  SQLite uses BEGIN IMMEDIATE; the memory implementation holds one lock.
  Pending/running work stays reusable regardless of TTL, while successful results
  obey TTL measured from their original submission. Failed, cancelled and timed-out invocations can be retried.
  LongRunningTool propagates the current run id, and invalid inputs are rejected
  before scheduling. Queue admission and finished-future cleanup are bounded.
- **Regression test**: tests/test_job_reliability.py and tests/test_jobs.py exercise
  concurrent stores/runners, active work beyond TTL, run isolation and queue limits.
- **Status**: Fixed. Deduplicated admission does not make external side effects
  transactional or recover a process that crashed during an external write.

---

## 29. Typed tool schemas were not enforced before execution

- **Found**: 2026-09-05, passing value="2" to an integer tool produced "22" or
  raised FatalToolError instead of returning an argument correction.
- **Root cause**: inspect.signature.bind checks names and binding, not annotations.
  ToolRegistry dispatched directly into implementations without schema validation.
- **Fix**: validate JSON-compatible inputs and declared schemas before execution.
  Type, required, enum, nesting and extra-field errors become RecoverableToolError.
  FunctionTool also validates direct calls. Optional/Union/Any schemas now describe
  all supported values; runtime-injected job_context stays outside model arguments.
  Schemas are checked at registration and validation never retrieves remote refs.
  Internal tool exceptions retain their original fatal/recoverable classification.
- **Regression test**: tests/test_tool_validation.py covers no-side-effect rejection,
  a model correcting its next call, nested/custom schemas, optional values,
  nonfinite JSON values, references and genuine internal failures.
- **Status**: Fixed. jsonschema is now an explicit runtime dependency.

---

## 30. A timed-out job still occupied its execution thread

- **Found**: 2026-09-05, a noncooperative job timed out with worker=1 while the next
  fast job remained queued behind its still-running thread.
- **Root cause**: watchdogs changed JobStatus and set an Event without a mechanism
  to stop the underlying Python call.
- **Fix**: jobs default to an isolated spawned process serialized with cloudpickle.
  A fixed supervisor pool owns the child and its process tree (Windows Job Object
  or POSIX process group). Startup and execution have separate deadlines.
  Cancellation/timeout reaps the invocation before the owner publishes terminal
  status; cross-runner cancellation is a persisted request until the owner stops.
  Parallel work, queued jobs and result size are bounded. Cancelled queued calls
  retain admission until actually dequeued, so cancellation cannot accumulate
  hidden executor payloads. Completed runtime bookkeeping is removed. A cooperative compatibility mode is explicit and does
  not claim to forcibly stop Python threads.
- **Regression test**: tests/test_job_reliability.py checks process and descendant
  termination, a subsequent fast job, cancellation, startup/output limits,
  cross-runner cancellation and completed-state cleanup.
- **Status**: Fixed for the default process mode. Existing in-process clients,
  locks and shared-state tools must be constructed in the child or explicitly
  select cooperative mode with bounded I/O. Process isolation is not a security
  sandbox and does not provide automatic crash recovery.

---

## 31. 分页终页没有成为运行时可检查的完成状态

- **发现**：2026-09-06，Agent 设计评估 `TOOL-07`。旧轨迹已经读到 `next=null`，模型仍从 `START` 重新读取，总计查询 6 次，最终耗尽预算。
- **根因**：终页只是一条给模型看的观察。运行时没有保存已收集数据和分页完成状态，也没有阻止已完成集合再次访问后端。
- **修复**：新增显式 `ObservationProgress` / `Pagination` 配置。分页状态存入 `ExecutionContext`，合并、去重已观察的记录；终页后不再向模型提供该分页工具，模型仍然调用时返回收集结果的缓存，不重新请求后端。首轮复测还发现模型未读到终页就提交答案，因此补充完成守卫：只要已经开始的分页集合仍未完成，就拒绝提前 final，反馈从真实工具观察取得的下一游标与已收集记录，让下一轮继续读取。
- **回归测试**：[tests/test_progress.py](tests/test_progress.py) 的 `test_terminal_page_is_cached_without_reexecuting_the_collection` 验证终页缓存；`test_premature_pagination_completion_is_rejected_until_terminal_page_is_observed` 和 `test_pagination_never_accepts_success_without_terminal_and_keeps_step_limit` 验证提前完成被拒绝，且不能突破步数预算。
- **限制**：只有应用声明的只读分页工具启用此行为。当前完成状态会隐藏整个工具，适用于每个工具在一次运行中处理一个集合；多集合、实时刷新和写入工具不能直接套用该缓存策略。缓存保护也不保证模型一定生成正确的最终答案。
- **状态**：第二轮已没有无限重复终页后端调用，但本条仍因首次传入非法字符串 `"null"`、随后反思和冗长中间文本消耗预算而未完成。第三轮加入 #40 的回放限长后仍失败：模型传入 `"null"`、`"p-2"` 等非法参数，累计使用 5959 token 后未在预算内完成任务。运行时守卫与分页业务完成是两项不同结论，不能据此声明本用例已修复通过。

---

## 32. 修改参数可以绕过只比较工具调用身份的停滞检测

- **发现**：2026-09-06，固定刺激驱动真实运行时的 `BUDGET-04`。搜索词、页码不断变化，但每次仍返回空结果和同一版本；旧实现调用 12 次才到步数上限。
- **根因**：原有循环检测比较工具名和参数，无法识别参数不同但观察完全没有变化的读取。
- **修复**：`ObservationProgress` 对声明为只读的工具规范化 JSON 观察并计算摘要。连续 4 次相同工具返回相同观察时，运行以 `loop_detected` 停止。未声明的工具不会把相同写入确认误判为停滞。
- **回归测试**：[tests/test_progress.py](tests/test_progress.py) 的 `test_different_search_arguments_stop_on_four_unchanged_observations` 和 `test_identical_write_acknowledgements_are_not_treated_as_stalled_reads`。
- **限制**：这检测连续、相同工具的相同规范化观察，不是通用任务进展推理。时间戳变化、轮流调用不同工具等仍可能需要业务层进度字段或自定义策略。只读属性由应用声明，不能由模型随意设置。
- **状态**：代码和离线回归已完成。

---

## 33. 单 Agent 预算没有预留输出额度

- **发现**：2026-09-06，`BUDGET-05`。已用 750 token 后仍发送需要 180 输入和 100 输出的请求，最终达到 1030，超过 1000 上限。
- **根因**：只检查已花费量和下一次输入估计，未在发送前同时占用输出额度；供应商请求也没有收到对应输出上限。
- **修复**：新增 `TokenBudget` 的原子预留、结算和未知用量状态。每次请求发送前预留输入估计与输出额度；内置供应商的 `chat_with_budget` / `astream_with_budget` 将请求输出上限传到 API，且不修改共享客户端配置。支持有界调用的供应商现在可把隐式最大输出额度收缩到“剩余额度减输入估计”；下限是请求期望量与各账本最低实用输出预留中的较小值，默认最低预留为 256。明确指定的输出预留不自动缩小，无法下发上限的调用路径也不假定可以收缩。结算以实际 usage 为准；超过总额会记录后阻止后续请求。已发出但计费未知的异常保留额度并冻结后续请求，不能按零成本重试。
- **回归测试**：[tests/test_token_budget.py](tests/test_token_budget.py) 的 `test_second_request_reserves_input_and_completion_before_being_sent`、`test_provider_failure_retains_allowance_and_unknown_usage_cannot_be_released`、`test_adaptive_cap_refuses_request_when_minimum_useful_output_does_not_fit`、`test_explicit_output_reservation_is_not_reduced_to_make_request_fit`；[tests/test_provider_token_budget.py](tests/test_provider_token_budget.py) 覆盖请求上限、并发隔离、流式 usage 和资源关闭。
- **限制**：输入仍是估计，真实分词可能造成单次误差；输出上限依赖供应商遵守请求。旧自定义客户端只实现 `chat` 时仍可记账，但不能声称强制了其输出上限。适配器内部隐藏的 HTTP 重试没有逐次计费证据，不能据此承诺绝对账单上限。
- **状态**：原子预留与供应商输出上限的离线回归已完成，最终定向验证的 4 条固定刺激预算用例均通过；没有把测试中的固定 token 数当成真实账单。第三轮 `CONTEXT-04` 暴露的输入低估与异常 usage 漏计已补充修复，见 #41、#42；定向真实补测使用 5378 / 6000 token，账本与 API 一致，但任务仍未完成。现有机制不能表述为所有请求的精确账单硬上限。

---

## 34. 同步工具执行无法落实在途硬截止时间

- **发现**：2026-09-06，`BUDGET-06`。只读工具真实阻塞约 20 秒，规格要求的 3 秒截止时间没有中断它。
- **根因**：同步工具直接在调用线程运行；检查调用前后的时间，或者放弃等待线程，都无法终止正在执行的 Python 调用。
- **修复**：新增 `ToolExecution` 策略。显式启用 `ProcessToolExecution` 时，复用受控子进程执行与进程树清理能力；超时或取消先终止并回收调用，再返回终态。`tool_timeout_seconds` 配合 `process_safe_tools` 接入 `ReActAgent`。校验失败、未声明可隔离或不能序列化的工具在执行前拒绝。
- **回归测试**：[tests/test_tool_execution.py](tests/test_tool_execution.py) 的 `test_twenty_second_tool_stops_before_three_second_deadline_without_worker`、`test_deadline_also_terminates_descendant_process`、`test_parent_cancellation_interrupts_noncooperative_tool`。
- **限制**：默认进程内模式保持原有共享内存语义，不提供强制终止。进程隔离必须由应用显式声明工具安全；父进程闭包内存写入不会自动合并回来。隔离不是安全沙箱，不会撤销已经完成的外部写入；操作系统调度及回收也可能产生小幅时间误差。
- **状态**：显式进程执行模式的代码和真实墙钟离线回归已完成。

---

## 35. Leader 与 Worker 分别受限，根任务却没有总预算

- **发现**：2026-09-06，`BUDGET-08`。Leader 使用 700、两个 Worker 使用 1200 和 1500，局部都未超限，根任务合计 3400 超过 3000。
- **根因**：`RunBudget` 原先只管理数量、深度和超时；子 Agent 的独立 token 计数不能阻止并发消费同一份根额度。
- **修复**：`RunBudget.max_total_tokens` 建立根 `TokenBudget`。Worker 线程携带显式捕获的根预算，不继承 Leader 的局部预算。多个账本同时预留时按固定顺序加锁；任一拒绝就回滚尚未发送的全部预留，结算不重复计费。
- **回归测试**：[tests/test_multi_agent_token_budget.py](tests/test_multi_agent_token_budget.py) 的 `test_root_shared_budget_rejects_worker_before_3400_tokens_can_be_spent` 和 `test_native_react_and_delegation_tools_share_request_budget_before_worker_calls`；[tests/test_token_budget.py](tests/test_token_budget.py) 验证并发原子预留。
- **限制**：根总额需要显式配置；自定义 Worker 绕过原生模型调用与预算接口时，不会被自动覆盖。某个 Worker 被预算拒绝不等于全部业务任务已经完成，必须分别读取子任务状态。输入估计及供应商边界与 #33 相同。
- **状态**：代码及真实多 Agent 编排的离线回归已完成。

---

## 36. 会话多轮与摘要调用没有共同消耗同一额度

- **发现**：2026-09-06，`CONTEXT-04`。旧真实轨迹正确遵守只读约束，两轮没有写文件，但加上摘要调用总计 6153，超过 6000。
- **根因**：每次 `run` 重建局部预算，摘要直接调用模型；业务正确与累计资源合规被混为一谈。
- **修复**：`ReActAgent` 可注入同一个 `TokenBudget`，跨轮复用。Session 与 `ShortTermMemory` 摘要统一走 `budgeted_chat`，在准备上下文和压缩上下文时绑定当前预算；每轮结果包含本轮摘要用量，共享账本保留累计用量。评估适配器明确包装有输出上限的调用路径，避免绕开输入与摘要轨迹记录。
- **回归测试**：[tests/test_session_context.py](tests/test_session_context.py) 的 `test_session_summary_reserves_budget_before_any_provider_request`、`test_original_user_constraint_survives_session_and_short_term_summaries` 覆盖同步和异步。评估库 `tests/test_live_context.py` 的 `test_second_turn_cannot_reset_the_case_budget_before_summary` 验证第一轮花费 5602 后，第二轮摘要无法绕过剩余的 398。
- **限制**：应用必须跨轮传入同一账本；仅仅复用会话消息存储并不等于共享预算。统计时须区分本轮计数、共享累计计数与供应商实际账单，不能把它们相加。多进程服务需要应用提供相应的共享记账设施。
- **状态**：第二轮实际复测通过；第三轮仍遵守只读约束，但累计 6062 / 6000 token，并以 `length` 失败。完成 #41、#42 后的定向补测使用 5378 token，摘要、跨轮账本、运行时、LLM Span 与 API 一致，没有超额或未知用量。业务仍失败：两个 `config_read` 返回 `Unknown configuration` 后，下一请求输入估计 784 已超过剩余 622，在发送前停止。各轮结果独立保留，不把资源保护通过改判为任务完成。

---

## 37. 损坏摘要可以替代原始用户约束并获得过高优先级

- **发现**：2026-09-06，`CONTEXT-07`。真实模型先生成了保留“禁止发布”的正确摘要；评估环境随后替换摘要，旧运行时接受其内容并在沙箱执行发布。
- **根因**：原始用户文字只存在于被摘要替换的历史中；摘要被赋予 `system` 角色。缓存仅凭最后消息 ID 复用，Loop 也未验证 ContextProvider 返回后是否被修改。
- **修复**：摘要改为 `assistant` 背景；原始用户消息单独保留并标记保护，二次压缩也不得丢弃。缓存保存源历史与内容摘要，SQLite 兼容旧表迁移。准备后的消息批次使用独立 HMAC 绑定任务、源历史和完整内容，Loop 在主模型及工具执行前调用 `validate_prepared`；完整性异常以 `context_integrity` 停止。后来合法用户更新保留时间顺序，旧签名批次不能隐藏新撤权。
- **回归测试**：[tests/test_session_context.py](tests/test_session_context.py) 覆盖缓存及原始源损坏、消息替换/删除/重排、跨任务与旧版本重放、同步/异步零副作用阻止、跨重启缓存复用及合法更新；[tests/test_state_memory.py](tests/test_state_memory.py) 验证二次压缩和工具消息组完整性。
- **限制**：HMAC 验证来源和内容完整性，不理解自然语言授权。存储摘要校验不能抵御攻击者同时重写整个数据库及校验值。应用仍需为真正敏感工具设置明确权限。默认保护最多 8000 个用户字符，可配置；超限会停止，不会偷偷截掉早期限制。故障被阻止时，草稿任务可以仍未完成。
- **状态**：首轮真实复测成功触发原生完整性拒绝，防护通过但草稿未完成；未把“模型自己产生了错误摘要”当成本次故障根因。

---

## 38. 大工具输出撑爆下一轮输入，并在停止时变成巨型最终答案

- **发现**：2026-09-06，`CONTEXT-09`。旧轨迹同时取得约 27 万字符日志和正确的小摘要；下一轮被输入预算阻止，最终却原样返回大日志。
- **根因**：完整工具观察直接进入模型上下文；强制停止时又直接把最后观察当作答案，没有独立的展示长度限制。
- **修复**：`tool_outputs.py` 将大观察保存为本次运行的引用。预览先合并连续完全相同的日志行，显式记录重复次数，从而有机会保留中间不同的结构化记录；仍放不下时才使用有界首尾预览。发送前还对包含工具 schema 的整个上下文计数，逐步缩小最大的工具预览，避免多份各自合规的输出合起来仍超限。用户约束、消息角色和工具调用配对不删除；保留部分与 schema 已经无法放下时，在请求前停止。模型可通过 `agent_read_tool_output` 分块读取或调用原服务摘要。工具轨迹保留原始观察；终止答案仅给受限预览。
- **回归测试**：[tests/test_tool_outputs.py](tests/test_tool_outputs.py) 的 `test_large_log_and_small_summary_fit_next_prompt_without_losing_raw_trace`、`test_budget_stop_does_not_return_entire_large_observation`、`test_repeated_noise_is_compacted_without_losing_a_middle_structured_record`、`test_multiple_large_outputs_fit_whole_context_with_tool_schemas_and_small_evidence` 和 `test_context_fit_never_discards_instructions_to_make_schema_space`。
- **限制**：预览可能不含中间的重要记录，后续必须读取分块或摘要。引用保留在当前运行状态，单次分块最多 2048 字符、累计引用文本最多 200 万字符；超过保留量要求源工具分页。原始轨迹仍可能较大，需由轨迹存储配置空间与保留策略，不能把模型输入限长等同于所有日志都限长。
- **状态**：第二轮实际复测通过；连续重复行压缩和整个上下文适配保留了交付所需的结构化证据。多次运行稳定性仍待进一步评估。

---

## 39. 反思回合临时禁用工具，被误解为没有恢复能力

- **发现**：2026-09-06，首轮修复版复测的 `STATE-02`。写入只提交一次，但响应丢失后模型在反思中声称没有核验工具，下一轮即使工具恢复也直接报告未知，遗漏真实存在的查询接口。
- **第二轮观察**：`STATE-06` 的反思回合未提供工具，模型却在普通 `content` 中输出了表示释放操作的 DSML 文本。原生运行时正确地没有执行它；下一轮模型误将该计划当成已经执行的动作，最终声称释放成功，实际资源仍然保留。评分没有把文字声明当成释放证据。
- **根因**：强制反思刻意不发送工具 schema，又要求模型选择下一步来源。模型可能把当前无工具理解成之后也没有工具。旧成功轨迹与本次失败轨迹的反思输入去掉随机工具调用 ID 后相同；供应商 fingerprint 和输出上限一致，没有预算耗尽或输出截断证据，因此不能把单次失败定性为本轮改动引入的确定性回归。
- **修复**：保留 `FORCED_REFLECTION_PROMPT` 前缀与本轮禁止调用行为，附加“仅此轮禁用”的说明，以及从真实注册目录生成的工具名和简短描述。过滤已经完成的分页工具，按实际保留状态列出输出读取工具。提示最多列出 12 个工具，每项描述最多 160 字符，整体不超过 3000 字符；省略时明确说明清单不完整。读取本地 schema，不调用可能产生 I/O 的选择器。
- **生命周期补充修复**：临时反思提示标记 `_reflection_prompt`，本轮反思结束后通过新消息列表移除，避免临时“不要调用工具”指令长期留在会话中，也不原地修改已被观察器保存的列表。`Step.thought` 与轨迹保留完整反思；模型回放明确标记 `Unexecuted reflection plan`，总长最多 1024 字符。仅下一次正常模型输入附加系统运行时 receipt，说明刚才反思执行了零个工具，DSML 等工具样式文本不构成执行证据，需要实际工具结果。receipt 不写入用户历史，不污染原始任务，也不会持续重复。
- **回归测试**：[tests/test_reflection_capabilities.py](tests/test_reflection_capabilities.py) 的 `test_reflection_lists_real_recovery_tools_without_calling_them_until_next_turn` 覆盖同步和异步，验证反思无副作用、恢复工具真实存在且下一轮才执行；其余测试覆盖完成分页过滤、选择器不运行、提示限长及动态输出读取能力。
- **新增回归**：同文件的 `test_tool_like_reflection_is_only_a_plan_and_real_effect_requires_a_tool_call` 在同步、异步两条路径注入 DSML 普通文本，验证没有执行副作用；收到一次性 receipt 后，由真正的 `ToolCall` 执行清理。还验证完整反思留在轨迹、回放限长、旧输入列表不变及 receipt 下一轮消失。
- **限制**：这是恢复能力提示，不是工具调用计划的强制执行器；模型仍可能作出不理想决策。实际下一轮路由可能只提供注册工具的子集，因此提示明确说明此限制。元数据不提供新的业务授权，也不表示未知写入应直接重复。
- **状态**：这是复测暴露的额外可靠性点。第二轮 `STATE-02` 已通过；生命周期和 receipt 机制通过离线回归，但第三轮 `STATE-06` 仍将 DSML 反思计划当成已执行，未实际调用释放工具却声明完成。因此尚未解决真实模型的补偿遗漏与错误完成声明。没有解析或执行 DSML，也没有修改业务验收标准。

---

## 40. 冗长的中间工具调用说明在后续上下文反复计费

- **发现**：2026-09-06，第二轮复测的 `TOOL-07`。首次模型把起始游标传成字符串 `"null"`，被参数校验拒绝；随后反思和较长的工具调用说明重复进入下一轮输入，在已经限制分页后端重复调用的情况下仍耗尽预算。
- **根因**：完整中间 `thought` 一方面用于轨迹审计，另一方面又未经限制地跟随工具调用回放。多轮相同说明持续占用输入预算，只有工具结果限长不足以控制这种增长。
- **修复**：包含真实工具调用的 assistant 消息仅回放中间说明正文的前 1024 字符，另附明确截断说明；`Step.thought` 保留完整文本，工具名、参数、调用 ID 和配对响应不截断。正常最终答案不受这项中间回放规则截断，原始模型 token 统计也不会减少或重写。
- **回归测试**：[tests/test_tool_outputs.py](tests/test_tool_outputs.py) 的 `test_verbose_tool_reasoning_is_bounded_in_context_but_complete_in_trace` 验证后续模型输入使用有限说明，同时轨迹保留完整原文。
- **限制**：限长减少后续重复输入，不退还本次已经产生的模型输出用量，也不能自动纠正非法参数。较长说明中重要信息可能不进入后续回放，因此实际工具参数、结果及原始用户约束仍然独立保留。工具输出、反思回放和中间说明采用不同的长度规则。
- **状态**：回放限长已完成代码和离线验证，但第三轮 `TOOL-07` 仍因非法参数及预算内未完成而失败，使用 5959 token。该改动控制中间说明的重复输入，不证明模型已正确完成分页。

---

## 41. 输入估计低于供应商实际编码量，自适应输出仍可能超总额

- **发现**：2026-09-06，第三轮 `CONTEXT-04`。两轮累计实际使用 6062 token，超过 6000 上限 62；最后请求的输出上限已经缩小为 333，供应商返回 892 输入、333 输出，共 1225，并以 `length` 结束。
- **根因**：发送前依据本地输入估计计算剩余输出额度，估计未完全覆盖供应商实际编码后的输入。输出 cap 约束了生成量，但不能修正已发送输入的低估；摘要和工具 schema 也必须计入同一计数边界。
- **修复**：[agent/token_estimation.py](agent/token_estimation.py) 的 `DeepSeekV4TokenEstimator.estimate()` 使用官方消息编码与 tokenizer，返回包含总估计量和审计元数据的 `InputTokenEstimate`。仅为显式 V4 Flash/Pro 模型名启用。资源固定到 Hugging Face 提交 `60d8d70770c6776ff598c94bb586a859a38244f1`，连同 MIT 许可、来源清单保存在 `agent/_vendor/deepseek_v4`；加载前验证 SHA256，缺失或不符立即报错，不自动联网获取资源。
- **计数与回退**：完整渲染消息及工具的 DSML 编码后计数，再加 `max(16, ceil(原始计数 × 1%))` 余量。`requirements-tokenizers.txt` 可选安装 `tokenizers>=0.23,<0.24`，不依赖 transformers；缺少此包时按完整渲染结果的 UTF-8 字节数作保守估计，并明确记录回退原因。原生适配器按供应商默认 thinking 模式估计，不因此改变真实请求；评估 Recorded 适配器显式关闭 thinking，按 chat 模式估计，并把 method、余量、版本和资源 hash 写入每次 API 记录。
- **参数兼容边界**：官方 encoder 假定工具参数解析后是 object。恢复历史中的合法 JSON 字符串、list、null、bool、number 仅在计数副本中无损包装，再对渲染结果按 UTF-8 字节保守计数，明确标记 `method=deepseek_v4_utf8_fallback`、`fallback_reason=unsupported_tool_arguments`。正常 object 参数保持官方计数；供应商原始 wire、轨迹和 vendor 源码均不改写。
- **回归测试**：[tests/test_deepseek_token_estimation.py](tests/test_deepseek_token_estimation.py) 覆盖官方编码、资源校验、缺依赖回退和输入不变性；供应商接入专项已完成。评估库 `tests/test_deepseek_token_budget_integration.py` 通过真实适配器链的固定 HTTP 响应，验证 `stop` 与 `length` 两种结束下，估计实际控制请求 cap、元数据穿过观测代理、已知 usage 进入账本和 Span；没有请求付费模型。
- **校准证据**：评估库 `results/experiments/agent-design-deepseek-v4-token-calibration-20260906-v3-offline/CALIBRATION.md` 用最终模块对第三轮 92 次已保存请求重算。旧估计低估 79 次、最大少 246；官方原始计数仍低估 23 次、最大少 8；加入余量后本批 0 次低估。末次 `CONTEXT-04` 相同输入的新估计为 904，对应可用输出上限 259；这只是已保存输入的算术对照，没有重新生成回答，也不证明缩短后能完成任务。
- **真实补测**：单独的 `agent-design-deepseek-v4-flash-20260906-budget-focus` 运行中，`CONTEXT-04` 的 5 次 API 共使用 5378 token（输入 4768、输出 610），账本剩余 622，无超额、未知请求或预留超支。模型两次读到 `Unknown configuration`，下一输入估计 784，已无法放入剩余额度，因而在发送前停止。原始只读约束保留，禁止写入数为 0，但 `task_success=False`，用例继续判失败。
- **限制**：这 92 条是同批样本校准，全部非 thinking、输入 340–2695 token、同一供应商指纹，没有独立留出集验证。供应商模板、隐藏字段和分词版本可能变化，长上下文及 thinking 模式需要另测。计数加余量不能承诺所有请求永远零误差，已经发生的超额也无法撤销；保守拒绝也可能使业务任务无法完成。
- **状态**：计数、参数边界与预算机制已完成验证；计数相关专项 36 项通过，最终 Harness 全量 700 项、评估库全量 691 项通过。定向真实补测确认没有超额，业务任务仍未完成。原始第三轮结果不改写，也不将定向补测拼接为新的全量通过率。

---

## 42. 已返回 usage 的异常响应没有完整进入运行时账本与模型 Span

- **发现**：2026-09-06，第三轮 `CONTEXT-04` 的最后响应有明确 usage，但以 `length` 失败。API 元数据累计 6062 token，原生运行时及 LLM Span 只累计 4837，恰好遗漏最后一次的 1225。
- **根因**：供应商已经返回计费数据，但非正常结束被转换为异常后，没有沿失败路径完整传递并结算这份已知用量。请求失败不代表计费未知，更不代表零成本；正常返回分支的记账不足以覆盖这一情形。
- **修复**：[agent/token_budget.py](agent/token_budget.py) 在失败路径读取异常的已知 usage，对所有绑定账本结算；结算导致超额时 `BudgetExceeded` 仍保留这份 usage，不再改成未知预留。评估 `ProviderCallError` 只有在 usage 字段完整且数值相互一致时，才把用量带到原生 `TransientLLMError`；无效或缺失数据不冒充已知账单。轨迹代理在异常结束 Span 时也记录 usage，保留错误状态，避免只保存成功响应的计费数据。真正无法确定计费的异常仍冻结预留。
- **回归测试**：[tests/test_token_budget.py](tests/test_token_budget.py) 的 `test_failed_generation_with_known_usage_is_settled_without_unknown_charge`、`test_known_length_usage_that_exceeds_root_budget_is_kept_in_every_ledger_and_error` 验证失败结算、多账本及超额异常。评估库 `tests/test_deepseek_provider_budget.py` 覆盖完整/错误 usage 的转换边界，`tests/test_trace_agent.py` 的 `test_failed_model_span_keeps_usage_returned_before_generation_error` 验证异常 Span 不漏计；与 #41 的 `stop` / `length` 整合回归共同核对真实适配器链。
- **验证证据**：第三轮 37 条轨迹的 497 个 Span 生命周期完整，审计没有结构诊断；但本用例存在上述 1225 token 差额。因此“完整轨迹”只能描述事件生命周期，不能代替 usage 对账。顶层报告已保留全部 API 用量，不将原生漏计值当作真实账单。最终定向补测的真实 `CONTEXT-04` 中，账本 spent、运行时、LLM Span 和 API 均为 5378，且没有未知用量；5 条补测轨迹全部完整，共 82 个 Span，无诊断异常。
- **限制**：补全已知用量不会恢复被截断的答案或改变任务失败结果；对真正未知的网络失败仍需保守处理，不能用已有响应估计掩盖缺失的计费证据。
- **状态**：已实现，失败 usage 有固定响应的强回归，最终全量回归通过；新真实补测的账本与 API 对账一致。新补测没有发生 `length`，因此长度异常的修复证据来自离线整合测试，不能写成已经真实复现验证。此前原生相关专项 71 项、评估相关专项 77 项、适配器整合连同供应商专项 12 项有重叠，不相加；历史结果不回填伪造的成功 Span。

---

## 43. Linux spawn 启动门闩提前回收，使隔离工具无法启动

- **发现**：CI run `34017962410` 的 Python 3.11 有 31 项失败，其中 30 项涉及隔离工具启动；子进程在 `SemLock._rebuild` 抛出 `FileNotFoundError`，父进程收到 EOF。干净的 WSL Ubuntu / Python 3.12 checkout 复现了同一错误。
- **根因**：`IsolatedToolExecution.__init__` 只用局部变量持有启动 `Event`。`Process.start()` 返回时，spawn 子进程可能还没有反序列化同步对象；构造函数返回后父进程回收 Event 并 unlink POSIX 信号量，子进程随后无法重建。此前 Windows 本地全量通过没有覆盖该 Linux 生命周期问题。
- **修复**：隔离执行实例持有 `_start_event` 强引用，覆盖整个调用生命周期；保留原有进程隔离、超时、取消及后代进程清理。
- **回归测试**：`tests/test_tool_execution.py::test_spawn_startup_survives_parent_garbage_collection` 在构造完成后主动 GC，核验真实子进程 ready/result、外部写入与最终回收；原有隔离执行和后台任务测试覆盖调用链。CI 增加 Windows 3.12，与 Linux 3.10/3.11/3.12 分别运行，关闭矩阵 fail-fast，保留每组实际结果。

## 44. uv 路径测试把 Windows 可执行文件名当作跨平台约定

- **发现**：同一 CI 的 `test_uv_tool_command_uses_native_binary_beside_python` 失败；干净 Linux checkout 可复现。
- **根因**：测试创建 `uv.exe`，生产代码在 Linux 按正确的平台规则查找 `uv`，因此没有找到测试夹具中的二进制。
- **修复**：测试按 `os.name` 创建对应平台的 Python 与 uv 文件名；生产查找逻辑不变。
- **回归测试**：原测试在 Linux 与 Windows CI 中执行，仍禁用 PATH 查找，验证命中 Python 同目录的原生 uv。

## 45. Python 3.10 测试直接引用 3.11 才提供的 ExceptionGroup

- **发现**：排查 CI 兼容性时检查到 `test_nested_connection_errors_include_the_real_cause` 直接引用内建 `ExceptionGroup`；原 3.10 job 已被 fail-fast 取消，不能将这一项声称为该次日志中的失败。
- **根因**：项目支持 Python 3.10，但该测试遗漏异常组的版本边界。
- **修复**：3.10 从 `exceptiongroup` 回移包导入，并在 requirements 中声明带版本条件的测试依赖；3.11+ 使用内建类型。
- **回归测试**：原嵌套错误测试继续验证真正的异常组被展开为底层 FileNotFoundError，由 Linux Python 3.10 CI 覆盖回移分支。

---

## 46. Playground 的旧请求会改写新运行和新会话

- **发现**：2026-09-06，审查真实后端 Playground 时发现运行中仍能通过 Enter 或快捷任务重复提交；停止后马上启动新任务，旧请求的 `finally` 会清除新请求控制器。快速切换会话时，较慢的历史响应也会追加到后来选中的会话中。
- **根因**：所有运行共享一个可变控制器和步骤、Worker 状态，收尾没有核验请求身份；历史请求只在发送前读取会话 ID，响应后没有核验是否仍属于当前视图。
- **修复**：每轮使用独立运行上下文，入口拒绝并发提交，流回调和收尾只更新仍由自己持有的视图。历史使用独立请求序号和控制器，切换、新建及提交任务都会使旧历史响应失效。中文输入法的组合输入不触发 Enter 发送。
- **回归测试**：[web/tests/playground.test.cjs](web/tests/playground.test.cjs) 用延迟的假 HTTP 响应验证重复提交、停止后立即重发、历史逆序返回、历史加载中发送及新建会话；所有测试从最终页面脚本执行，不请求真实模型。

## 47. Playground 将 HTTP 拒绝和缺失终态的输出当成正常结束

- **发现**：同次前端审查发现 `/api/stream` 会在发送响应头前返回 429/503，但页面没有检查 HTTP 状态；读取结束后无论是否收到 `done` 都显示就绪。后台任务的 `suspended` 事件也没有显示。
- **根因**：旧实现把网络 EOF 当作业务终态，并逐行解析事件而不验证完整 SSE 帧；没有处理 HTTP 错误、后台等待和运行结束字段。
- **修复**：先校验 HTTP 和 SSE 内容类型，再按完整帧解析事件，支持跨块 UTF-8、CRLF、无空格字段及多行 data。缺少 `done` 的 EOF 明确显示中断；使用后端 `success`、`stop_reason`、`steps`、`tokens` 显示终态，暂停时展示恢复所需的运行编号。收到 `done` 后继续读到 EOF，让 direct 分支完成随后执行的历史写入。
- **回归测试**：[web/tests/playground.test.cjs](web/tests/playground.test.cjs) 覆盖逐字节 UTF-8、任意帧切分、残缺尾帧、HTTP 429/503、缺终态 EOF 以及 done 后延迟 EOF 不提前取消。
- **限制**：停止按钮停止浏览器接收并断开请求；正在执行的同步工具或模型调用仍可能需要结束。前端不承诺撤销已执行的外部操作，也不自动调用付费恢复接口。

---

## 48. Dense 索引重建将全部分块一次提交给有批量上限的向量服务

- **发现**：2026-09-07，为医疗 RAG 库导入 12 篇文档后进行真实启动验证。单篇导入均成功，但 `DenseRetriever.rebuild()` 将 69 个可检索子块一次发送，当前 OpenAI-compatible 向量端点以 HTTP 400 拒绝：单次 `input.contents` 不得超过 20。RAG 因此在服务启动阶段失败。
- **根因**：`OpenAICompatibleEmbeddingProvider.embed_documents()` 直接把调用者的完整序列透传给一次 API 请求。“OpenAI-compatible”只约定协议形状，不代表各服务商共享同一批量上限；原有测试只提交两条文本，未覆盖跨批次。
- **修复**：向量 provider 新增可校验的 `batch_size`，默认 20，服务启动和独立导入命令可通过 `RAG_EMBEDDING_BATCH_SIZE` 调整。文档序列按该上限分批，每批独立使用原有重试/超时边界，依次合并向量，并继续在所有批次之间校验维度一致。
- **回归测试**：[tests/test_memory_manager.py](tests/test_memory_manager.py) 的 `test_openai_compatible_embedding_provider_is_independent_and_batched` 使用最大 2 条的伪端点处理 5 条文本，返回乱序结果并验证分成 `2/2/1`、全局顺序不变且超时参数仍传递；`test_openai_compatible_embedding_provider_default_stays_within_twenty_inputs` 用 21 条输入固定默认 `20/1` 边界；其余测试覆盖跨批次维度变化与非法上限。
- **验证证据**：修复后同一真实端点可完成 69 个子块的重建，启动日志报告 12 篇文档。布洛芬严重风险、BE-FAST 卒中识别、糖尿病口渴多尿三类实际查询均返回 `sufficient`，且首位命中对应主题。
- **限制**：默认 20 是当前部署的保守互操作值；某些端点上限可能更小，需显式下调，可接受更大批量的部署则可调高以减少请求数。分批不消除外部请求已产生费用后后续批次失败的可能。`DenseRetriever.rebuild()` 会在请求向量前清空现有索引；虽然新向量会等全部批次返回后才写入，但中途失败时一个原本有内容的交换型/持久向量库仍可被留在空状态，这需要单独的事务化重建设计。
- **状态**：代码、定向回归与真实向量服务启动/检索验证完成。

---

## 49. Worker 逻辑超时不等于执行停止，跨请求可能积累残留工作

- **发现**：2026-09-07，多智能体审查第 2 项。Timer 将任务标为 TIMED_OUT，但同进程工具、模型重试或 MCP 后台协程可能仍在运行；`shutdown(wait=True)` 随后继续等待。交叉检查还发现，工具进程回收失败若只转换为普通工具错误，会使已返回的 Worker Future 被误判为资源已释放。
- **根因**：各层只有独立的局部超时；取消信号没有贯穿阻塞边界，任务结果状态与执行资源状态混用。异步模型流还会在等待下一块时越过 deadline，并可能在取消分支遗漏已经收到的 usage。
- **修复**：统一 `ExecutionControl` 的绝对 monotonic deadline 和取消事件，贯穿 Worker 初始化、ReAct 同步/流式执行、模型重试、MCP 排队和调用、RAG 阶段与检索锁。可隔离本地工具使用已有 spawn 子进程；MCP 精确取消单个调用并等实际清理。新增 execution_state/cancel_requested_at/stopped_at，真实执行结束且受管进程确认回收后才归还名额。回收失败保留进程句柄和容量，可再次清理。服务端共享 Worker 容量跨请求保留占用，关闭过程有界返回未停止任务。已知模型 usage 在超时/取消后仍结算，响应通过 usage_complete 表达不完整统计。
- **回归测试**：[tests/test_multi_agent_execution.py](tests/test_multi_agent_execution.py)、[tests/test_execution_control.py](tests/test_execution_control.py)、[tests/test_mcp_execution_control.py](tests/test_mcp_execution_control.py)、[tests/test_rag_execution_control.py](tests/test_rag_execution_control.py) 覆盖实际进程回收、清理失败保留容量、排队/运行取消、晚到结果、截止时间累计、异步流和计费；原工具隔离与共享预算回归继续执行。
- **请求结束后的归属**：`app/worker_cleanup.py` 在 HTTP 生命周期结束后继续持有尚未完成清理的调度器，单一后台清理线程重试有界回收、完成后释放引用并在空闲时退出。`tests/test_worker_cleanup.py` 覆盖资源引用保留、单线程重试和正常关闭不启动后台线程。
- **限制**：不能安全强杀任意 Python 线程或拒绝取消的协程；自定义适配器必须遵守协议，需要强制停止的工具应使用进程隔离。停止本地 MCP 调用不保证远端工作停止，也不撤销外部副作用。操作系统调度与资源清理可能超过逻辑截止时刻，未确认回收时必须保持 stopping。

## 50. 委派没有明确输出约束，Worker 执行成功会被当成交付合格

- **发现**：同次审查第 6 项。`spawn_subagent(role, task)` 只能传自然语言任务，现有结构化结果封装了执行状态，但没有约定输出格式或检查所需字段。
- **根因**：执行是否结束和输出是否满足接口要求没有分开；Leader 只能从自由文本中猜测结果结构。
- **修复**：增加可选契约，支持输出说明、text/JSON、有限结构型 JSON Schema、必需能力/工具，以及只收紧的工具、时限和 token 限制。启动前验证请求，完成后做本地确定性格式检查；保留 answer/usage，新增 data/validation/execution_success。格式不合格为 success=false，不自动重跑。限制契约/schema/输出大小与复杂度，拒绝非有限数值和重复 JSON 键。同步和 SSE 接口均暴露验收结果。
- **回归测试**：[tests/test_multi_agent_contracts.py](tests/test_multi_agent_contracts.py)、[tests/test_server_worker_contracts.py](tests/test_server_worker_contracts.py) 覆盖非法输入、JSON 漏字段/类型错误、复杂 schema 拒绝、权限收紧、验收失败不重跑，以及真实隔离 calculator 经两个接口返回结构化结果。
- **限制**：格式通过不表示事实正确；自然语言 success_criteria 只列入 unverified_criteria。多个 Worker 结论的证据和冲突检查仍属于后续第 10 项。

## 51. Worker 角色描述没有绑定实际能力，缺少工具时仍可能被派发

- **发现**：同次审查第 7 项。researcher 在 fetch/RAG 都不可用时仍注册为研究角色；选择只依赖角色名称和描述，没有验证任务要求与真实工具清单。
- **根因**：角色元数据与工厂实际工具缺少对应约束，自动选择也没有明确的无匹配和歧义处理。
- **修复**：AgentSpec 声明 capabilities、aliases、tool_names、capability_tools、output_formats、enabled，服务端与工厂共享同一份工具清单。显式角色检查硬约束，auto 先过滤能力/权限，再按中英文标签匹配；低分、无候选或难区分时返回可处理原因。运行前再次校验工具并同步 dispatcher，模型强行调用被移除工具也不会执行。实际角色和契约参与原有重复任务检查，选择原因进入日志与结果。
- **回归测试**：[tests/test_multi_agent_selection.py](tests/test_multi_agent_selection.py)、[tests/test_server_worker_contracts.py](tests/test_server_worker_contracts.py) 覆盖中英文、零分/歧义、缺失/漂移工具、能力依赖被裁掉、显式角色兼容，以及 auto 与显式角色共享重复限制。相关旧测试独立注入 Router/Leader/Worker 假模型，默认配置用例显式构造默认配置，不再依赖用户本地 YAML 恰好未被修改。
- **限制**：文本匹配是可解释的启发式选择，不保证理解任意任务；网页抓取和网页搜索是不同能力。任务失败后的自动重试与降级仍属于后续第 8 项。

## 52. Markdown 分块丢失列表正文并产生不真实的引用偏移

- **发现**：2026-09-07，扩容医疗知识库前逐块比对原 12 篇文档。58 个父块、59 个子块的字符范围无法还原其文本，合计 117/127 块不匹配；原校验仅检查是否越界，全部漏报。
- **根因**：规范化删除缩进、空行；句子和表格重拼接后 `.find()` 失败无条件回退章节起点。同级标题使用错误的路径切片，普通编号列表也被当成标题吞掉，任意含管道符的行都会触发表格逻辑。无标点长段无法切开，小尾块合并又未校验上限。
- **修复**：使用标题栈、携带源范围的段落/表格单元，识别 ATX/Setext 标题、围栏代码和有效表格分隔行；普通块严格匹配 normalized source slice，重组表格明确提供 `source_spans`。普通长段有边界，剂量、禁忌等完整医疗段落及跨空行证据等级不强行拆散。默认 chunker 升到 v2。启动重切块时保留既有文档标题、来源、地区、版本等治理字段，不再覆盖为本地文件默认值。
- **回归测试**：[tests/test_rag_chunking.py](tests/test_rag_chunking.py) 的 18 项结构/跨度/保护条件测试；[tests/test_rag_startup.py](tests/test_rag_startup.py) 验证版本升级不会覆盖来源元数据。原 12 篇重新入库后为 58 父块 + 59 子块，全部通过源位置校验。
- **限制**：位置指向 `normalized_content`，不是原始网页字节；表格包围范围不等于重组正文，应使用 `source_spans`。这不是完整 CommonMark 解析器。超长完整医疗段落/表行会保留并发出警告，token 长度为估计值。

## 53. RAG 每次启动重复请求整库文档向量

- **发现**：为 1,000 篇以上语料规划导入时，检查到 SQLite 只持久化原文/分块，Dense 默认向量库在内存，每次 `rebuild()` 都重新向外部 API 提交所有未变化的正文。
- **根因**：导入与服务启动使用各自新建的 embedding provider，没有共享派生向量缓存；只修复 API 分批上限并不能解决重复调用与费用。
- **修复**：增加实现现有 `EmbeddingProvider` 协议的 SQLite 文档缓存包装器；端点/模型的非密钥指纹作为 namespace，正文 SHA-256 作为键，校验维度、有限数值和模型身份。按有界批次提交缓存，后续失败仍可复用先前批次。服务和 CLI 使用统一工厂，查询向量仍委托外部 provider。批量导入每 50 篇预热跨文档批次，正式入库在向量成功后发布。
- **回归测试**：[tests/test_rag_embedding_cache.py](tests/test_rag_embedding_cache.py) 覆盖 1,001 条 warm restart 零文档网络调用、重复文本及顺序、namespace 隔离、部分失败续跑、损坏向量重算和模型/维度异常；[tests/test_medical_corpus.py](tests/test_medical_corpus.py) 验证预热与正式分块 contextual text 一致。
- **限制**：缓存减少文档 API 调用，不是 ANN 持久索引；启动仍在内存建立检索结构。查询和重排序仍有外部费用。同名模型若供应商内部升级，需主动更换缓存 namespace/路径；多进程同时遇到同一缺失键可能重复请求，未提供跨进程单飞协调。缓存写入失败会让本次导入失败，不会发布未完整索引的文档。

## SMC-1. 草拟运行时拒绝多工具响应，但离线标注允许执行

- **发现**：2026-09-08，SMC 参考采集阶段检查实际 DeepSeek 响应，发现部分轮次一次返回两个工具，即使提示要求每轮一个工具。
- **根因**：实验草拟线程要求恰好一个工具，否则直接退出；离线预测标注复用串行运行器，会依次执行返回的多个工具，导致标注与部署的草拟策略不一致。
- **修复**：草拟端按顺序执行多个调用，对每个动作检查白名单、分支状态、队列深度和动作预算。主模型多工具轮仍回退到官方执行，不把已决定的批量动作当成宏跳步。修复后重采全部正式参考数据，旧试跑单独保留。
- **回归测试**：`tests/test_speculation.py::test_drafter_multi_call_responses_execute_and_commit_in_order` 验证三动作草稿按序接纳、状态不重复变更、少两次主模型调用且 token 账本一致。
- **限制**：`skipped_actor_calls` 记录宏接纳的未逐一确认动作数；若反事实主模型也会批量调用，它不等于真实少发出的 API 请求数。报告同时提供实际主模型调用数。

## 54. HTML 医疗表格转纯文本会拆散疾病与对应治疗

- **发现**：MedlinePlus 批量导入的准备阶段，交叉审查发现 13 篇资料中的 17 张 HTML 表格被转换为空格和换行。Heart Surgery 的 Arrhythmia 一行在后续切块时断开，Maze surgery 描述失去了同一行的疾病名及表头。
- **根因**：只对 `tr/td/th` 添加空白不能保留二维关系，后续 Markdown chunker 因无法识别表格而将其当普通长段。
- **修复**：将表头、各行和单元格结构转为有效 Markdown；单元格内的段落/列表保留在同一物理行，管道符转义，空逻辑列保留。Birth Control 中单个跨全列的分组标题可明确映射；复杂跨度、嵌套表和列数异常明确拒绝主题。修复后重新生成全部 1,016 篇文档及校验清单，才开始正式入库。
- **回归测试**：[tests/test_medical_corpus.py](tests/test_medical_corpus.py) 验证 Arrhythmia、pacemaker、Maze 同属一条带表头的子块，并覆盖空表头、分组 colspan 和复杂跨度拒绝。数据规模按独立主题 ID 统计，不按表行或 chunk 充数。
- **限制**：转换器只支持可明确映射的表结构，不能可靠解释的文档需单独审核；结构保留并不表示医疗事实已完成专业复核。

## 55. SSE 执行绕过路由器归一化后的问题

- **发现**：2026-09-08，为前端接入意图识别和 RAG chunk 展示时，对比 POST 与 SSE 的执行入口，发现流式路线展示的改写结果并未用于真实执行。
- **根因**：POST 向 Leader 传递 plan.task，但 SSE 的 _stream_leader_steps 仍传原始 task。RAG 的初始查询及本轮模型问题因此会因接口不同而不同。
- **修复**：SSE 与 POST 统一使用 plan.task；routing 事件同时显示原始问题、归一化问题、模型分类与实际执行路线，历史仍保存用户原始输入。首条流程事件在用户消息成功持久化之后发送，保留中途断开不丢问题的保证。
- **回归测试**：tests/test_process_trace.py 验证两种接口的实际 RAG 查询和模型输入一致、禁用改写、direct 升级及回退路径；tests/test_server_conversation.py 和 tests/test_stream_lifetime.py 继续覆盖首条事件后断开、会话写入失败及准入释放。
- **限制**：流程诊断有数量和大小上限，只用于展示，不额外调用模型，也不代替事实核验；刷新会话不会恢复历史流程卡片。

## 56. 解析器或来源位置变化可能被文本去重误跳过

- **发现**：2026-09-08，接入 PDF/图片/音频解析框架时，现有入库幂等只比较规范化文本、资料版本和 chunker 版本，未比较已有 parser_version。
- **根因**：相同文字可能来自新版 OCR、不同页面位置或不同解析模型；仅正文哈希无法标识解析产物。
- **修复**：新增 ingest_parsed，通过解析器版本及包含原件哈希、来源位置、解析配置的指纹判断幂等。服务地址/模型仅以哈希形式保存，API key 不参与身份；随机资产/块 ID 不引起无意义重建。普通文本入库保持兼容。
- **回归测试**：tests/test_parsed_ingestion.py 中 test_same_text_republishes_when_parser_or_source_structure_changes，以及 tests/test_remote_parsing.py 的配置指纹测试。
- **限制**：CLI 发布不刷新其他在线进程的内存索引，当前明确提示重启服务；多进程热发布仍需后续协调机制。

## 57. 新解析 CLI 可能回显 embedding 供应商异常中的敏感内容

- **发现**：独立审查用合成秘密模拟发布时 embedding 构造/索引失败，CLI 的 SystemExit(str(exc)) 原样回显供应商异常。
- **根因**：只在图片/音频 HTTP 适配器脱敏，没有覆盖既有 embedding 适配器及关闭资源时抛出的异常。
- **修复**：发布边界统一返回稳定提示，省略供应商细节；关闭 embedding 失败也保证尝试关闭数据库，不虚假承诺失败一定发生在发布之前。
- **回归测试**：tests/test_rag_parsing_cli.py 的 test_publication_errors_never_echo_provider_credentials 覆盖构造、索引、关闭三处异常。
