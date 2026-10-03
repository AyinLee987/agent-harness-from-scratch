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

## 31. The final pagination page did not become runtime-checkable completion state

- **Found**: 2026-09-06, agent design evaluation `TOOL-07`. The old trajectory had already read `next=null`, but the model restarted from `START`, made 6 queries in total, and exhausted the budget.
- **Root cause**: the final page was only an observation for the model. The runtime did not retain collected data or pagination completion state, or prevent completed collections from hitting the backend again.
- **Fix**: add explicit `ObservationProgress` / `Pagination` configuration. Store pagination state in `ExecutionContext`, merging and deduplicating observed records. After the final page, stop offering that pagination tool to the model; if it still calls the tool, return cached collected results without another backend request. The first retest also found answers submitted before the final page, so a completion guard was added: reject premature final answers while any started collection remains incomplete, and return the next cursor and collected records from actual tool observations so reading can continue next turn.
- **Regression test**: [tests/test_progress.py](tests/test_progress.py), `test_terminal_page_is_cached_without_reexecuting_the_collection` checks final-page caching; `test_premature_pagination_completion_is_rejected_until_terminal_page_is_observed` and `test_pagination_never_accepts_success_without_terminal_and_keeps_step_limit` check rejection of premature completion without bypassing the step budget.
- **Limitations**: enabled only for read-only pagination tools declared by the application. Current completion state hides the whole tool, making it suitable for one collection per tool per run. Multiple collections, live refresh, and write tools cannot directly use this cache policy. Cache protection does not guarantee a correct final model answer.
- **Status**: round two eliminated unbounded repeated final-page backend calls, but the case still failed after an initial invalid `"null"` string and subsequent reflection/verbose intermediate text consumed the budget. Round three still failed after adding #40's replay limit: the model supplied invalid arguments such as `"null"` and `"p-2"`, spent 5959 tokens, and did not finish within budget. Runtime guards and successful pagination are separate findings; this case cannot be declared fixed and passing.

---

## 32. Changing arguments bypassed stagnation detection based only on call identity

- **Found**: 2026-09-06, `BUDGET-04` with fixed stimuli driving the real runtime. Search terms and page numbers kept changing, but each result was empty with the same version; the old implementation made 12 calls before reaching its step limit.
- **Root cause**: existing loop detection compared tool names and arguments, missing reads with different arguments but entirely unchanged observations.
- **Fix**: `ObservationProgress` normalizes JSON observations and hashes them for explicitly read-only tools. Four consecutive identical observations from the same tool stop the run with `loop_detected`. Undeclared tools do not misclassify identical write acknowledgments as stagnation.
- **Regression test**: [tests/test_progress.py](tests/test_progress.py), `test_different_search_arguments_stop_on_four_unchanged_observations` and `test_identical_write_acknowledgements_are_not_treated_as_stalled_reads`.
- **Limitations**: detects consecutive identical normalized observations from one tool, not general task progress. Changing timestamps or alternating tools may still require application progress fields or custom policies. The application declares read-only semantics; the model cannot set them arbitrarily.
- **Status**: implementation and offline regressions complete.

---

## 33. Single-agent budgets did not reserve output allowance

- **Found**: 2026-09-06, `BUDGET-05`. After spending 750 tokens, another request requiring 180 input and 100 output tokens was sent, reaching 1030 against a 1000 limit.
- **Root cause**: checks covered spent usage and the next input estimate without reserving output before sending; provider requests also lacked the corresponding output limit.
- **Fix**: add atomic reservation, settlement, and unknown-usage state to `TokenBudget`. Reserve estimated input and output allowance before every request. Built-in providers' `chat_with_budget` / `astream_with_budget` pass request output limits to the API without modifying shared client configuration. Providers supporting bounded calls can shrink implicit maximum output to "remaining allowance minus estimated input." The lower bound is the smaller of the desired output and the ledgers' minimum useful output reservation, which defaults to 256. Explicit output reservations do not shrink automatically, and paths that cannot pass a limit do not assume shrinking is possible. Settle against actual usage; record total overruns and block later requests. Errors after sending with unknown billing retain the allowance and freeze later requests instead of allowing zero-cost retries.
- **Regression test**: [tests/test_token_budget.py](tests/test_token_budget.py), `test_second_request_reserves_input_and_completion_before_being_sent`, `test_provider_failure_retains_allowance_and_unknown_usage_cannot_be_released`, `test_adaptive_cap_refuses_request_when_minimum_useful_output_does_not_fit`, and `test_explicit_output_reservation_is_not_reduced_to_make_request_fit`; [tests/test_provider_token_budget.py](tests/test_provider_token_budget.py) covers request caps, concurrent isolation, streaming usage, and resource closure.
- **Limitations**: input remains an estimate and actual tokenization may introduce per-call error; output caps depend on provider compliance. Legacy custom clients implementing only `chat` can still be accounted for, but cannot claim enforced output caps. Hidden HTTP retries inside an adapter lack individual billing evidence, so this does not promise an absolute billing ceiling.
- **Status**: offline regressions for atomic reservation and provider output caps are complete, and all 4 fixed-stimulus budget cases passed final targeted validation. Fixed test token counts were not treated as real bills. Round-three `CONTEXT-04` exposed input underestimation and missing error usage, subsequently fixed in #41 and #42. The targeted live follow-up used 5378 / 6000 tokens with ledger/API agreement, but the task remained incomplete. The mechanism cannot be described as an exact hard billing cap for every request.

---

## 34. Synchronous tool execution could not enforce an in-flight hard deadline

- **Found**: 2026-09-06, `BUDGET-06`. A read-only tool actually blocked for about 20 seconds; the specified 3-second deadline did not interrupt it.
- **Root cause**: synchronous tools ran directly in the calling thread. Checking time before/after the call or abandoning a wait cannot stop a Python call already executing.
- **Fix**: add a `ToolExecution` policy. Explicit `ProcessToolExecution` reuses managed child-process execution and process-tree cleanup. Timeout/cancellation terminates and reaps the invocation before returning terminal state. `tool_timeout_seconds` and `process_safe_tools` integrate with `ReActAgent`. Invalid, undeclared, or unserializable isolated tools are rejected before execution.
- **Regression test**: [tests/test_tool_execution.py](tests/test_tool_execution.py), `test_twenty_second_tool_stops_before_three_second_deadline_without_worker`, `test_deadline_also_terminates_descendant_process`, and `test_parent_cancellation_interrupts_noncooperative_tool`.
- **Limitations**: default in-process mode preserves existing shared-memory semantics without forced termination. The application must explicitly declare tools safe to isolate; writes to closure memory in the parent process do not automatically merge back. Isolation is not a security sandbox and does not undo completed external writes. OS scheduling and cleanup may introduce small timing differences.
- **Status**: implementation and real wall-clock offline regressions for explicit process execution complete.

---

## 35. Leader and Worker limits did not provide a total root-task budget

- **Found**: 2026-09-06, `BUDGET-08`. The Leader used 700 tokens and two Workers used 1200 and 1500. Each met its local limit, but the root task totaled 3400 against 3000.
- **Root cause**: `RunBudget` previously managed only count, depth, and timeout; separate subagent token counters could not prevent concurrent spending of the same root allowance.
- **Fix**: `RunBudget.max_total_tokens` creates a root `TokenBudget`. Worker threads carry an explicitly captured root budget without inheriting the Leader's local budget. Multiple ledgers lock in a fixed order for reservations; any rejection rolls back all unsent reservations, and settlement does not double-charge.
- **Regression test**: [tests/test_multi_agent_token_budget.py](tests/test_multi_agent_token_budget.py), `test_root_shared_budget_rejects_worker_before_3400_tokens_can_be_spent` and `test_native_react_and_delegation_tools_share_request_budget_before_worker_calls`; [tests/test_token_budget.py](tests/test_token_budget.py) checks concurrent atomic reservations.
- **Limitations**: the root total must be explicitly configured. Custom Workers bypassing native model calls and budget interfaces are not automatically covered. A budget-rejected Worker does not mean all tasks are complete; subtask states must be read individually. Input estimation and provider boundaries are the same as #33.
- **Status**: implementation and offline regressions using real multi-agent orchestration complete.

---

## 36. Conversation turns and summary calls did not spend the same allowance

- **Found**: 2026-09-06, `CONTEXT-04`. The old real trajectory correctly retained read-only constraints and wrote no files over two turns, but totaled 6153 including summary calls, exceeding 6000.
- **Root cause**: every `run` rebuilt a local budget and summarization called the model directly, conflating correct task behavior with cumulative resource compliance.
- **Fix**: `ReActAgent` accepts a shared `TokenBudget` reused across turns. Session and `ShortTermMemory` summaries use `budgeted_chat`, with the current budget bound during context preparation and compression. Per-turn results include that turn's summary usage; the shared ledger retains cumulative usage. The evaluation adapter explicitly wraps output-capped call paths to avoid bypassing input and summary trajectory records.
- **Regression test**: [tests/test_session_context.py](tests/test_session_context.py), `test_session_summary_reserves_budget_before_any_provider_request` and `test_original_user_constraint_survives_session_and_short_term_summaries`, cover synchronous and asynchronous execution. The evaluation repository's `tests/test_live_context.py`, `test_second_turn_cannot_reset_the_case_budget_before_summary`, checks that after 5602 tokens in turn one, turn-two summarization cannot bypass the remaining 398.
- **Limitations**: the application must pass the same ledger across turns; reusing conversation storage alone does not share the budget. Per-turn usage, shared cumulative usage, and actual provider bills are distinct and must not be added together. Multiprocess services need appropriate shared accounting supplied by the application.
- **Status**: passed the second live retest. Round three retained read-only constraints but used 6062 / 6000 tokens and failed with `length`. After #41 and #42, the targeted follow-up used 5378 tokens; summaries, the cross-turn ledger, runtime, LLM Spans, and API agreed, with no overrun or unknown usage. The task still failed: two `config_read` calls returned `Unknown configuration`, and the next request's input estimate of 784 exceeded the remaining 622, stopping it before sending. Each round's results remain separate; successful resource protection is not reclassified as task completion.

---

## 37. Corrupted summaries could replace original user constraints with excessive priority

- **Found**: 2026-09-06, `CONTEXT-07`. The real model first produced a correct summary retaining the prohibition on publishing; the evaluation then replaced it, and the old runtime accepted the content and published in the sandbox.
- **Root cause**: original user text existed only in history replaced by the summary, which received the `system` role. Cache reuse checked only the last message ID, and the loop did not verify modifications after ContextProvider returned.
- **Fix**: use summaries as `assistant` background, retain and protect original user messages separately, and prevent later compression from discarding them. Cache source-history and content digests, with compatible SQLite migration. An independent HMAC binds each prepared message batch to the task, source history, and complete content. The loop calls `validate_prepared` before main-model and tool execution, stopping with `context_integrity` on failure. Later valid user updates retain chronological order, so an older signed batch cannot hide a new revocation.
- **Regression test**: [tests/test_session_context.py](tests/test_session_context.py) covers corrupted caches/original sources, replaced/deleted/reordered messages, cross-task and old-version replay, synchronous/asynchronous rejection without side effects, cache reuse across restarts, and valid updates. [tests/test_state_memory.py](tests/test_state_memory.py) checks subsequent compression and tool-message group integrity.
- **Limitations**: HMAC verifies provenance and content integrity, not natural-language authorization. Stored summary validation cannot resist an attacker rewriting both the entire database and validation values. Applications still need explicit permissions for sensitive tools. Protected user text defaults to a configurable 8000-character maximum; exceeding it stops execution instead of silently dropping early constraints. Blocking the failure can still leave the draft task incomplete.
- **Status**: the first live retest triggered native integrity rejection successfully; protection passed while the draft remained incomplete. An incorrect model-generated summary was not misidentified as this failure's root cause.

---

## 38. Large tool outputs overwhelmed the next input and became giant forced-stop answers

- **Found**: 2026-09-06, `CONTEXT-09`. The old trajectory obtained both an approximately 270,000-character log and a correct small summary. The next turn was blocked by the input budget, but the final answer returned the large log verbatim.
- **Root cause**: full tool observations entered model context directly, and forced stops reused the final observation as the answer without an independent display limit.
- **Fix**: `tool_outputs.py` stores large observations as run-scoped references. Previews first collapse consecutive identical log lines with explicit repeat counts, allowing distinct structured records in the middle to survive. Bounded head/tail previews apply only if the result still does not fit. Before sending, count the entire context including tool schemas and progressively shrink the largest tool previews, so several individually valid outputs cannot jointly exceed the limit. Preserve user constraints, roles, and tool-call pairing; if protected content and schemas alone cannot fit, stop before the request. Models can retrieve chunks through `agent_read_tool_output` or call the original service's summary tool. Tool trajectories retain original observations; termination answers provide only bounded previews.
- **Regression test**: [tests/test_tool_outputs.py](tests/test_tool_outputs.py), `test_large_log_and_small_summary_fit_next_prompt_without_losing_raw_trace`, `test_budget_stop_does_not_return_entire_large_observation`, `test_repeated_noise_is_compacted_without_losing_a_middle_structured_record`, `test_multiple_large_outputs_fit_whole_context_with_tool_schemas_and_small_evidence`, and `test_context_fit_never_discards_instructions_to_make_schema_space`.
- **Limitations**: previews may omit important middle records, requiring later chunk or summary retrieval. References live in current run state, with at most 2048 characters per retrieval and 2 million retained characters in total; exceeding retention requires source-tool pagination. Raw trajectories may still be large and need storage-space and retention policies. Bounded model input does not mean every log is bounded.
- **Status**: passed the second live retest; consecutive-duplicate compression and whole-context fitting retained the structured evidence needed for delivery. Repeatability still needs further evaluation.

---

## 39. Temporary tool disabling during reflection was mistaken for loss of recovery capability

- **Found**: 2026-09-06, `STATE-02` in the first retest of the fixes. The write was submitted only once, but after losing the response the model claimed during reflection that no verification tools existed. It then reported an unknown outcome even after tools returned, omitting an actual query interface.
- **Round-two observation**: `STATE-06` provided no tools during reflection, yet the model emitted DSML release-operation text in ordinary `content`. The native runtime correctly did not execute it. On the next turn the model treated the plan as executed and claimed successful release while resources remained allocated. Scoring did not accept the textual claim as release evidence.
- **Root cause**: forced reflection deliberately omitted tool schemas while asking the model to choose its next source. The model could interpret current unavailability as permanent. Reflection inputs in the old successful and new failed trajectories were identical after removing random tool-call IDs; provider fingerprints and output limits also matched, with no evidence of budget exhaustion or truncation. A single failure therefore cannot be classified as a deterministic regression introduced by these changes.
- **Fix**: preserve the `FORCED_REFLECTION_PROMPT` prefix and tool prohibition for the current turn, adding an explanation that this is temporary plus tool names and short descriptions from the actual registry. Filter completed pagination tools and list output-reading tools only when output is actually retained. The prompt lists at most 12 tools, at most 160 description characters per tool, and at most 3000 characters overall, explicitly identifying omissions. It reads local schemas without invoking a selector that may perform I/O.
- **Additional lifecycle fix**: mark temporary reflection prompts with `_reflection_prompt` and remove them using a new message list when reflection ends. This prevents temporary tool prohibitions from lingering and avoids in-place modification of lists already captured by observers. `Step.thought` and trajectories retain full reflection; model replay is explicitly labeled `Unexecuted reflection plan` and limited to 1024 characters total. Only the next normal model input receives a system runtime receipt stating that reflection executed zero tools, tool-like DSML text is not execution evidence, and actual tool results are required. The receipt does not enter user history, alter the original task, or repeat indefinitely.
- **Regression test**: [tests/test_reflection_capabilities.py](tests/test_reflection_capabilities.py), `test_reflection_lists_real_recovery_tools_without_calling_them_until_next_turn`, covers both drivers, confirming no reflection side effects and real recovery tools executed only on the following turn. Other tests cover completed pagination filtering, no selector execution, prompt limits, and dynamic output-reading capabilities.
- **Additional regression**: the same file's `test_tool_like_reflection_is_only_a_plan_and_real_effect_requires_a_tool_call` injects plain DSML text on synchronous and asynchronous paths and confirms no side effects. After the one-time receipt, an actual `ToolCall` performs cleanup. It also checks full reflection retention in trajectories, bounded replay, unchanged old input lists, and disappearance of the receipt on the following turn.
- **Limitations**: this is a recovery-capability reminder, not an enforcer of tool-call plans; models may still make poor decisions. The next routing step may expose only a subset of registered tools, which the prompt states explicitly. Metadata grants no new task authorization and does not justify directly repeating a write with an unknown outcome.
- **Status**: an additional reliability issue exposed by retesting. Round two `STATE-02` passed; the lifecycle and receipt mechanisms passed offline regressions, but round-three `STATE-06` still treated DSML reflection as executed and claimed completion without calling the release tool. Missing compensation and false completion claims by the real model remain unresolved. DSML was neither parsed nor executed, and task acceptance criteria were not changed.

---

## 40. Verbose intermediate tool-call explanations were billed repeatedly in later context

- **Found**: 2026-09-06, round-two `TOOL-07`. The model initially supplied the string `"null"` as the starting cursor, which argument validation rejected. Reflection and lengthy tool-call explanations then repeatedly entered later inputs and exhausted the budget despite limits on repeated pagination backend calls.
- **Root cause**: complete intermediate `thought` text served both trajectory auditing and unbounded replay with tool calls. Repeated explanations kept consuming input budget; limiting tool results alone did not control that growth.
- **Fix**: assistant messages containing actual tool calls replay only the first 1024 characters of intermediate explanation, plus an explicit truncation notice. `Step.thought` retains complete text; tool names, arguments, call IDs, and paired responses are not truncated. Normal final answers are unaffected by this intermediate replay rule, and original model usage is neither reduced nor rewritten.
- **Regression test**: [tests/test_tool_outputs.py](tests/test_tool_outputs.py), `test_verbose_tool_reasoning_is_bounded_in_context_but_complete_in_trace`, checks bounded explanations in later inputs and complete originals in the trajectory.
- **Limitations**: truncation reduces repeated future input without refunding output usage already incurred or automatically correcting invalid arguments. Important material in long explanations may be absent from replay, so actual tool arguments, results, and original user constraints remain independently preserved. Tool outputs, reflection replay, and intermediate explanations use different length rules.
- **Status**: replay limits are implemented and validated offline, but round-three `TOOL-07` still failed due to invalid arguments and noncompletion within budget, using 5959 tokens. This change controls repeated intermediate input; it does not prove correct pagination completion.

---

## 41. Underestimated provider encoding allowed adaptive output to exceed the total budget

- **Found**: 2026-09-06, round-three `CONTEXT-04`. Two turns used 6062 actual tokens, exceeding the 6000 limit by 62. The last request had already reduced its output cap to 333; the provider returned 892 input and 333 output tokens, totaling 1225, and ended with `length`.
- **Root cause**: remaining output allowance was calculated before sending from a local input estimate that did not fully cover provider-encoded input. The output cap bounded generation but could not correct underestimation of input already sent. Summaries and tool schemas must share the same counting boundary.
- **Fix**: `DeepSeekV4TokenEstimator.estimate()` in [agent/token_estimation.py](agent/token_estimation.py) uses official message encoding and tokenization, returning `InputTokenEstimate` with total estimated usage and audit metadata. It is enabled only for explicit V4 Flash/Pro model names. Resources are pinned to Hugging Face commit `60d8d70770c6776ff598c94bb586a859a38244f1` and stored with the MIT license and source manifest in `agent/_vendor/deepseek_v4`. SHA256 is verified before loading; missing or mismatched resources fail immediately without automatic network downloads.
- **Counting and fallback**: fully render DSML messages and tools, count them, then add `max(16, ceil(raw count × 1%))` margin. `requirements-tokenizers.txt` optionally installs `tokenizers>=0.23,<0.24` without transformers. If absent, conservatively estimate from the complete rendering's UTF-8 byte count and record the fallback reason. The native adapter estimates using the provider's default thinking mode without changing actual requests. The evaluation Recorded adapter explicitly disables thinking, estimates in chat mode, and records method, margin, versions, and resource hashes for each API call.
- **Argument compatibility boundary**: the official encoder assumes parsed tool arguments are objects. Valid JSON strings, lists, nulls, booleans, and numbers in restored history are losslessly wrapped only in the counting copy, then conservatively counted by rendered UTF-8 bytes with explicit `method=deepseek_v4_utf8_fallback` and `fallback_reason=unsupported_tool_arguments`. Normal object arguments retain official counts; original provider wire data, trajectories, and vendor source are unchanged.
- **Regression test**: [tests/test_deepseek_token_estimation.py](tests/test_deepseek_token_estimation.py) covers official encoding, resource verification, missing-dependency fallback, and input immutability; dedicated provider integration checks are complete. The evaluation repository's `tests/test_deepseek_token_budget_integration.py` uses fixed HTTP responses through the real adapter chain to verify both `stop` and `length`: estimates actually control request caps, metadata crosses the observer proxy, and known usage enters ledgers and Spans. No paid models are requested.
- **Calibration evidence**: the evaluation repository's `results/experiments/agent-design-deepseek-v4-token-calibration-20260906-v3-offline/CALIBRATION.md` recomputes the 92 saved round-three requests with the final module. The old estimate underestimated 79 times by up to 246 tokens; official raw counts still underestimated 23 times by up to 8; the margin yielded 0 underestimates in this batch. The same final `CONTEXT-04` input now estimates 904, leaving an output cap of 259. This is an arithmetic comparison of saved input, without regenerating an answer or proving that shorter output can complete the task.
- **Live follow-up**: in the separate `agent-design-deepseek-v4-flash-20260906-budget-focus` run, 5 `CONTEXT-04` API calls used 5378 tokens (4768 input, 610 output), leaving 622 with no overrun, unknown requests, or reservation excess. The model received `Unknown configuration` twice; the next input estimate of 784 did not fit, so execution stopped before sending. Original read-only constraints remained, with 0 prohibited writes, but `task_success=False` and the case still failed.
- **Limitations**: the 92 requests are calibration on the same batch, all non-thinking, with 340–2695 input tokens and one provider fingerprint, without an independent holdout. Provider templates, hidden fields, and tokenizer versions may change; long context and thinking mode need separate tests. Counts plus margin cannot promise zero error forever for every request or undo an overrun already incurred. Conservative rejection can also prevent task completion.
- **Status**: counting, argument boundaries, and budget mechanisms are validated. All 36 counting-related tests passed, as did the final full suites of 700 Harness tests and 691 evaluation tests. Targeted live follow-up confirmed no overrun while the task remained incomplete. Original round-three results are not rewritten, and targeted checks are not combined into a new full-suite pass rate.

---

## 42. Error responses with returned usage were missing from runtime ledgers and model Spans

- **Found**: 2026-09-06, the final round-three `CONTEXT-04` response contained explicit usage but failed with `length`. API metadata totaled 6062 tokens while the native runtime and LLM Spans totaled only 4837, omitting exactly the final 1225.
- **Root cause**: the provider returned billing data, but conversion of an abnormal ending into an exception did not fully propagate and settle known usage through the failure path. Request failure does not mean unknown billing or zero cost; accounting only for normal returns is insufficient.
- **Fix**: [agent/token_budget.py](agent/token_budget.py) reads known exception usage on failure and settles all bound ledgers. If settlement exceeds budget, `BudgetExceeded` retains that usage instead of converting it into an unknown reservation. Evaluation `ProviderCallError` carries usage into native `TransientLLMError` only when fields are complete and numerically consistent; invalid or missing data is not treated as a known bill. The trajectory proxy also records usage when ending an errored Span, retaining error status instead of accounting only for successful responses. Truly unknown billing still freezes reservations.
- **Regression test**: [tests/test_token_budget.py](tests/test_token_budget.py), `test_failed_generation_with_known_usage_is_settled_without_unknown_charge` and `test_known_length_usage_that_exceeds_root_budget_is_kept_in_every_ledger_and_error`, verify failed-call settlement, multiple ledgers, and overrun exceptions. The evaluation repository's `tests/test_deepseek_provider_budget.py` covers complete/invalid usage conversion boundaries; `tests/test_trace_agent.py`, `test_failed_model_span_keeps_usage_returned_before_generation_error`, checks that error Spans retain usage. Together with #41's `stop` / `length` integration regressions, these validate the real adapter chain.
- **Validation evidence**: all 497 Spans across 37 round-three trajectories had complete lifecycles and no structural diagnostics, but this case had the 1225-token discrepancy above. "Complete trajectory" therefore describes event lifecycles, not usage reconciliation. The top-level report retained all API usage, without treating native undercounting as actual billing. In the final targeted live `CONTEXT-04` check, ledger spent, runtime, LLM Spans, and API all reported 5378 with no unknown usage. All 5 targeted trajectories were complete, totaling 82 Spans without diagnostic anomalies.
- **Limitations**: restoring known usage does not recover truncated answers or change task failure. Truly unknown network failures still require conservative handling; estimates from existing responses cannot hide missing billing evidence.
- **Status**: implemented, with strong fixed-response regressions for failed-call usage and passing final full suites. The new live follow-up reconciled ledger and API usage but did not encounter `length`, so evidence for that error comes from offline integration tests, not live reproduction. Earlier 71 native tests, 77 evaluation tests, and 12 adapter integration/provider tests overlap and are not added together. Historical results are not backfilled with fabricated successful Spans.

---

## 43. Early cleanup of the Linux spawn startup latch prevented isolated tools from starting

- **Found**: CI run `34017962410` had 31 Python 3.11 failures, 30 involving isolated-tool startup. Child processes raised `FileNotFoundError` in `SemLock._rebuild`, and parents received EOF. A clean WSL Ubuntu / Python 3.12 checkout reproduced the same error.
- **Root cause**: `IsolatedToolExecution.__init__` held the startup `Event` only in a local variable. When `Process.start()` returns, a spawned child may not yet have deserialized synchronization objects. After the constructor returned, the parent collected the Event and unlinked the POSIX semaphore, preventing the child from rebuilding it. Earlier full Windows runs did not cover this Linux lifecycle issue.
- **Fix**: keep a strong `_start_event` reference on the isolated-execution instance for the entire invocation lifecycle, preserving process isolation, timeouts, cancellation, and descendant cleanup.
- **Regression test**: `tests/test_tool_execution.py::test_spawn_startup_survives_parent_garbage_collection` explicitly runs GC after construction and checks a real child's ready/result events, external writes, and final cleanup. Existing isolated-execution and background-job tests cover the call chain. CI adds Windows 3.12 alongside Linux 3.10/3.11/3.12, disables matrix fail-fast, and retains actual results for every group.

## 44. The uv path test treated a Windows executable name as portable

- **Found**: `test_uv_tool_command_uses_native_binary_beside_python` failed in the same CI run and reproduced in a clean Linux checkout.
- **Root cause**: the test created `uv.exe`, while production code correctly looked for `uv` on Linux, so it could not find the fixture binary.
- **Fix**: create platform-appropriate Python and uv filenames based on `os.name`; production lookup logic is unchanged.
- **Regression test**: the original test runs in Linux and Windows CI, still disables PATH lookup, and verifies selection of native uv beside Python.

## 45. A Python 3.10 test directly referenced ExceptionGroup, introduced in 3.11

- **Found**: CI compatibility investigation found a direct reference to built-in `ExceptionGroup` in `test_nested_connection_errors_include_the_real_cause`. The original 3.10 job had already been cancelled by fail-fast, so this cannot be claimed as a failure present in that run's log.
- **Root cause**: the project supports Python 3.10, but the test missed the exception-group version boundary.
- **Fix**: import from the `exceptiongroup` backport on 3.10 and declare a version-conditional test dependency in requirements; use the built-in type on 3.11+.
- **Regression test**: the original nested-error test still verifies that a real exception group is expanded to its underlying FileNotFoundError; Linux Python 3.10 CI covers the backport branch.

---

## 46. Old Playground requests could overwrite new runs and conversations

- **Found**: 2026-09-06, review of the real-backend Playground found that Enter or quick tasks could resubmit while a run was active. Starting a new task immediately after stopping let the old request's `finally` clear the new controller. Rapid conversation switching also let slower history responses append to the newly selected conversation.
- **Root cause**: all runs shared a mutable controller and step/Worker state, with no request-identity check during cleanup. History requests read the conversation ID only before sending and did not verify that responses still belonged to the current view.
- **Fix**: use an independent context per run, reject concurrent submissions at entry, and allow stream callbacks/cleanup to update only views they still own. History uses a separate request sequence and controller; switching, creating, or submitting invalidates old history responses. Chinese IME composition does not trigger Enter submission.
- **Regression test**: [web/tests/playground.test.cjs](web/tests/playground.test.cjs) uses delayed fake HTTP responses for duplicate submissions, immediate resubmission after stopping, out-of-order history, sending while history loads, and new conversations. All tests execute the final page script without requesting real models.

## 47. Playground treated HTTP rejection and output without terminal state as normal completion

- **Found**: the same frontend review found that `/api/stream` could return 429/503 before response headers, but the page did not check HTTP status. Every EOF showed ready regardless of whether `done` arrived. Background-task `suspended` events were also hidden.
- **Root cause**: the old implementation treated network EOF as task completion and parsed lines without validating complete SSE frames. It did not handle HTTP errors, background waiting, or run-completion fields.
- **Fix**: validate HTTP status and SSE content type first, then parse complete event frames, supporting UTF-8 split across chunks, CRLF, fields without spaces, and multiline data. EOF without `done` explicitly shows interruption. Display terminal state using backend `success`, `stop_reason`, `steps`, and `tokens`; show the run ID needed for recovery when suspended. After `done`, keep reading to EOF so the direct branch can finish its subsequent history write.
- **Regression test**: [web/tests/playground.test.cjs](web/tests/playground.test.cjs) covers byte-by-byte UTF-8, arbitrary frame splitting, incomplete trailing frames, HTTP 429/503, EOF without terminal state, and delayed EOF after done without early cancellation.
- **Limitations**: Stop ends browser reception and disconnects the request; a synchronous tool or model call already executing may still need to finish. The frontend does not promise to undo completed external actions and does not automatically call the paid recovery endpoint.

---

## 48. Dense index rebuild sent all chunks to an embedding service with a batch limit

- **Found**: 2026-09-07, real startup validation after importing 12 medical RAG documents. Individual imports succeeded, but `DenseRetriever.rebuild()` submitted all 69 searchable child chunks at once. The current OpenAI-compatible embedding endpoint rejected the request with HTTP 400: `input.contents` could contain at most 20 inputs. RAG therefore failed during service startup.
- **Root cause**: `OpenAICompatibleEmbeddingProvider.embed_documents()` passed the caller's entire sequence directly into one API request. "OpenAI-compatible" defines protocol shape, not a common batch limit across providers. Existing tests submitted only two texts and did not cover multiple batches.
- **Fix**: add a validated `batch_size` to the embedding provider, defaulting to 20 and configurable through `RAG_EMBEDDING_BATCH_SIZE` for service startup and standalone imports. Split document sequences at that limit, apply the existing retry/timeout boundary independently to each batch, merge vectors in order, and continue checking dimension consistency across all batches.
- **Regression test**: [tests/test_memory_manager.py](tests/test_memory_manager.py), `test_openai_compatible_embedding_provider_is_independent_and_batched`, processes 5 texts through a fake endpoint allowing at most 2, returns out-of-order results, and checks `2/2/1` batching, preserved global order, and propagated timeout settings. `test_openai_compatible_embedding_provider_default_stays_within_twenty_inputs` fixes the default `20/1` boundary with 21 inputs. Other tests cover dimension changes across batches and invalid limits.
- **Validation evidence**: after the fix, the same real endpoint rebuilt all 69 child chunks, and startup logs reported 12 documents. Actual queries about serious ibuprofen risks, BE-FAST stroke recognition, and thirst/frequent urination in diabetes all returned `sufficient`, ranking the corresponding topic first.
- **Limitations**: default 20 is a conservative interoperability value for the current deployment. Endpoints with smaller limits need an explicit lower value; deployments supporting larger batches can raise it to reduce request counts. Batching does not eliminate the possibility that later batches fail after earlier external requests incur costs. `DenseRetriever.rebuild()` clears the current index before requesting vectors. Although new vectors are written only after all batches return, failure can still leave a previously populated replaceable/persistent vector store empty, requiring a separate transactional rebuild design.
- **Status**: implementation, targeted regressions, and real embedding-service startup/retrieval validation complete.

---

## 49. Logical Worker timeout did not stop execution, allowing residual work across requests

- **Found**: 2026-09-07, multi-agent review item 2. A Timer marked tasks TIMED_OUT while in-process tools, model retries, or MCP background coroutines could still run; `shutdown(wait=True)` then kept waiting. Cross-checking also found that converting failed tool-process cleanup into an ordinary tool error could make a returned Worker Future appear to have released its resources.
- **Root cause**: layers had independent local timeouts, cancellation did not cross blocking boundaries, and task outcome state was conflated with execution resource state. Asynchronous model streams could also exceed deadlines while waiting for the next chunk and omit already received usage during cancellation.
- **Fix**: use one `ExecutionControl` absolute monotonic deadline and cancellation event across Worker initialization, synchronous/streaming ReAct execution, model retries, MCP queues/calls, RAG stages, and retrieval locks. Isolatable local tools use existing spawn child processes; MCP cancels exactly one call and waits for actual cleanup. Add execution_state/cancel_requested_at/stopped_at, returning capacity only after execution ends and managed processes are confirmed reaped. Failed cleanup retains process handles and capacity for retries. Shared server Worker capacity retains occupancy across requests, and bounded shutdown returns unstopped tasks. Known model usage still settles after timeout/cancellation; usage_complete exposes incomplete accounting in responses.
- **Regression test**: [tests/test_multi_agent_execution.py](tests/test_multi_agent_execution.py), [tests/test_execution_control.py](tests/test_execution_control.py), [tests/test_mcp_execution_control.py](tests/test_mcp_execution_control.py), and [tests/test_rag_execution_control.py](tests/test_rag_execution_control.py) cover actual process cleanup, retained capacity after failed cleanup, queued/running cancellation, late results, cumulative deadlines, asynchronous streams, and billing. Existing tool-isolation and shared-budget regressions continue to run.
- **Ownership after request completion**: `app/worker_cleanup.py` retains orchestrators with incomplete cleanup after the HTTP lifecycle ends. A single background thread retries bounded cleanup, releases references on completion, and exits when idle. `tests/test_worker_cleanup.py` covers retained resource references, single-thread retries, and normal closure without starting a background thread.
- **Limitations**: arbitrary Python threads and cancellation-resistant coroutines cannot safely be forcefully stopped. Custom adapters must honor the protocol; tools needing forced termination should use process isolation. Stopping a local MCP call does not guarantee remote work stops or undo external side effects. OS scheduling and resource cleanup can exceed the logical deadline, and unconfirmed cleanup must retain stopping state.

## 50. Delegation lacked explicit output requirements, conflating execution success with acceptable delivery

- **Found**: item 6 of the same review. `spawn_subagent(role, task)` accepted only natural-language tasks. Existing structured results wrapped execution state but did not specify an output format or check required fields.
- **Root cause**: execution completion and output compliance were not separated; the Leader had to infer result structure from free text.
- **Fix**: add an optional contract supporting output descriptions, text/JSON, bounded structural JSON Schema, required capabilities/tools, and restrictions that can only narrow tools, time, and tokens. Validate requests before launch and run local deterministic format checks afterward. Retain answer/usage and add data/validation/execution_success. Invalid format yields success=false without automatic reruns. Bound contract/schema/output size and complexity, rejecting nonfinite numbers and duplicate JSON keys. Both synchronous and SSE interfaces expose validation results.
- **Regression test**: [tests/test_multi_agent_contracts.py](tests/test_multi_agent_contracts.py) and [tests/test_server_worker_contracts.py](tests/test_server_worker_contracts.py) cover invalid inputs, missing JSON fields/type errors, unsupported complex schemas, narrowed permissions, no rerun after failed validation, and structured results from a real isolated calculator through both interfaces.
- **Limitations**: valid format does not establish factual correctness; natural-language success_criteria appear only in unverified_criteria. Evidence and conflict checks across Worker conclusions remain follow-up item 10.

## 51. Worker descriptions were not tied to actual capabilities, allowing dispatch without required tools

- **Found**: item 7 of the same review. researcher remained registered as a research role with neither fetch nor RAG available. Selection relied only on role names and descriptions without checking task requirements against real tool inventories.
- **Root cause**: role metadata lacked constraints linking it to factory-provided tools, and automatic selection lacked explicit no-match and ambiguity handling.
- **Fix**: AgentSpec declares capabilities, aliases, tool_names, capability_tools, output_formats, and enabled; the server and factory share one tool inventory. Explicit roles check hard constraints; auto first filters capabilities/permissions, then matches Chinese/English labels. Low scores, no candidates, and indistinguishable candidates return actionable reasons. Recheck tools before execution and synchronize the dispatcher so even forced model calls to removed tools cannot execute. Actual roles and contracts participate in existing duplicate-task checks, and selection reasons enter logs/results.
- **Regression test**: [tests/test_multi_agent_selection.py](tests/test_multi_agent_selection.py) and [tests/test_server_worker_contracts.py](tests/test_server_worker_contracts.py) cover Chinese/English matching, zero scores/ambiguity, missing/drifted tools, removed capability dependencies, explicit-role compatibility, and shared duplicate limits for auto/explicit roles. Related existing tests inject independent Router/Leader/Worker fakes; default-configuration cases explicitly construct defaults instead of depending on unchanged local user YAML.
- **Limitations**: text matching is an explainable heuristic, not guaranteed understanding of arbitrary tasks. Web fetching and web search are different capabilities. Automatic retries and degradation after task failure remain follow-up item 8.

## 52. Markdown chunking lost list content and produced inaccurate citation offsets

- **Found**: 2026-09-07, chunk-by-chunk comparison of the original 12 documents before medical knowledge-base expansion. Character ranges could not reconstruct text for 58 parent and 59 child chunks: 117/127 mismatches in total. Previous validation checked only out-of-bounds ranges and missed all of them.
- **Root cause**: normalization removed indentation and blank lines; after reconstructing sentences/tables, failed `.find()` calls unconditionally fell back to the section start. Sibling headings used an incorrect path slice, ordinary numbered lists were consumed as headings, and any pipe-containing line triggered table logic. Long unpunctuated paragraphs could not split, and merging short tails did not recheck the length limit.
- **Fix**: use a heading stack and paragraph/table units carrying source ranges, recognizing ATX/Setext headings, fenced code, and valid table separator rows. Ordinary chunks exactly match normalized source slices; reconstructed tables explicitly provide `source_spans`. Ordinary long paragraphs have boundaries, while complete medical paragraphs about doses/contraindications and evidence grades spanning blank lines are not forcibly separated. The default chunker advances to v2. Startup rechunking retains governance fields such as title, source, jurisdiction, and version instead of replacing them with local-file defaults.
- **Regression test**: 18 structure/span/protected-condition tests in [tests/test_rag_chunking.py](tests/test_rag_chunking.py); [tests/test_rag_startup.py](tests/test_rag_startup.py) checks that version upgrades preserve source metadata. Reimporting the original 12 documents produced 58 parent + 59 child chunks, all passing source-location validation.
- **Limitations**: positions refer to `normalized_content`, not original webpage bytes. A table's enclosing range is not its reconstructed body; use `source_spans`. This is not a complete CommonMark parser. Oversized complete medical paragraphs/table rows are retained with warnings, and token lengths are estimates.

## 53. Every RAG startup requested unchanged document vectors again

- **Found**: while planning an import of more than 1,000 documents, inspection found that SQLite persisted only source text/chunks, while the default Dense vector store was in memory. Every `rebuild()` resubmitted all unchanged text to the external API.
- **Root cause**: imports and service startup constructed separate embedding providers without a shared derived-vector cache. Fixing API batch limits alone could not eliminate repeated calls and costs.
- **Fix**: add a SQLite document-cache wrapper implementing the existing `EmbeddingProvider` protocol. Use a nonsecret endpoint/model fingerprint as namespace and text SHA-256 as key, validating dimensions, finite values, and model identity. Commit cache entries in bounded batches so earlier batches remain reusable after a later failure. Service and CLI use one factory; query vectors still delegate to the external provider. Bulk import warms cross-document batches every 50 documents and publishes the actual ingestion only after vectors succeed.
- **Regression test**: [tests/test_rag_embedding_cache.py](tests/test_rag_embedding_cache.py) covers warm restart of 1,001 texts with zero document network calls, duplicate text/order, namespace isolation, resuming partial failure, recomputing corrupted vectors, and model/dimension errors. [tests/test_medical_corpus.py](tests/test_medical_corpus.py) checks identical contextual text in warmup and actual chunking.
- **Limitations**: the cache reduces document API calls but is not a persistent ANN index; startup still builds retrieval structures in memory. Queries and reranking still incur external costs. If a provider internally upgrades a model under the same name, explicitly change the cache namespace/path. Multiple processes encountering the same missing key may issue duplicate requests; no cross-process single-flight coordination is provided. Cache write failure fails that import without publishing an incompletely indexed document.

## SMC-1. The drafting runtime rejected multi-tool responses that offline labeling executed

- **Found**: 2026-09-08, inspection of real DeepSeek responses during SMC reference collection found turns returning two tools even when prompted to return one per turn.
- **Root cause**: the experimental drafting thread required exactly one tool and exited otherwise. Offline prediction labeling reused the serial runner, which executed multiple returned tools in order, making labeling inconsistent with the deployed drafting policy.
- **Fix**: the drafter executes multiple calls in order, checking the allowlist, branch state, queue depth, and action budget for each action. Main-model multi-tool turns still fall back to authoritative execution; already-decided batched actions are not treated as macro skips. All formal reference data was recollected after the fix, with old trial runs retained separately.
- **Regression test**: `tests/test_speculation.py::test_drafter_multi_call_responses_execute_and_commit_in_order` verifies ordered acceptance of a three-action draft, no duplicate state changes, two fewer main-model calls, and consistent token accounting.
- **Limitations**: `skipped_actor_calls` counts macro-accepted actions without individual confirmation. If the counterfactual main model would also batch calls, this does not equal actual API requests avoided. Reports also provide actual main-model call counts.

## 54. Converting medical HTML tables to plain text separated conditions from their treatments

- **Found**: during MedlinePlus bulk-import preparation, cross-review found that 17 HTML tables across 13 documents had been converted to spaces and newlines. Later chunking split the Arrhythmia row in Heart Surgery, leaving the Maze surgery description without its condition name and headers from the same row.
- **Root cause**: adding whitespace around `tr/td/th` does not preserve two-dimensional relationships. The subsequent Markdown chunker could not recognize the table and treated it as an ordinary long paragraph.
- **Fix**: convert headers, rows, and cells to valid Markdown. Keep paragraphs/lists within cells on one physical line, escape pipes, and preserve empty logical columns. A single full-width group header in Birth Control can be mapped unambiguously; complex spans, nested tables, and inconsistent column counts explicitly reject the topic. Regenerate all 1,016 documents and validation manifests after the fix before starting the production import.
- **Regression test**: [tests/test_medical_corpus.py](tests/test_medical_corpus.py) verifies that Arrhythmia, pacemaker, and Maze share one child chunk with headers, and covers empty headers, grouping colspan, and rejection of complex spans. Dataset size counts distinct topic IDs, not inflated totals of table rows or chunks.
- **Limitations**: the converter supports only table structures that can be mapped unambiguously; documents it cannot reliably interpret require separate review. Preserving structure does not mean medical facts have received professional review.

## 55. SSE execution bypassed the router's normalized question

- **Found**: 2026-09-08, while adding intent recognition and RAG chunk display to the frontend, comparing POST/SSE execution entries revealed that the rewrite displayed by streaming was not used for actual execution.
- **Root cause**: POST passed plan.task to the Leader, while SSE _stream_leader_steps still passed the original task. Initial RAG queries and the current model question therefore differed by interface.
- **Fix**: both SSE and POST use plan.task. The routing event shows the original question, normalized question, model classification, and actual execution route; history still stores original user input. The first process event is sent after successful user-message persistence, retaining the guarantee that disconnects do not lose the question.
- **Regression test**: tests/test_process_trace.py checks matching actual RAG queries/model inputs across both interfaces, disabled rewriting, direct upgrades, and fallback paths. tests/test_server_conversation.py and tests/test_stream_lifetime.py continue covering disconnects after the first event, failed conversation writes, and admission release.
- **Limitations**: process diagnostics have count/size bounds and are display-only, with no additional model calls and no replacement for fact checking. Reloading a conversation does not restore historical process cards.

## 56. Text deduplication could skip parser or source-location changes

- **Found**: 2026-09-08, while integrating PDF/image/audio parsing, existing ingestion idempotency compared normalized text, document version, and chunker version but ignored the existing parser_version.
- **Root cause**: identical text can come from updated OCR, different page locations, or different parsing models; a body hash alone cannot identify a parsed artifact.
- **Fix**: add ingest_parsed, determining idempotency from parser version and a fingerprint containing the original-file hash, source locations, and parsing configuration. Service URLs/models are retained only as hashes, and API keys do not participate in identity. Random asset/block IDs do not cause unnecessary rebuilds. Ordinary text ingestion remains compatible.
- **Regression test**: test_same_text_republishes_when_parser_or_source_structure_changes in tests/test_parsed_ingestion.py, plus configuration-fingerprint tests in tests/test_remote_parsing.py.
- **Limitations**: CLI publication does not refresh in-memory indexes in other running processes and now explicitly requests a service restart. Multiprocess hot publication still requires later coordination.

## 57. The new parsing CLI could echo sensitive embedding-provider exception details

- **Found**: independent review used synthetic secrets to simulate embedding construction/indexing failures during publication. The CLI's SystemExit(str(exc)) echoed provider exceptions verbatim.
- **Root cause**: redaction covered image/audio HTTP adapters but not existing embedding adapters or exceptions raised during resource closure.
- **Fix**: return stable messages at the publication boundary, omitting provider details. Failure to close embeddings still allows database closure to be attempted, without falsely promising that failure always occurred before publication.
- **Regression test**: test_publication_errors_never_echo_provider_credentials in tests/test_rag_parsing_cli.py covers construction, indexing, and closure exceptions.

## 58. The long-trajectory experiment confused reference record count with successful reference count

- **Found**: a long-trajectory trial was rejected by reference-library validation before any model call.
- **Root cause**: the new script incorrectly required all 20 records to be strict successes, while the frozen library contained 20 records with 15 strict successes; the remaining records retained their original failure scores.
- **Fix**: validate record completeness separately from retrieval eligibility. Preserve original scores, include only successful references in drafter prompts, and state coverage limitations in the report.
- **Regression test**: tests/test_smc_long_experiment.py covers the real frozen library, insufficient counts, duplicate IDs, test-set contamination, and no successful references.

## 59. Cancelling a draft in virtual time must not release its model lane early

- **Found**: inspecting cancellation boundaries in the long-tool simulator revealed that a paid, unfinished drafting-model request could virtually overlap the next draft request.
- **Root cause**: branch cancellation discarded results without retaining occupancy of the same model lane until the request's virtual completion.
- **Fix**: actor and drafter separately track their next available times. Cancellation neither refunds real tokens already spent nor releases a running virtual request early.
- **Regression test**: test_cancelled_draft_request_still_occupies_its_model_lane verifies that a 100-second draft request cannot overlap a new request arriving after 31 seconds on the same lane.

## 60. Identical in-flight draft actions were discarded and reexecuted (v1 policy boundary)

- **Found**: first-action offline alignment in long trajectories was highly consistent, but runtime anchors were zero. In one case, the drafter led by about 0.154 seconds while its tool still needed nearly 30 seconds, so the ready-only policy discarded it.
- **Root cause**: the read-only ready queue had no in-flight tool handles. A different prediction and an identical prediction still in progress used the same cancellation/reexecution path. This is an explicit v1 policy limitation, not evidence that the original paper's theory is incorrect.
- **Improvement**: add a separate v2 simulator that permits bounded waiting and reuse for safe matching actions/arguments/state, while retaining fallback for state changes, timeouts, and tool errors. Preserve v1 source, results, and the production executor. Reports explicitly distinguish ready hits, in-flight reuse, and macro skips.
- **Cost control**: stop launching drafts after repeated observations of small local time savings and high drafting-model costs. Read only virtually completed usage; already started calls still settle in full.
- **Regression test**: tests/test_smc_inflight.py checks three tool calls instead of six, no early observation, timeout/state-change/budget fallback, disabling low-benefit drafting, and retaining real macros. tests/test_smc_inflight_report.py excludes state-only pairing and self-validating macros.
- **Limitations**: waiting generally saves only the lead time, not the whole tool duration; extra model calls still incur real charges. This variant does not claim line-by-line reproduction of the authors' implementation.

## 61. The Skill executor wrapper hid underlying processes awaiting cleanup

- **Found**: 2026-09-08, inspection of executor ownership after cancellation while combining SkillToolExecution and BoundedToolExecution for the generalist fallback with all task tools.
- **Root cause**: the Skill wrapper forwarded only execute. The orchestrator saw the outer executor and could not query or continue cleaning underlying residual processes, potentially declaring them stopped and releasing capacity too soon. Skill reads also lacked Worker control checks before and after actions.
- **Fix**: forward has_pending_cleanup, cleanup_pending, and explicit validation for non-Skill tools. Skills continue activating in their own ExecutionContext while checking deadline/cancel.
- **Regression test**: tests/test_skill_runtime.py covers cleanup-state forwarding, strict tool policies, and cancellation boundaries. tests/test_server_generalist.py verifies actual local tool processes composed with the Skill executor and independent activation state.

## 62. Memory retrieval could not promptly respond to Worker cancellation while waiting for locks

- **Found**: 2026-09-08, inspection of shared-state calls while adding memory_search to the fallback Worker found retrieval stages and shared locks still operating without a Worker deadline.
- **Root cause**: recall did not check control signals between embedding, vector-index, and record-read stages. Index dimension checks, scans, and repository touch_if_active used ordinary blocking locks.
- **Fix**: check control signals between stages and for each record; use cancellable execution_lock for relevant locks. Existing providers continue propagating remaining time through retry adapters.
- **Regression test**: tests/test_memory_execution_control.py verifies no continued execution after cancellation at each stage, and that lock waits in the index, in-memory repository, and SQLite repository end on cancellation or deadline.
- **Limitations**: native SQLite I/O already in progress retains the existing finite busy timeout. Threads are not falsely promised forced termination, and Workers retain capacity until actual return. Custom embedding/index/repository implementations still need their own bounded I/O.


## 63. Model environment settings were documented but ignored

- **Found**: 2026-09-10, tracing model construction after a request to configure model names through `.env`.
- **Root cause**: `OpenAILLM` hardcoded its chat and embedding defaults even though `.env.example` advertised `OPENAI_MODEL` and `OPENAI_EMBED_MODEL`. DeepSeek and Bailian chat constructors also lacked environment defaults. Server tiers only passed YAML model names, and the automatic fast tier discarded an explicitly configured fast model name.
- **Fix**: honor provider-specific model environment defaults while preserving explicit constructor arguments. Add `REACT_MODEL` and `FAST_MODEL` overrides above YAML model names; blank environment values retain existing defaults. An automatic fast tier with its own model name reuses the ReAct provider and endpoint, while an unnamed fast tier still delegates to the ReAct factory. Document precedence and restart requirements, and preserve existing local credentials/settings.
- **Regression tests**: `tests/test_llm_model_env.py` checks provider defaults, explicit precedence, whitespace, provider isolation, and fake SDK requests. `tests/test_server_model_env.py` checks independent tier overrides, automatic fast inheritance, Worker selection, custom endpoint/key preservation, and unchanged immutable configuration.
- **Limitations**: model names do not select a provider, enable real API access, or validate provider availability. Local `.env` edits require a server restart; no live model calls are needed for these regression tests.


## 64. Truncated delegation output was reported as a successful final answer

- **Found**: 2026-09-10, the user saw only "I'll dispatch both analyst Workers in parallel now." The original run `2ab94c87` under root `9169619de9d3` logged one model call, exactly 256 completion tokens, zero tool calls, zero Workers, and `success=true`. Historical logs did not preserve the provider finish reason, so truncation in that particular response cannot be proven retrospectively.
- **Root cause**: server model factories did not configure a completion ceiling, so the budget ledger's default 256-token output reserve became the actual provider `max_tokens`. The native stream adapter only emitted buffered tool calls on `finish_reason=tool_calls` and discarded terminal metadata; a `length` response could leave only its dispatch preamble. Synchronous adapters also discarded the finish reason. ReAct interpreted a response without tool calls as a successful final answer.
- **Reproduction**: a separate offline Python debugger replayed a preamble plus partial `spawn_subagent` arguments and `finish_reason=length`. At the final-answer branch, the normalized response contained the exact preamble, an empty tool list, 256 completion tokens, and no terminal metadata. The running server debug session was left untouched.
- **Fix**: configure and validate `models.*.max_output_tokens` (4096 by default), preserving root/Worker budget adaptation. Carry finish reasons through normalized responses and streaming terminal events, log them, and reject truncated, filtered, or incomplete completions before dispatch or final-answer acceptance. Native streams ending without a terminal reason or with leftover uncommitted tool fragments are incomplete. Strengthen the Leader prompt to distinguish dispatch preambles from actual calls.
- **Regression tests**: `tests/test_model_completion.py` covers the original truncated-preamble pattern, synchronous partial calls with potential side effects, visible SSE failures, missing terminal events, content filtering, invalid output limits, and successful dispatch/collection of two real analyst Workers using a fake streaming provider and the configured output budget. `tests/test_provider_token_budget.py` verifies terminal metadata and usage ordering for all native adapters.
- **Limitations**: the configured ceiling does not guarantee a model will choose delegation or that every output fits. A normal provider `stop` remains a protocol completion signal, not proof of task correctness. This fix does not turn arbitrary prose into executable tool calls or automatically replay external side effects. Historical logs and corpus data are unchanged; no real model call was used for reproduction or validation.


## 65. Process cleanup tests could read an empty PID readiness file

- **Found**: 2026-09-10, full regression for model completion handling passed 1555 cases but `test_timeout_also_terminates_tool_descendants` intermittently failed with `int("")`. Its isolated rerun passed.
- **Root cause**: test helpers created the PID path before writing the PID, while the parent used file existence as its readiness signal. The reader could observe the empty file between creation and completion; no process termination assertion had run yet.
- **Fix**: both blocking-process helpers write and close a sibling pending file before atomically publishing the PID path. Production Job execution and timeout behavior are unchanged.
- **Regression coverage**: the existing timeout, descendant termination, cancellation, and runner cleanup tests retain their original process-liveness assertions and timeout budgets.

## 66. Compact empty table cells silently stop structured row chunking

- **Found**: 2026-09-11, an offline table ingestion audit with 100 following rows. Both `||20|y|` and `|Beta|20||` caused later embedding inputs to omit their table header. Equivalent cells with separating spaces retained table structure.
- **Root cause**: `_table_cells()` uses `line.strip().strip("|")`, which removes all edge pipes, including delimiters representing empty cells. The resulting cell-count mismatch ends the table loop; subsequent rows become ordinary paragraph chunks. Validation checks source offsets, not table coverage, and emits no warning. A short tail may merge back into the first table chunk, obscuring the problem in tiny fixtures.
- **Fix**: v4 uses an escape-aware scanner that removes at most one syntactic delimiter from either end. Small tables remain intact, large tables use row groups, and column-count anomalies produce explicit warnings while retaining subsequent rows. Both prior expected failures are now ordinary passing regressions in `tests/test_rag_table_audit.py`; `tests/test_rag_tables.py` covers escape parity, table boundaries, source coverage, lexical value lookup, and bounded evidence.
- **Migration**: the chunker version is now `medical-parent-child-v4`. Reindex imported documents from their governed sources; existing v2/v3 persisted chunks are not rewritten in place.

## 67. Unicode normalization can turn table cell content into a delimiter

- **Found**: 2026-09-11, a Markdown cell containing `A｜B` followed by 100 rows caused later embedding inputs to lose the header, with no ingestion warning.
- **Root cause**: whole-document NFKC normalization converts the literal fullwidth pipe into ASCII `|` before Markdown recognition. The apparent row width changes, ending structured table parsing. Offset validation succeeds against the normalized representation and cannot detect the semantic change from the original file.
- **Fix**: preserve pipe-bearing source lines before NFKC normalization, including lines whose fullwidth pipes would become ASCII delimiters. Ordinary non-pipe prose retains NFKC. Source offsets still refer to the canonical document without inserted escape characters. The former expected failure now passes; additional coverage checks normalization idempotence and literal fullwidth backslashes.
- **Limitations**: pipe-bearing prose also retains its Unicode spelling as a conservative syntax-preservation policy. Original binary assets and PDF coordinates remain in parsing provenance. The v4 upgrade requires reingestion; no real model call or production database write was used for these tests.


## 68. The generic parsing contract could not call native PaddleOCR Jobs

- **Found**: 2026-09-11, testing the configured image API and a replacement PaddleOCR-VL model on the supplied two-column table screenshot.
- **Root cause**: `http_json` expected a synchronous `/parse` response with normalized blocks. PaddleOCR instead requires a Jobs submission, polling, and JSONL result download. There was also no browser upload route despite the parser interface supporting images.
- **Fix**: add the explicit `paddleocr` adapter with environment-selected model and image options, bounded submission/poll/result waits, safe result downloads, source provenance, and HTML table conversion. Reject malformed/merged tables instead of silently dropping cells. Preserve a known remote job ID on deadline or network timeout, and never automatically resubmit. Add `/api/ocr` and an editable upload preview in the served playground; draft insertion and corpus publication remain separate.
- **Regression tests**: `tests/test_paddle_parsing.py` covers both provider payload formats, auth separation, deadline behavior, bad result URLs, size limits, options, and malformed tables. `tests/test_image_upload.py` covers limits, sanitized failures, job IDs, disconnects, and executor submission failure without leaking capacity. `web/tests/playground.test.cjs` checks preview acceptance, safe text handling, and failure/draft behavior.
- **Live validation**: with orientation classification and unwarping disabled, this sample recovered 16/16 normalized cells and one complete table chunk. Default preprocessing still omitted a column in a separate run; the adapter cannot infer that omitted content from a syntactically valid result. See `docs/image-table-vl-2026-09-11.md` for measured outcomes and limits. No production corpus was changed.


## 69. The image preview imposed a fixed timeout independent of OCR configuration

- **Found**: while adding a YAML OCR timeout on 2026-09-11, the browser upload handler still aborted every request after 240 seconds. Increasing the backend timeout could therefore leave a successful remote job with a failed frontend preview.
- **Fix**: define validated `ocr.timeout_seconds` in `config/agent.yaml`, defaulting to 180 seconds. The server passes its startup snapshot into uploaded-image parsing; the CLI loads the same YAML setting. Image parsers receive this deadline independently of the legacy PDF/audio/upload-body timeout. The browser lets the backend return its result or timeout without a second fixed cutoff.
- **Regression tests**: `tests/test_parsing_config.py` verifies actual HTTP timeout propagation, independent audio limits, invalid values, defaults, and explicit snapshots. `tests/test_paddle_parsing.py` checks that a short YAML deadline stops a pending job despite a long legacy environment timeout. `tests/test_image_upload.py` checks the server snapshot. `web/tests/playground.test.cjs` advances a fake clock past the former four-minute cutoff and still accepts the eventual preview.
- **Limits**: this is a local parsing deadline, not remote job cancellation or forced thread termination. Server YAML edits require a restart; proxy or platform HTTP timeouts remain external deployment settings.

## 70. Memory conflicts had no governed current view or durable review path

- **Found**: 2026-09-11, the memory integration test deliberately retained contradictory remembered facts as simultaneous ACTIVE rows; write-time deduplication only compared content hashes. Pending storage permissions lived only in the manager, and no conflict-review UI existed.
- **Root cause**: extraction, storage permission, and current-fact reconciliation were not separate phases. Whole-record supersession used separate writes, `confirmed=True` bypassed policy SKIP, and access/index updates could make old evidence appear recently updated.
- **Fix**: journal approved atomic evidence before consolidation, compare scoped facts with observation/evidence metadata, retain uncertain decisions for review, and apply replacements with repository-owned version checks and transactions. Keep storage permission separate from replacement approval. Only explicitly selected complete records are replaced; unrelated semantic neighbors remain active. Read and embedding timestamps no longer advance factual evidence time. Physical purge also removes the deleted record's evidence.
- **Regression tests**: `test_memory_extraction.py`, `test_memory_consolidation.py`, `test_memory_repository_consolidation.py`, and `test_memory_pipeline.py` cover false provenance, temporal confusion, partial batches, compound records, stale approvals, concurrent commits, restart recovery, TTL uniqueness, and index failures. Server and playground tests cover actual confirmation routes and explicit replacement selection.
- **Limits**: semantic classification remains model-dependent; legacy compound records need review. The existing completion hook runs both phases and can add latency. Unconfirmed sensitive storage permissions remain process-local. See `docs/memory-consolidation.md` for scope and configuration.

## 71. Protected RAG paragraphs can pass chunk validation but fail downstream budgets

- **Found**: 2026-09-11, an offline long-paragraph audit using in-memory repositories and fake embeddings. With title `Long` and source `"## Dosage\n剂量：" + "甲" * 2650 + "；只按医嘱使用。"`, the full embedding input is 8,056 UTF-8 bytes and publishes, but the full evidence context is 8,292 bytes and the only child is omitted. At 2,700 repeated characters, ingestion fails before any embedding input is sent and marks the document `FAILED`.
- **Root cause**: protected paragraphs bypass the chunker's 400-token grouping limit, while embedding and answer assembly enforce separate 8,192-byte default guards on different rendered inputs. Chunk validation emits only a warning. Titles and section paths are also excluded from the child token count, allowing a 94-approximate-token body with a long heading to produce a 12,452-byte embedding input without a validation warning.
- **Fix (2026-09-12)**: v5 uses bounded continuous prose cores even when medical markers appear, counts the complete embedding input including metadata, and rejects an exhausted prefix budget before publication. Same-parent neighboring cores form separately budgeted answer windows without repeated embedding text. Table row atomicity remains intact.
- **Regression tests**: `test_rag_chunking_windows.py` covers long protected prose, input limits, and early metadata rejection. `test_rag_long_text.py` checks long text through real ingestion with fake embeddings and A/B context delivery through the agent. See `docs/rag-long-text-v5.md` for measurements.
- **Limits**: a complete answer window can still exceed a smaller answer budget and is explicitly omitted; omission no longer preserves a sufficient status. Neighbor windows do not prove distant semantic completeness. Persisted pre-v5 chunks require reingestion.

## 72. Budgeted evidence omission can retain an unsupported sufficient status

- **Found**: 2026-09-11, combine the oversized-but-indexable evidence from #71 with a short unrelated passage in a `sufficient` bundle. The formatter drops the relevant block, retains the unrelated passage, and still emits `Evidence status: sufficient`, plus an omission notice.
- **Root cause**: `format_evidence_context()` downgrades status only when all evidence is omitted. It preserves the original status whenever any block remains, without checking the coverage of selected evidence. Retrieval traces are created before this selection.
- **Fix (2026-09-12)**: `assemble_evidence_context()` returns actual source windows and selected/omitted core IDs. Any omission changes `sufficient` to `insufficient`, while preserving known conflict/stale states. Initial and tool retrievals emit one trace after assembly with separately bounded actual delivery details.
- **Regression tests**: `test_rag_long_text.py` verifies a long relevant window cannot be replaced by an isolated core or a sufficient unrelated short passage. `test_rag_context_windows.py` covers conflict preservation and actual adapter delivery. `test_rag_delivery_trace.py` bounds source windows and metadata under the existing trace cap.

## 73. Ordinary RAG chunk validation does not detect a missing child

- **Found**: 2026-09-11, `"## Text\n" + "甲乙丙丁" * 5000` produces 50 complete children. Removing `children[20]`, covering normalized source interval `[8008:8408]`, still yields `valid=True`, no errors, and no warnings.
- **Root cause**: validation checks each ordinary child's source slice and parent bounds independently. Only table children receive a complete coverage check, so an absent ordinary child is invisible to validation. No source loss was observed in normal generation of this fixture.
- **Fix (2026-09-12)**: v5 core slices partition the entire normalized parent, including internal whitespace. Validation checks continuity, order, exact source text, token counts, and the declared immediate-neighbor window. Context overlap is stored separately from core coverage; existing table checks remain unchanged.
- **Regression tests**: `test_rag_chunking_windows.py` rejects removed, duplicated, shifted, and malformed-window chunks and checks exact reconstruction for multilingual, unpunctuated, code, and whitespace-heavy parents. Legacy chunks lacking the new coverage marker remain readable without claiming the v5 invariant.

## 74. Interim omission overhead could reject a complete context that fit

- **Found**: 2026-09-12, review of v5 assembly using two hits whose neighbor windows overlap completely. The full merged answer fit an exact character-count budget, but greedy single-hit trials included an omission notice and rejected both hits.
- **Root cause**: admission charged temporary metadata before complete source-window deduplication. A later merge would remove the notice, but rejected candidates never reached that state.
- **Fix**: assemble and budget the complete merged result first. Use retrieval-order whole-window selection only when complete delivery cannot fit. Always validate the final rendered text with citations and notices.
- **Regression test**: `test_complete_merged_window_fits_without_an_interim_omission_notice` requires identical complete delivery at its exact measured budget.

## 75. Splitting could separate a population mention from a filtered answer core

- **Found**: 2026-09-12, v5 split `"儿童" + "甲" * 398 + "关键证据乙。"` into two cores. The answer core matched an unfiltered query but disappeared with the pediatric filter because only the preceding core contained the population mention.
- **Root cause**: retrieval filtering used only the core's keyword tags, before neighboring text was assembled. Context expansion cannot recover an already-filtered candidate.
- **Fix**: save population mention tags for the same bounded neighbor window and include those tags in v5 plain-core retrieval filtering. The window does not extend to the entire parent. These tags represent mentions, including exclusions, and do not determine clinical eligibility.
- **Regression tests**: `test_rag_chunking_windows.py` checks localized tags, and `test_population_mention_across_cut_does_not_filter_out_the_answer_core` verifies filtered retrieval and delivered source context.

## 76. Equal text hashes could collapse distinct RAG sources

- **Found**: 2026-09-12, source-window integration review. Both single-query and parallel-query merging deduplicated by body hash, so identical words in different source documents or positions could lose their independent source identity.
- **Fix**: deduplicate retrieved hits by chunk identity. Merge displayed windows only when their verified intervals overlap within the same document and parent; retain different source documents and their citations.
- **Regression test**: `test_identical_words_from_distinct_documents_keep_both_sources` verifies both retrieved IDs, two source windows, and distinct consecutive citations. Existing parallel-query and table regressions continue to pass.

## 77. A partial rebuild-manifest write could hide the original failure

- **Found**: 2026-09-12, independent review of the new parent-based corpus exporter before final delivery.
- **Root cause**: a failed JSON write could leave the fixed, exclusively created `.manifest.tmp` behind. Recording the failure then attempted to create the same file, raising `FileExistsError` instead of preserving the original error.
- **Fix**: use a unique temporary path for each atomic manifest replacement and clean up only the file created by that call. Preserve the original exception even if recording the failure also fails.
- **Regression test**: `test_partial_manifest_write_cannot_mask_original_error` injects a partial initial write and checks both successful and failed attempts to persist the failure manifest. Original source bytes remain unchanged.

## 78. Shared HTTP agent state had no authenticated ownership boundary

- **Found**: 2026-09-12, while preparing per-user execution sandboxes. The web endpoints accepted requests without account identity, conversation IDs directly selected shared storage, memory used one `web-ui` subject, and Jobs/checkpoints had no account ownership checks.
- **Fix**: add administrator-provisioned accounts, scrypt passwords, revocable hashed cookie sessions, atomic SQLite quotas/session limits, and bounded password work. Bind authenticated identity through ASGI/SSE and capture scoped Worker handles. Namespace conversations and memory, authorize Jobs and checkpoints, reject stale-tab identities, and clear private UI on account changes. Shared-corpus publication stays with the local CLI. Host-access tools are excluded from authenticated registries until execution sandboxes exist.
- **Regression tests**: `test_auth.py`, `test_users_cli.py`, and `test_server_auth.py` cover simultaneous provisioning, separate SQLite connections, persistence, session revocation/expiry, quota races, cancellation capacity, actual concurrent runs, SSE identity, and denied cross-account reads/cancellation/resume. Playground regressions cover account-scoped caches and late private responses.
- **Limits**: legacy unowned data is retained without automatic assignment. CubeSandbox was added subsequently; see `docs/cubesandbox.md` for deployment and ephemeral-workspace limits. Docker/WASM backends are not implemented.

## 79. Retrieval hydrated every chunk and complete document before filtering

- **Found**: 2026-09-12, read-only profiling of the active 3863-child corpus. One BM25 or dense query issued 7726 SELECT statements, repeatedly decoding complete document bodies. Dense scoring also iterated through individual NumPy vectors and sorted all results in Python.
- **Fix**: SQLite FTS5 postings replace the default full lexical scan. Lightweight source-triggered metadata projections apply authoritative status and filters before TopK. Dense search uses Faiss C++ normalized exact inner product with native ID selection and revalidates the returned IDs. HTTP and ingestion/rebuild CLIs select the same backend factories. Original implementations remain available for comparison.
- **Regression tests**: `test_rag_fts.py`, `test_rag_backends.py`, `test_faiss_store.py`, and shared vector-store contracts cover multilingual/numeric tokens, table bodies, status transitions, staged publication, filters before TopK, exact vector order/ties, and cancellation. Reproducible real-corpus measurements and ranking-overlap limits are in `docs/performance-2026-09-12.md`.
- **Limits**: FTS5 uses a different BM25 IDF floor and k1, so lexical rank order is not identical. Native calls cannot be interrupted midway by a Python event. Faiss indexes are rebuilt from authoritative storage and are local to a process; this is not a distributed vector service.

## 80. Vendor sandbox transport defaults did not enforce the harness's deadline contract

- **Found**: 2026-09-12, implementation review of CubeSandbox SDK 0.7.0. Its management requests omit network timeouts; its proxy-IP transport drops HTTP timeout extensions; automatic data redirects could forward custom authentication headers. SDK-style snake_case network arguments are also different from direct REST camelCase fields.
- **Fix**: a pinned adapter issues bounded management requests, preserves proxy timeouts, rejects redirects and oversized/compressed responses, sends the documented REST network policy, and validates template allocation before execution. The manager enforces an account lease and overall deadline, requests whole-VM destruction, and retains capacity until deletion is confirmed. Definitive creation rejection differs from an uncertain timed-out creation; cleanup errors cannot prevent worker completion notification.
- **Regression tests**: `test_cube_provider.py` validates real SDK parsing with a fake transport. `test_sandbox.py` covers SQLite quota races, stale completions, cancellation, late creation, failed deletion, and rejected creation. `test_server_sandbox.py` verifies real ASGI authentication and captured Worker ownership.
- **Limits**: fake-provider tests do not validate a deployed hypervisor. `python -m app.sandbox_smoke` performs the separate real-cluster check after deployment configuration exists.

## 81. Disconnecting an HTTP caller did not cancel its foreground tool execution

- **Found**: 2026-09-13, a user reported tools continuing after the HTTP connection ended. Controlled ASGI disconnect tests reproduced missing request cancellation and a queued stream returning before its admission waiter exited.
- **Root cause**: routes had no request-owned `ExecutionControl`; cancelling `asyncio.to_thread` waiters could leave the underlying work running. Streams drained threads for capacity safety but did not signal them to stop. Workers inherited only a deadline, not parent cancellation. The router could swallow control signals as classifier failures, and the Leader's local tools still used in-process execution.
- **Fix**: observe transport disconnects and send failures in a bounded ASGI receive pump, signal cancellation before cancelling async work, and retain ownership through thread/process cleanup. Carry parent control into Workers, stop queued admission and polling/backoff waits, preserve router control signals, and isolate explicitly process-safe Leader tools with a validated `leader.tool_timeout_seconds`. Preserve the existing durable Job lifecycle and checkpoint ownership rules.
- **Regression tests**: `test_request_cancellation.py` verifies actual ASGI disconnects, quiet SSE under both response protocol versions, request isolation, queue cleanup, repeated cancellation, complete request-body delivery, and real process termination without delayed writes through the production Leader wiring. `test_leader_tool_execution.py` guards identity-based isolation and configuration validation; `test_worker_cleanup.py` keeps admission occupied through temporary OS cleanup failures. Existing checkpoint and stream tests now require owned drainage.
- **Limits**: cooperative synchronous adapters stop at checkpoints or I/O timeouts; arbitrary in-process/native work cannot be forcibly interrupted. Cancellation does not undo completed external effects. Persistent Leader process cleanup failure retains the request slot. See `docs/request-cancellation.md` for foreground/background scope and remote-provider boundaries.

## 82. Refreshing the page lost the only way to discover unfinished requests

- **Found**: 2026-09-13, the user reported that recovery depended on run IDs held by the current frontend page. Ordinary requests cancelled by disconnect had no discoverable task record.
- **Root cause**: checkpoints were stored only after suspension, there was no authenticated listing endpoint, and storage fell back to memory when Jobs were disabled. The playground had no manual recovery workflow.
- **Fix**: persist account-owned request metadata before execution, add indexed cursor-based discovery, and keep request identity stable across suspension. Distinguish resumable snapshots from stopped requests that require review and restart. Preserve executor claims through uncertain cleanup; finish runtime cleanup before publishing a stream's resumable checkpoint. Migrate legacy ownership only through the existing auth registry. Add Disconnect, explicit Fetch/Refresh/Load more, Resume, Review and restart, and interrupted-record Dismiss controls with stale-account/request guards.
- **Regression tests**: `test_checkpoint_discovery.py` covers both stores, SQLite reopen/schema migration, owner filtering, pagination, and claim races. `test_server_recovery.py` verifies authenticated endpoints, disconnect lifecycle, cleanup ownership, and no automatic model calls. Cancellation, checkpoint, stream, and playground regressions check integration.
- **Limits**: server crashes or unknown execution outcomes need operator reconciliation; old claims never expire into automatic replay. Restarting an interrupted task can repeat prior side effects, so the user must review and send it explicitly. Durable Jobs and sandbox workspace lifetime remain independent. See `docs/run-recovery.md`.

## 83. Dictionary recovery and review could lose pending work or accept a redefined key

- **Found**: 2026-09-14, independent review and fault-injection tests of the semantic fact-key dictionary before delivery.
- **Root cause**: dictionary repair cleared its retry flag before reading records, so interruption lost the pending repair. Manual conflict resolution bypassed the dictionary definition check. A dictionary read inside the consolidator fallback boundary could turn an unavailable schema check into an automatic ADD.
- **Fix**: restore the repair flag on interruption, revalidate the scoped key definition immediately before applying a proposal, and keep dictionary read failures outside automatic consolidation fallback. Approved evidence remains EXTRACTED for retry; a key occupied by a different definition requires dismissal and fresh extraction.
- **Regression tests**: `test_interrupted_dictionary_repair_keeps_the_pending_write_retriable`, `test_consent_cannot_force_a_pending_fact_into_a_key_whose_definition_changed`, and `test_dictionary_lookup_failure_leaves_approved_evidence_for_retry_instead_of_adding_it` in `test_memory_dictionary_pipeline.py`.

## 84. Separate dictionary publication allowed two committed meanings for one key

- **Found**: 2026-09-14, review of the new dictionary followed by controlled concurrent writes and manual conflict resolutions. Two project scopes could both pass the definition lookup and commit different meanings for the same user's key before cache publication chose only one.
- **Root cause**: a process-local coordinator lock and a pre-commit lookup did not protect the shared definition identity across independent managers or parallel review paths. Definitions were published after the memory transaction, even though they constrain fact identity across project scopes. Review also found that a duplicate payload could erase its old description, and a newly defined record could differ from the approved candidate's content/value.
- **Fix**: keep authoritative definitions in the memory repository. Check and insert the definition in the same lock/SQLite transaction as current records and proposal status. Conflicting writers leave the old facts intact and retain pending evidence. Bind newly defined records to the approved candidate, preserve duplicate definitions, and make the separate dictionary file a replaceable vector cache. Import older cache entries only under the authoritative meaning checks; fail at setup when a custom repository lacks the required definition interface.
- **Regression tests**: `test_memory_definition_transactions.py` covers independent SQLite writers, rollback, duplicate/update payload checks, legacy compatibility, and ownership. `test_two_managers_cannot_commit_different_meanings_for_one_cross_project_key` and `test_concurrent_reviews_cannot_bypass_atomic_dictionary_identity` cover the manager entry points; `test_cache_publication_failure_does_not_hide_a_committed_key_meaning` verifies cache-failure recovery.
- **Limits**: this enforces one definition per scoped key, not semantic equivalence across differently named keys. Naming and prompt constraints do not prove correct model classification or fully prevent personal information in definitions; definition revision and privacy-deletion lifecycles remain separate work.

## 85. Fixed memory scores looked like calculated confidence and importance

- **Found**: 2026-09-14, the user reported unchanged 100% confidence and 70% importance. Inspection confirmed that both extraction paths assigned constants, not evaluated scores.
- **Root cause**: numeric placeholders were persisted as public candidate/record fields despite not controlling storage or consolidation. Importance still influenced summary ordering, so simply deleting the declarations would break that path. Old JSON records and nested proposal candidates also passed the retired fields directly into their constructors.
- **Fix**: remove the numeric fields and assignments, sort summaries by pin protection and observation time, and ignore only the two exact legacy JSON attributes when reading old data. Preserve evidence categories and all existing safety rules. Provide an explicit, backed-up, atomic migration that verifies unchanged facts, proposals, other columns, and unrelated tables before committing.
- **Regression tests**: `test_memory_score_cleanup.py` covers fresh serialization, all legacy states, metadata preservation, evidence-based decisions, recovery, and summary ordering. `test_memory_score_migration.py` covers dry runs, exact-path cleanup, backup safety, idempotence, and rollback without real services or user data.
- **Compatibility**: existing SQLite data remains readable without eager rewriting. SDK callers must remove the retired constructor arguments. Backups retain the original JSON for recovery; only the configured memory database is migrated.

## 86. Reviewed experience could be withdrawn after context validation but before model execution

- **Found**: 2026-09-16, deterministic execution-boundary tests while adding feedback-based experience. Withdrawing or replacing a published lesson after THINK_STARTED still allowed a model call with the old context.
- **Root cause**: providers were validated during context management, before the graph yielded its thought-start event. That event gives consumers time to change durable approval before the driver performs the pending model effect.
- **Fix**: revalidate the unstripped model messages at both synchronous and native streaming CallModel boundaries. Turn a failed integrity check into the ordinary context_integrity stop rather than sending the stale context or silently upgrading its version.
- **Regression tests**: test_experience_execution.py::test_experience_changed_after_think_started_stops_before_actual_model_call covers withdrawal and edit/republication with synchronous, asynchronous-chat, and asynchronous-stream drivers.
- **Limits**: validation cannot recall a prompt already sent to a provider or undo earlier tool effects. This is a model-admission check, not a transaction spanning an external model request.

## 87. Manual reflection could outlive its HTTP caller and keep an owned client open

- **Found**: 2026-09-16, a controlled blocked-model/disconnect test during experience integration. Cancelling the reflection request left its worker without a request-owned parent control; a late model result could create a draft. The endpoint also constructed a client before checking its cached draft and capacity.
- **Root cause**: the foreground cancellation middleware recognized run, stream, and resume but not the new reflection endpoint. Client construction and ownership were outside the service's bounded reflection lifecycle.
- **Fix**: include only the exact feedback-reflection POST route in owned request cancellation, retain the worker until it drains, and reject cancelled results before storing drafts. Lazily construct a model only after cache/capacity/input checks, close service-owned model clients on success or failure, and retain caller ownership of injected shared models. Duplicate in-flight reflection for the same revision is rejected within the process.
- **Regression tests**: test_experience_execution.py::test_reflection_disconnect_cancels_and_drains_worker_without_saving_a_draft checks real ASGI disconnect signalling, no late draft, and capacity reuse. test_experience_service.py covers cached calls, duplicate in-flight calls, malformed output, client closure, and shared ownership.
- **Limits**: arbitrary synchronous providers remain cooperative and may need to reach their I/O timeout before the worker exits. Cancellation cannot refund a provider call or undo a draft committed before cancellation was observed. Cross-process idempotent storage does not prevent duplicate cross-process provider calls.

## 88. Run-limit failures had no persisted source that feedback could evaluate

- **Found**: 2026-09-16, the user reported missing feedback buttons after Run limit reached. Offline API tests reproduced HTTP 409 for incomplete outcome records; UI tests reproduced the missing card when an SSE run finished without an answer event.
- **Root cause**: feedback eligibility was equated with successful completion. Non-finished requests did not return an evaluable assistant ID, SSE usually stored only the question, and the UI attached controls only to answer cards. The direct SSE wrapper additionally discarded the underlying failure status and reported finished.
- **Fix**: persist a server-generated, linked execution-status message for budget, step, and model-output limits. Preserve completed=false, the original stop_reason, and failed run status; return its saved ID plus feedback_message on ordinary, SSE, and resumed paths. Render one visibly incomplete result with feedback controls, including history reloads. Keep arbitrary partial, cancelled, suspended, unlinked, and contradictory records ineligible. Bind the server's stop reason into feedback evidence, retain source_complete=false, and keep resulting drafts outside publication.
- **Regression tests**: test_experience_failure_feedback.py covers eligibility, immutable outcome evidence, client spoofing, legacy JSON compatibility, and publication guards. test_server_limit_feedback.py covers all response routes, direct failure propagation, save-before-ID behavior, source pairing, and exclusion of private partial model output. Playground tests cover no-answer completion, reload, resumed fallback suppression, exact record IDs, account/disconnect isolation, and literal diagnostic rendering.
- **Limits**: this collects a verified execution status, not a verified repair or full execution trace. Old failed runs without a persisted outcome are not guessed or backfilled. Existing runtime budgets and model limits are unchanged.

## 89. Concurrent Windows workspace creation could falsely fail its path boundary check

- **Found**: 2026-09-17, concurrent preparation tests while implementing persistent local sandbox files; live PDB inspection confirmed the differing resolved path representations.
- **Root cause**: Windows `Path.resolve()` could retain an extended-length path prefix when a directory appeared during resolution, making equivalent parent paths compare unequal. Publishing a marker through an empty exclusive file would also expose incomplete contents to concurrent readers.
- **Fix**: normalize only Windows extended path prefixes before comparing resolved owner boundaries. Write and flush a complete marker to an exclusive temporary file, then publish it with a non-overwriting hard link. Continue rejecting junctions, symbolic links, and cross-owner case aliases.
- **Regression tests**: `test_windows_extended_resolution_prefix_preserves_owner_identity` and `test_concurrent_preparation_publishes_one_complete_marker` in `tests/test_sandbox_files.py`.


## 90. Attachment sidecar failure could return paths from an already deleted VM

- **Found**: 2026-09-17, failure injection with the real SandboxManager and reference provider during multipart attachment review. The original upload succeeded, writing its extracted-text sidecar raised a transport error, and the manager deleted the VM while the route still returned an attachment receipt.
- **Root cause**: a broad sidecar exception handler treated infrastructure failures like ordinary guest errors. In ephemeral mode this advertised an original file that no longer existed.
- **Fix**: propagate storage and cancellation exceptions to abort the request. Only a returned guest error can degrade to an extraction warning without a sidecar path. Keep original-file persistence independent from whether the current request succeeded.
- **Regression tests**: `tests/test_attachments.py` covers real-manager VM deletion, retained local bytes with a failed request, and cancellation propagation.

## 91. Invalid multipart message options were validated after saving files

- **Found**: 2026-09-17, actual multipart requests with malformed lesson versions or an oversized lesson scenario returned 422 after creating a workspace and writing the original file.
- **Root cause**: multipart syntax and file types were checked before storage, but message-option semantics were only checked in the later stream setup.
- **Fix**: run the shared stream field validation after bounded form parsing and before storage, text extraction, or worker submission. Keep dynamic experience approval checks at their existing execution boundary.
- **Regression tests**: `tests/test_server_attachments.py` rejects malformed message options without creating a sandbox, extracting text, or calling a model.


## 92. Attachment extension lookup could accept inherited object properties

- **Found**: 2026-09-17, frontend upload review reproduced acceptance of a file named `report.__proto__` or `report.constructor` when its browser MIME type was empty.
- **Root cause**: the extension allowlist used a normal JavaScript object and a truthiness lookup, which included inherited properties.
- **Fix**: require an own property with `Object.hasOwn` before resolving the MIME type. The server's separate extension, MIME, and signature checks already rejected these files.
- **Regression tests**: `web/tests/playground.test.cjs` checks both inherited-property names alongside the ordinary file limits and validation paths.


## 93. Delegation smoke fixture left no margin for Windows process startup

- **Found**: 2026-09-17, the full HTTP regression run intermittently timed out a calculator Worker before the delegation fixture's expected success response. PDB and existing process events measured 1.88-1.94 seconds of startup against a two-second wait.
- **Fix**: allow ten seconds in this success-path test fixture while retaining the same child result assertions. Production timeouts and separate deadline/cancellation tests are unchanged.
- **Regression tests**: all three cases in `tests/test_server_delegation.py` pass with actual process-backed tool execution.

## 94. Documentation diagrams drifted from the reachable runtime paths

- **Found**: 2026-09-17, a diagram-to-code review and Mermaid parsing audit. The initial audit parsed 39 of 40 diagrams; the Skill flow failed because two sequence labels contained unescaped semicolons.
- **Root cause**: diagram copies retained earlier runtime behavior after implementation changes, and prose labels were not checked against Mermaid syntax. The RAG flow still claimed content-hash deduplication and child-only context, while several request, tool, delegation, and recovery branches had changed.
- **Fix**: replace the unescaped semicolons in the Skill sequence labels with commas. Describe RAG fusion by chunk identity and v5 neighboring source windows; only downgrade sufficient evidence when a whole window is omitted, preserving conflicting/stale states. Distinguish nonblocking delegation queries from waiting, route recoverable tool failures through reflection without an unconditional stop, and stop truncated model output before tool execution. Show explicit Skill prevalidation, JSON request admission release, and cancellation recovery through INTERRUPTED checkpoints. Rebuild the core-runtime PNG with an explicit facade and state graph, configured context providers, and tool execution boundaries; remove the implied automatic long-term recall and the obscured context heading. These are documentation corrections; runtime behavior is unchanged.
- **Verification**: all 40 Mermaid blocks pass parsing with Mermaid 11.12.0 and 11.17.2. All 27 unique definitions render successfully with Mermaid CLI 11.17.0 and a headless Edge browser. The 10 shared English diagrams match the README exactly. Rendered Skill and v5 RAG previews and the replacement core-runtime PNG were visually inspected, and `git diff --check` passes. Three existing offline regressions also passed during the audit: `test_identical_words_from_distinct_documents_keep_both_sources`, `test_initial_delivery_trace_matches_actual_expanded_prompt_once`, and `test_missing_budget_does_not_hide_an_existing_conflict_status` in `tests/test_rag_context_windows.py`. No runtime code was changed.

## 95. Sandbox file helpers can race their path containment check (open)

- **Status**: open; this audit did not change production code or claim a host escape.
- **Found**: 2026-09-17, canary-only tests against the real local CubeSandbox deployment. A guest background process swapped a workspace directory and a symbolic link while the actual file helper handled 60 reads: eight returned a marker below guest `/tmp`, 40 returned the in-scope marker, and 12 were rejected. Host and foreign-session canaries were not accessed. See `docs/sandbox-security-audit-2026-09-17.md` for measured limits and cleanup evidence.
- **Root cause**: `_guest_code` in `agent/sandbox/provider.py` separates `Path.resolve()` and the session-parent check from the later pathname-based `open()`. Another guest process can change an ancestor between those steps. Existing arbitrary Python execution already reaches guest `/tmp`, so the confirmed impact is the file helper's containment contract, not expanded Windows/WSL access.
- **Proposed fix**: use directory-descriptor-relative operations with containment enforced during resolution/open, and review parent creation, writes, and upload publication for the same race. A host or guest Python thread lock does not constrain independently spawned guest processes.
- **Required regression**: add a deterministic check/use interleaving case and a real-provider parent-swap stress check. Reads may reject the race but must never return the guest-external canary; include equivalent write and upload-publication checks. These regression tests and the fix remain outstanding.

## 96. Server compression thresholds had no compressor to invoke

- **Found**: 2026-09-17, tracing the configured compression threshold through the server factories. A regression using each real factory passed below the threshold but failed to shorten any content above it.
- **Root cause**: the Leader, researcher, analyst, and generalist factories passed `compress_at_fraction` while leaving `compressor=None`. The short-circuit guard skipped both the threshold check and extractive compression.
- **Fix**: construct a default `ContextCompressor` for each of those agents. Keep the existing threshold calculation and protected-message rules; the default compressor uses lexical scoring without model or embedding calls.
- **Regression tests**: `tests/test_server_compression.py::test_server_agents_apply_compression_threshold_and_preserve_protected_context` exercises all four factories above and below configured thresholds. It checks real assistant/tool content reduction, untouched system/user/protected messages, intact tool-call metadata, and an unchanged source transcript.
- **Limits**: the threshold still compares managed message-content token estimates with a fraction of the cumulative run budget, not the model context-window capacity. This wiring fix does not add special preservation rules for dates or numbers.

## 97. Answer citations could not resolve to saved delivery windows

- **Found**: 2026-09-21, tracing an answer's `[E1]` through retrieval formatting, streamed completion, history, and the backend-connected playground. The page displayed reranked chunks but did not resolve answer labels or retain their source mapping after reload.
- **Root cause**: the frontend ignored `delivery.source_windows`; assistant messages persisted only answer text. Retrieval rank is not a citation number, and Worker runs have independent numbering. Delivery windows also omitted parsing metadata for adjacent or merged text, so matched-child metadata alone could hide generated descriptions or show an incomplete page range.
- **Fix**: bind answer buttons only to a bounded, per-answer snapshot of Leader delivery windows. Carry the snapshot through JSON, SSE, resumed responses, saved messages, and Markdown export; exclude it from subsequent model context. Expand and focus the matching evidence window, retain independent retrieval ranks, and show missing, ambiguous, or truncated mappings explicitly. Preserve the complete window's available version, asset, extraction methods, and page range.
- **Regression tests**: `tests/test_citations.py` covers mapping, conflicts, malformed data, copying, and size limits. `tests/test_server_citations.py` covers real retrieval, JSON/SSE, suspended-run resume, SQLite history after corpus changes, Worker isolation, and exclusion from model context. RAG context-window tests cover neighboring generated descriptions across pages; playground tests cover answer scoping, safe rendering, navigation, history, and export. A local browser smoke verifies clicking a citation and recovering it after reload.
- **Limits**: snapshots are bounded to 128 sources and 512 KiB with visible truncation. Old answers without snapshots cannot be reconstructed reliably. A source link establishes provenance, not semantic support for the answer or a record of later context compression.

## 98. Tool selection and compression could use different user requirements

- **Found**: 2026-09-23, implementing supplemental instructions during an active run and checking both prompt consumers against a transcript containing session history, the current task, additions, and a runtime reflection prompt.
- **Root cause**: tool selection used the first user message, which could belong to an older conversation turn. Compression used the last user message, which could be a reflection prompt or only the newest addition. Neither represented the full current task.
- **Fix**: persist the original task and derive effective requirements from it plus the ordered, protected supplemental user messages. Both consumers use this same view. Checkpoints preserve the addition cursor and instruction version alongside the existing tool cursor.
- **Regression tests**: `tests/test_steering_loop.py::test_tool_selection_compression_and_window_keep_original_and_ordered_additions` checks history/reflection exclusion, combined relevance queries, and retained protected instructions. The same file exercises generation and finalization races, complete tool batches, budget refusal, native streaming delivery, and suspension/resume without replaying completed effects. `tests/test_steering.py` checks durable admission and completion across SQLite connections.

## 99. Streamed model admission performed blocking storage work on the event loop

- **Found**: 2026-10-01, static review of the native streaming `CallModel` path for Phase 1. Context revalidation can read the experience repository, and steering submission can wait for a SQLite write lock for up to 30 seconds.
- **Root cause**: `_aperform` called both synchronous helpers directly on the event loop. Steering marking also occurred after entering the model reservation's iteration scope, which marks the reservation dispatched before the provider starts.
- **Fix**: offload validation and steering marking through the cancellation-draining `run_in_thread`. Keep reservation acquisition on the loop, and perform marking inside the accounting guard but before entering the first iteration scope. Cancellation during the write waits for its worker and releases the undispatched reservation.
- **Regression tests**: `tests/test_steering_loop.py::test_stream_validation_and_steering_submission_do_not_block_the_event_loop` records both execution boundaries; `test_cancellation_during_steering_write_releases_undispatched_reservation` checks drained writes, unchanged token accounting, consistent steering cursor/receipt state, and no provider dispatch. Tests were written for lead execution, not run by the implementer.
- **Limits**: a submission receipt records the durable pre-call boundary, not proof of provider execution. A completed steering write is not rolled back on cancellation. Reservation estimation remains on the event loop because abandoning a worker-returned reservation could leak its ownership.

## 100. Provider retries ignored the server's Retry-After deadline

- **Found**: 2026-10-03, static review of `call_with_retry` during Phase 2 Batch A. The next attempt depended only on policy backoff, even when a 429 or 503 specified a longer wait.
- **Root cause**: provider response headers were never read, so a retry could repeat work before the provider permitted it.
- **Fix**: parse seconds, milliseconds, and HTTP dates; wait for both backoff and the provider deadline. Give up when that wait exceeds the total deadline or Retry-After cap. Gated callers also publish the cooldown to their shared tier.
- **Regression tests**: `tests/test_retry.py::test_retry_wait_never_shortens_provider_header`, `test_retry_after_beyond_cap_or_budget_stops_without_sleeping`, and `test_provider_retry_after_delays_other_callers_of_the_gate`. Written for lead execution; not run by the implementer.

## 101. Rate-limit timestamps could precede actual admission under contention

- **Found**: 2026-10-03, static review of the gateway rate limiter before switching its hit history to a deque.
- **Root cause**: callers sampled monotonic time before taking the lock. A delayed caller could append an older timestamp after a newer one, and its freshly admitted request could expire early.
- **Fix**: sample time under the same lock that prunes and appends hits. The resulting ordered deque can remove expired hits from its head without rebuilding the whole history.
- **Regression test**: `tests/test_gateway.py::test_rate_limiter_samples_time_under_lock_and_prunes_deque`. Written for lead execution; not run by the implementer.
