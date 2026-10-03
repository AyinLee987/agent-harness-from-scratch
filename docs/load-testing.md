# Measuring one server process

This tooling measures asynchronous admission, executor pressure, provider latency,
and read responsiveness in one Uvicorn process using SQLite. It adds no runtime
dependencies beyond the project's existing requirements. The commands below have
been reviewed against the CLI and configuration code; the implementer has not run
Python, tests, or the smoke load test. Results must come from a real run.

## Isolated Windows smoke run (PLAN §10.3)

Use a new PowerShell window at the repository root, with the project dependencies
already installed. This creates a temporary configuration; it does not edit
`config/agent.yaml` or `.env`. Every supported database path is redirected even for
disabled subsystems. Optional integrations are disabled so an existing `.env`
cannot contact real services during the mock run. Explicit process environment
values take precedence over `.env`.

```powershell
$smokePython = (Get-Command python).Source
$smokeDir = Join-Path $env:TEMP ('agent-smoke-' + [guid]::NewGuid().ToString('N').Substring(0, 8))
New-Item -ItemType Directory -Path $smokeDir | Out-Null
$smokeConfig = Join-Path $smokeDir 'agent.yaml'
@'
models:
  react:
    provider: mock_latency
  fast:
    provider: mock
auth:
  enabled: false
gateway:
  enabled: true
  max_concurrency: 4
  max_queue: 8
router:
  enabled: false
jobs:
  enabled: false
server:
  metrics_enabled: true
'@ | Set-Content -LiteralPath $smokeConfig -Encoding UTF8

$env:AGENT_CONFIG_PATH = $smokeConfig
$env:STORAGE_BACKEND = 'sqlite'
$env:MOCK_LLM_MIN_MS = '200'
$env:MOCK_LLM_MAX_MS = '800'
$env:MOCK_LLM_TOKEN_DELAY_MS = '20'
$env:MOCK_LLM_SEED = '17'
$env:MOCK_LLM_ERROR_RATE = '0'
$env:MOCK_LLM_ERROR_KIND = 'mixed'
$env:MOCK_LLM_RETRY_AFTER_SECONDS = '1'
$env:METRICS_ENABLED = '1'
$env:METRICS_TOKEN = 'local-smoke-token'
$env:PYTHONIOENCODING = 'utf-8'
$env:AGENT_LOG_PER_RUN = 'false'
$env:AGENT_LOG_DIR = Join-Path $smokeDir 'logs'
$env:AGENT_LOG_FILE = Join-Path $smokeDir 'agent.log'
foreach ($name in @('AUTH', 'SESSION', 'EXPERIENCE', 'CHECKPOINT', 'JOBS', 'SANDBOX',
                     'MEMORY', 'MEMORY_DICTIONARY', 'RAG', 'RAG_EMBEDDING_CACHE', 'STEERING')) {
    Set-Item -LiteralPath ('Env:' + $name + '_DB_PATH') -Value (Join-Path $smokeDir ($name.ToLower() + '.sqlite'))
}
foreach ($name in @('ENABLE_FETCH_MCP', 'ENABLE_RAG', 'ENABLE_LONG_TERM_MEMORY',
                     'ENABLE_SANDBOX', 'ENABLE_SKILLS', 'ENABLE_EXPERIENCE_MEMORY',
                     'ENABLE_LOCAL_FILE_TOOLS', 'ENABLE_LOCAL_CLI', 'ENABLE_TOOL_SCALING_KIT')) {
    Set-Item -LiteralPath ('Env:' + $name) -Value '0'
}

$smokeServer = Start-Process -FilePath $smokePython -ArgumentList @(
    '-m', 'uvicorn', 'app.server:app', '--host', '127.0.0.1', '--port', '8765'
) -WorkingDirectory (Get-Location).Path -WindowStyle Hidden -PassThru `
  -RedirectStandardOutput (Join-Path $smokeDir 'server.stdout.log') `
  -RedirectStandardError (Join-Path $smokeDir 'server.stderr.log')
try {
    $ready = $false
    for ($attempt = 0; $attempt -lt 60; $attempt++) {
        if ($smokeServer.HasExited) { throw "Server exited; inspect $smokeDir\server.stderr.log" }
        try {
            $health = Invoke-RestMethod 'http://127.0.0.1:8765/api/health' -TimeoutSec 1
            $ready = $true
            break
        } catch { Start-Sleep -Milliseconds 500 }
    }
    if (-not $ready) { throw "Server did not become ready; inspect $smokeDir\server.stderr.log" }
    & $smokePython scripts/loadtest.py --base-url http://127.0.0.1:8765 `
      --scenario mixed --concurrency 30 --duration 20 `
      --metrics-token local-smoke-token --output (Join-Path $smokeDir 'report.json')
    if ($LASTEXITCODE -ne 0) { throw 'Load tool setup failed' }
    Invoke-RestMethod 'http://127.0.0.1:8765/api/health'
    (Invoke-WebRequest 'http://127.0.0.1:8765/metrics' -UseBasicParsing `
      -Headers @{Authorization = 'Bearer local-smoke-token'}).Content |
      Set-Content -LiteralPath (Join-Path $smokeDir 'metrics.txt') -Encoding UTF8
} finally {
    if (-not $smokeServer.HasExited) {
        Stop-Process -Id $smokeServer.Id
        Wait-Process -Id $smokeServer.Id -ErrorAction SilentlyContinue
    }
    Remove-Item -LiteralPath $smokeConfig
    Write-Output "Report, databases, and logs retained in $smokeDir"
}
```

In a second PowerShell window **while the load command is running**, check that
health remains responsive:

```powershell
1..10 | ForEach-Object {
    Measure-Command { Invoke-RestMethod 'http://127.0.0.1:8765/api/health' -TimeoutSec 2 | Out-Null }
    Start-Sleep -Seconds 1
}
```

Expected acceptance evidence: `report.json` exists; reads p99 is below **1 second**;
the metrics diff has both `admitted` and `queue_full` admission outcomes; lag
histogram samples exist; health answers during the load. Queue-full 503s are
allowed, and the default rate limit can also produce 429s. Inspect errors by
scenario rather than judging the combined error percentage. The final requests
drain after the 20-second start window, so elapsed time can exceed 20 seconds.
`Stop-Process` forcibly terminates the test server on Windows; this smoke does not
prove graceful lifespan shutdown. The unit tests cover shutdown ownership.
Close the dedicated PowerShell window afterward to discard its environment overrides.

## Phase 2 smoke recipes (lead runs only)

Run each smoke in a fresh process and temporary directory using the Windows
recipe above, including all database redirects, disabled integrations, hidden
server launch, and cleanup. Replace its entire temporary YAML here-string with
these exact contents for **both Smoke A and Smoke B**:

```yaml
models:
  react:
    provider: mock_latency
    limits:
      rpm: 60
      max_inflight: 2
  fast:
    provider: mock
auth:
  enabled: false
gateway:
  enabled: true
  max_concurrency: 4
  max_queue: 8
router:
  enabled: false
jobs:
  enabled: false
server:
  metrics_enabled: true
```

Omitted provider limits use library defaults: TPM unlimited, admission wait 30 s,
breaker after five failures, open window 30 s, Retry-After cap 60 s, fallback output
estimate 1024 tokens. The temporary file replaces the checked-in YAML rather than
merging it; auth is disabled and the omitted per-user caps stay disabled.

Change only these fault environment values from the Phase 1 recipe, before
`Start-Process` (keep latency 200–800 ms, token delay 20 ms, seed 17, and
`MOCK_LLM_RETRY_AFTER_SECONDS=1`):

| Smoke | `MOCK_LLM_ERROR_RATE` | `MOCK_LLM_ERROR_KIND` | Load arguments |
| --- | --- | --- | --- |
| A: throttling (§8.2) | `0.2` | `mixed` (unchanged) | `--scenario mixed --concurrency 20 --duration 30` |
| B: breaker (§8.3) | `1.0` | `503` | `--scenario mixed --concurrency 20 --duration 20` |

Keep the load command's URL, metrics token, and temporary report path from Phase 1;
leave Retry-After handling enabled. Do not reuse a server between A and B: gates
retain buckets, cooldowns, and breaker state in the process.

For A, collect a positive `agent_provider_throttled_total` delta, dispatched
retryable attempts in the final metrics, no HTTP 500s, reads p99 below 1 s, and the
run/stream outcome split. For B, collect at least one
`agent_provider_breaker_transitions_total{tier="react",to="open"}` transition,
quick `app_failure` completions after opening, and reads p99 below 1 s. HTTP 503
gateway rejections are distinct from provider errors inside admitted HTTP 200
runs. Use final `metrics.txt` and logs for attempt counts and breaker timing;
the JSON diff includes provider throttles/transitions, but not attempt metrics.

Smoke A's counter evidence still needs measurement: a wait that eventually admits
does not increment the throttle counter, and seed 17 restarts its fault sequence
for each model instance. A configured 20% fault probability does not guarantee
20% observed failures across short runs. Preserve the recipe when reporting its
result; record any later tuning separately.

## Other scenarios and authenticated runs

With a running server, these are alternatives to the mixed smoke command:

```powershell
python scripts/loadtest.py --base-url http://127.0.0.1:8765 --scenario reads --concurrency 10 --duration 30 --metrics-token local-smoke-token
python scripts/loadtest.py --base-url http://127.0.0.1:8765 --scenario run --concurrency 20 --duration 60 --ramp 10 --metrics-token local-smoke-token
python scripts/loadtest.py --base-url http://127.0.0.1:8765 --scenario stream --concurrency 20 --duration 60 --task 'calculate 2 + 2' --metrics-token local-smoke-token
```

For an account-enabled server, append `--username YOUR_USERNAME --password YOUR_PASSWORD`
using an already provisioned test account. The script logs in once, reuses the
cookie, and sends `X-Requested-With: AgentPlayground` on every request. Credentials
are command-line arguments (visible to local process inspection) but are excluded
from reports. A failed login is reported to stderr; ensuing HTTP errors are still
measured. `--metrics-token` supplies the separate scrape credential.

`mixed` chooses 60% stream / 20% run / 20% reads using one seeded RNG per virtual
user (seed 1729 plus user index). Reads choose health, tools, or run history.
These are probabilities, not guaranteed exact proportions in a short run. Each
user waits for its current request before starting another. Ramp starts users
linearly within the duration; it does not add extra duration.

After an HTTP 429/503 with a valid `Retry-After`, that virtual user waits the
header's delay, capped at 30 seconds. Numeric seconds and HTTP dates are accepted;
malformed, negative, or non-finite numbers are ignored. Use
`--no-honor-retry-after` to disable this behavior for comparison with the historical
Phase 1 run. Backoff is outside request latency but inside elapsed time and RPS;
the final wait can extend the observation window. All virtual users share the one
logged-in account, so authenticated load also exercises that account's caps.

Each request has a 60-second HTTP operation timeout and a 120-second whole-request
ceiling; neither retries a failed request. SSE stops after the complete `event: done`
data payload or EOF; EOF without that terminal payload is an application failure.
Exit status is 0 even when measured requests fail, 1 for an unreachable server at
startup, and 2 for invalid arguments or an unwritable report location.

The mock is selected by `models.react.provider: mock_latency` in an
`AGENT_CONFIG_PATH` file; there is no provider-selection environment switch.
`MOCK_LLM_MIN_MS` / `MAX_MS` default to 2000 / 10000, `TOKEN_DELAY_MS` to 20,
and `SEED` is optional. Sync calls use cancellation-aware waits; streams use async
waits and approximately four-character pieces. Replies and token estimates match
`MockLLM`, without provider traffic. The budget wrapper validates its cap but does
not truncate canned replies; it declares `supports_output_shrink=False`.

`MOCK_LLM_ERROR_RATE` defaults to 0 (range 0–1);
`MOCK_LLM_ERROR_KIND` defaults to `mixed` (`429`, `503`, or `mixed`);
`MOCK_LLM_RETRY_AFTER_SECONDS` defaults to 1 (finite, non-negative) and is attached
to simulated 429s. Mixed faults alternate 429/503 per failure. Seeded fault draws
are deterministic per model instance, not a global request sequence; the server
constructs models per runtime. Sync attempts use the configured retry policy and
respect its attempt timeout. Streaming faults occur before the first chunk and
are not retried within the stream. Rate 1 with kind 503 exercises the breaker.

## Provider quotas and account fairness

`models.<tier>.limits` is independent of the run's cumulative token budget.
`rpm`, `tpm`, and `max_inflight` accept positive integers or `null` (unlimited);
both library and checked-in defaults are unlimited. Buckets start full, refill
continuously, and allow a one-minute burst, not a strict rolling-minute ceiling.
Divide provider account quotas by the tiers sharing them and by server processes.
Gates are process-local; there is no distributed coordination or model fallback.
Named/explicit fast resolution uses the fast gate even if its endpoint came from
react; unnamed auto fast resolution shares the react gate. `mock` and embedding/RAG
endpoints are ungated.

Admission checks deadline, breaker, shared cooldown, RPM, TPM, and in-flight
capacity atomically. TPM reserves serialized-input estimates plus the effective
output cap (fallback `default_output_tokens: 1024`), settles known usage, retains
dispatched estimates when usage is unknown, and refunds undispatched estimates.
Higher actual usage creates debt. An estimate exceeding TPM capacity requires a
full bucket and may itself create debt. These estimates are not billing totals.

Defaults are `max_wait_seconds: 30`, `breaker_failures: 5`,
`breaker_open_seconds: 30`, and `max_retry_after_seconds: 60`.
Retryable 5xx/transport failures count toward opening; success resets the streak;
429, permanent rejection, and cancellation are neutral. The next acquisition
after the fixed open window closes the breaker; no half-open probe exists.
`breaker_failures: 0` disables it. Provider Retry-After publishes a tier cooldown;
a retry waits at least that delay or stops immediately when the delay exceeds
its remaining deadline/cap. The load tool's separate HTTP backoff cap is 30 s.

Checked-in `gateway.per_user_max_inflight: 4`, `per_user_rate_limit: 60`, and
`per_user_rate_window_seconds: 60` apply when auth and the gateway are enabled.
Library fallbacks have no user caps. The user lease counts queued and admitted
runs, is captured once, and is released with the global ticket; a later global
rejection still consumes the user rate hit. Rate/concurrency rejections return
429 with Retry-After rounded up to at least one second. Anonymous admissions skip
user limits. Tracking is capped at 10,000 users; saturation fails open for a new
subject, without evicting live entries. Health always reports `providers` and adds
aggregate `gateway.users` only when the gateway is enabled; no IDs are exposed.

## Report schema and interpretation

The JSON contains:

- `config`: base URL, scenario, concurrency, duration, ramp, task, RNG seed,
  whether login was requested, and `honor_retry_after`; no password, cookie, or scrape token.
- `elapsed_seconds`: request start window plus final drain, excluding health/login
  setup and metrics scrapes.
- `scenarios.run`, `.stream`, `.reads`: `count`, `errors_by_status` (HTTP status
  strings or exception class names), `rps`, `success_rps`, `outcomes`,
  `p50`, `p90`, `p95`, `p99`, `max`.
  Percentiles use linear interpolation and **seconds**; the terminal table uses
  milliseconds. RPS uses the entire elapsed window. Empty percentiles are `null`.
- `scenarios.stream.ttfb` and `.first_token`: `count` and the same percentile
  fields. TTFB is first nonempty body bytes (possibly metadata or a keepalive);
  first token is the first `event: token` field. Missing tokens are excluded, not
  treated as zero latency. HTTP status remains separate from application outcomes.
- `outcomes`: counts for `success`, `app_failure`, `rejected` (HTTP 429/503),
  `http_error` (other unsuccessful HTTP statuses), and `exception` (request or
  parser exception). Run/stream success requires HTTP 200 and JSON
  `stop_reason == "finished"` in the run body or complete SSE `done` event.
  Unfinished runs, missing/malformed terminal payloads, and early stream EOF are
  `app_failure`; read success is any 2xx. This checks completion, not answer quality.
  `success_rps` counts only successes over the same elapsed window as `rps`.
  `errors_by_status` preserves transport errors and therefore excludes HTTP 200
  application failures; inspect `outcomes` as well.
- `metrics.before`, `.after`, `.diff`: selected Prometheus sample keys including
  labels. Diff is after minus before for admission counters, lag count/sum, and
  storage-busy counters, `agent_provider_throttled_total`, and
  `agent_provider_breaker_transitions_total`. An unavailable or unauthorized scrape yields `null`, not
  fabricated zeros. A process restart invalidates counter differences.

Raw request records are kept in memory only while summarizing. Do not use this as
an unbounded soak-test recorder. The load generator and server sharing a machine
can compete for CPU; record machine and interpreter details beside any result.

## Metric glossary

Enable HTTP instrumentation, `/metrics`, and the lag monitor with
`server.metrics_enabled: true` or `METRICS_ENABLED=1` (`true`, `yes`, and `on` are
also accepted). Disabled means no scrape route, HTTP middleware, or lag task;
the other in-process instrumentation still records. `/metrics` is outside `/api/`
account authentication. Set `METRICS_TOKEN` to require `Authorization: Bearer ...`;
an unset/empty token makes the enabled endpoint public. Scrapes do not count as
HTTP requests in these metrics.

Histograms expose `_bucket{le}`, `_sum`, and `_count`; values are cumulative
within a process. Counters are also cumulative. Use deltas or rates between
scrapes, and do not sum per-process concurrency limits into a shared limit.

| Metric | Labels | Meaning and warning signs |
| --- | --- | --- |
| `agent_http_requests_total` | method, route, status | HTTP responses; route is a template or `unmatched`. Rising 429/503 means admission/storage pressure; uncaught exceptions use 500, no response start uses 0. |
| `agent_http_request_seconds` | method, route, status | Whole ASGI request including SSE body and cleanup. High read latency with low provider latency suggests local contention. |
| `agent_gateway_admissions_total` | outcome | `admitted`, `rate_limited`, `user_rate_limited`, `user_concurrency`, `queue_full`, `timeout`, `cancelled`. Sustained rejection means offered load exceeds capacity or configured quotas. |
| `agent_gateway_user_table_saturated_total` | none | New subjects admitted without user limits because the bounded tracking table is full. |
| `agent_provider_throttled_total` | tier, reason | Local admission rejections: `rpm`, `tpm`, `inflight`, `cooldown`; not upstream HTTP 429s. |
| `agent_provider_breaker_transitions_total` | tier, to | Circuit transitions to `open` or `closed`; repeated opens indicate provider failures. |
| `agent_provider_wait_seconds` | tier | Provider admission wait, including fast rejections; separate from gateway wait and attempt duration. |
| `agent_provider_<tier>_inflight` | none | Currently held provider permits for react/fast. |
| `agent_provider_<tier>_breaker_open` | none | 1 while breaker state is open, 0 when closed; expiry is applied at the next acquisition. |
| `agent_gateway_admission_wait_seconds` | outcome | Admission latency, separate from run duration. Rising waits indicate a full concurrency budget. |
| `agent_gateway_free_slots` | none | Available admission slots, sampled on scrape. Sustained zero means saturation. |
| `agent_gateway_queued` | none | Current queued admission records; approaching `max_queue` predicts immediate 503s. |
| `agent_executor_io_active_threads` | none | Busy default I/O workers; sustained configured maximum can delay short storage calls. |
| `agent_executor_io_queued_tasks` | none | I/O executor backlog; sustained growth means storage or cleanup contention. |
| `agent_executor_run_active_threads` | none | Busy foreground run workers; compare with `server.execution_threads`. |
| `agent_executor_run_queued_tasks` | none | Pending run effects/executions; sustained growth warrants checking pool sizing. |
| `agent_runs_in_flight` | endpoint | Admitted lifetimes (`run`, `stream`, `resume`), including cleanup and unstarted stream bodies. Should return to zero after drain. |
| `agent_run_duration_seconds` | endpoint, stop_reason | Admitted run lifetime excluding admission wait; includes failure/cancellation cleanup. Long cancelled durations suggest uncooperative I/O. |
| `agent_runtime_build_seconds` | endpoint | Leader runtime construction (`run`, `stream`, `resume`); high values expose remaining synchronous setup costs. |
| `agent_llm_attempt_seconds` | operation, outcome | Dispatched sync provider attempt time (`chat`, `embed`); outcomes `ok`, `retryable_error`, `permanent_error`, `deadline`. Does not include backoff or fictitious attempts rejected before dispatch. |
| `agent_llm_attempts_total` | operation, outcome | Same dispatched attempts; retries count individually. A raised execution deadline is `deadline`; transport timeouts remain `retryable_error`. |
| `agent_llm_tokens_total` | kind | Final reported prompt/completion usage from SDK chat/stream calls; stream usage counted once, latest valid block wins. Missing usage is not estimated here. |
| `agent_llm_stream_first_token_seconds` | none | Native SDK stream start through first text/tool delta. No sample for a stream with no such delta. |
| `agent_llm_stream_seconds` | outcome | Native SDK stream lifetime including cleanup: `ok`, `error`, `cancelled`. Early close before finish is cancelled. |
| `agent_event_loop_lag_seconds` | none | Histogram of loop wakeup lateness. Sustained tenths of a second indicate blocking work or CPU starvation. |
| `agent_event_loop_lag_last_seconds` | none | Most recent lag sample; spikes should be correlated with load and runtime construction. |
| `agent_storage_busy_total` | component | Existing storage-busy handlers returning 503, `auth` or `sandbox`; does not count every SQLite operation or all server 503s. |
| `agent_metrics_dropped_series_total` | none | New label sets rejected after a metric reaches 1000 series; any growth means lost observations/cardinality pressure. |

Ordinary histograms have bounds 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5,
1, 2.5, 5, 10, 30, 60, 120, 300 seconds and +Inf. Lag uses 0.001, 0.005,
0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5 and +Inf. A histogram cannot
recover an exact maximum: use sampled lag gauges for an observed maximum, or
report a histogram bucket bound explicitly. The JSON lag diff only gives count
and sum, allowing a mean, not a maximum.

SDK usage/native-stream metrics do not describe the latency mock, which avoids
provider requests, or arbitrary custom chat backends. The latency mock does emit
sync attempt metrics through `call_with_retry`, plus provider gate metrics when
gated. Mock load runs also produce HTTP, admission, executor, runtime, run, and lag
measurements.

## Baseline results (fill only after running)

Record the tested revision/worktree, Python version, hardware, configuration,
and report location.

**Smoke run, not a baseline (2026-10-01).** Uncommitted `refact` worktree on top
of `848bf49`, Python 3.14.7, local Windows 11 development machine, the Windows
smoke configuration above (`mock_latency` 200–800 ms, `max_concurrency: 4`,
`max_queue: 8`), `--scenario mixed --concurrency 30 --duration 20`.

| Commit/worktree | Scenario | Concurrency | p50 (ms) | p99 (ms) | Error % | Max observed loop lag (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| `refact` + uncommitted | reads | 30 (mixed) | 3.3 | 7.9 | 0 | not reported (mean 2.3 over 50 samples) |
| `refact` + uncommitted | run | 30 (mixed) | 104.6 | 3332.5 | 98.8 (503 queue_full, 429) | — |
| `refact` + uncommitted | stream | 30 (mixed) | 104.0 | 182.7 | 99.1 (503 queue_full, 429) | — |

All run/stream errors were gateway rejections (503 queue full or 429 rate limit);
no 5xx other than 503 occurred. Only 32 runs were admitted in 20 s with four
slots. That historical load-tool version retried rejected requests immediately
and ignored `Retry-After`, inflating error rates. The current tool backs off by
default; these historical rows are not Phase 2 results.

## Phase 2 results

Smoke runs, not baselines (2026-10-03): uncommitted `refact` worktree on top of
`848bf49`, Python 3.14.7, local Windows 11 development machine, the YAML above
(`rpm: 60`, `max_inflight: 2`, `max_concurrency: 4`, `max_queue: 8`), 20
virtual users, `--scenario mixed`.

| Smoke | Settings | Reads p99 (ms) | Run/stream outcomes | Success RPS (run / stream) | Provider waits / rejections | Breaker opens | HTTP 500 count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 30 s, `MOCK_LLM_ERROR_RATE=0.2`, `mixed`, no seed | 64.3 | run 9 success, 59 rejected; stream 21 success, 11 app_failure, 181 rejected | 0.2 / 0.5 | 82 waits (49.7 s total) / 0 | 0 | 0 |
| B | 20 s, `MOCK_LLM_ERROR_RATE=1.0`, `503`, seed 17 | 25.2 | run 276 app_failure, 41 rejected; stream 864 app_failure, 109 rejected | 0 / 0 | — / 0 | 1 | 0 |

- **A:** 4 retryable chat attempts (429/503) all recovered on retry; the 11 stream
  failures are single-attempt streams hitting an injected fault (streams are never
  retried). Most rejections are the deliberately small queue (`max_queue: 8`).
- **B:** after the breaker opened, runs ended as `llm_unavailable` in about 0.04 s
  (run) and 0.08 s (stream) on average instead of retrying; the load tool counts
  them as `app_failure`, not success.
- **Seed caveat:** the server builds a new `LatencyMockLLM` per request, so a fixed
  `MOCK_LLM_SEED` replays the same draws in every run. With seed 17 and a 0.2 rate
  the first draws all pass and an earlier Smoke A run injected no faults at all.
  Leave `MOCK_LLM_SEED` unset for partial error rates; a rate of `1.0` is
  deterministic either way.

## Remaining limits

Admission is process-local and begins after authentication and metadata writes.
Resumes admit before claiming: even a later 404/409 can consume a rate-limit
token and wait. The checked-in queue cap is 64; the library default is unbounded.
Worker executors and retained-worker cleanup are separate from foreground admission.

Stream context validation and steering writes run off-loop. Token reservation
remains on-loop so cancellation cannot lose an acquired ledger handle. Stream
runtime/direct-agent construction and pre-admission fast-model construction still
run on-loop. Lifespan pre-warms ReAct/fast sync SDK clients off-loop to reduce that
cost; async SDK cache misses construct off-loop too. Cold keys or failed pre-warm
can still create sync clients during runtime construction. Construction timing
does not measure every setup call.

SDK clients are shared only within a lifespan, with async clients confined to its
loop. Shutdown drains foreground work and closes stores before the client pool;
after a five-second retained-worker wait, sync clients stay open if those workers
may still use them. Async clients always close on their owner loop. No claim is
made that Python 3.10 execution was verified; `app/request_lifetime.py` still has
the pre-existing `Task.cancelling()` compatibility issue outside this plan's scope.
