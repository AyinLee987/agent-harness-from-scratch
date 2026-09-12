# v5: a small Flash comparison with an actual 5-second sleep per actor call

This round asks whether real Flash drafting can save completion time through macro reuse when the actor is actually slower.
It does not replay historical answers: every model decision makes a new `deepseek-v4-flash` request. The production Leader is unchanged.

## Fixed settings

- The same long mobile-data support task, with four subrequests and a canonical trajectory of 33 tool actions; one sequential, one SA, and one SMC run.
- Fixed order: sequential → SA → SMC. One run per condition makes this a pilot, without a claim of statistical significance.
- Actor and drafter both use `deepseek-v4-flash`, temperature 0 and thinking disabled, with output limits of 512/128 respectively.
- After each actor API response returns, actually execute `time.sleep(5)` before delivering it to the scheduler, including the final-answer request.
- Actor and drafter requests run in two threads, with at most one request per role. The drafter continues pre-executing while the actor waits.
- Environment tools act immediately on isolated in-memory snapshots; observations are published only after a 0.1-second timer expires. Each tool records 10,000 simulated tokens, without injecting them into context.
- Draft depth is capped at 4 and the low-benefit gate is disabled. In-flight reuse and the 30-second wait cap are retained. SMC uses the old training macro library, without changes or recalibration based on this round.
- Compact references come only from existing successful training tasks; the full current-task history is retained.
- Per-condition limits: 90 official actions, 200 model requests, 600,000 model tokens, and 600 seconds of wall time. Whole-round limit: 1 million model tokens.
  Input budgeting relies on estimates. If provider-reported usage exceeds reservations, the limit may be exceeded and execution then stops. Simulated tool tokens are excluded from the API budget.
- Model clients disable automatic retries and set network timeouts. After stopping, no new requests start, but issued requests are awaited to account for all usage.

## Differences from v4

v4 fixed old responses and adjusted virtual completion events. This round makes real calls on two threads, with a real actor wait.
Actor responses do not enter the event queue until their sleep finishes. Branch state, tool observations, and macros are still published and committed only on the main scheduler thread.
Background model threads hold independent history snapshots and share a thread-safe token budget.

To reuse existing readiness probes and audits, logs retain the field names `virtual_start`, `virtual_end`, and `virtual_committed`.
In this round, however, they are monotonic wall-clock seconds relative to run start, not virtual time.
The scheduler waits only for short timers and collects thread results; its main loop does not sleep for 5 seconds.

## Reading time and token metrics

- `answer_wall_seconds`: actual time from start to official task completion, including actor sleep and tool-result release time.
- `drained_wall_seconds`: also includes waiting for all remaining issued model requests to finish so billing can be reconciled.
- Each request includes `api_start`, `api_returned`, `api_seconds`, `sleep_seconds`, `delivered_at`, and complete inputs/responses.
- `actor_sleep_total_seconds` sums the actor's waits. API work for the two roles overlaps, so adding their durations does not give completion time.
- `usage` is real provider-reported model usage, including issued requests that are discarded, unused, or unfinished when the task completes.
- `simulated.tool_tokens` is assumed tool cost, never actual model-provider usage.
- A network error without usage retains an unknown budget reservation rather than treating unknown usage as zero. Saving a failed condition stops further paid calls.

## Files and running

```powershell
python -m examples.smc_realtime_experiment
python -m examples.smc_realtime_experiment --report-only
python -m pytest tests/test_smc_realtime.py tests/test_smc_realtime_experiment.py -q
```

Results directory: `experiments/smc/long-realtime-sleep5-v5/`:

- `config.json` / `provenance.json`: fixed models, delays, budgets, source hashes, and input hashes.
- `task.json` / `macros.json` / `references.json`: task, frozen macro library, and actual reference templates.
- `tests/*.json`: complete trajectories, timelines, model usage, tools, and state audits for all three modes.
- `report.md` / `summary.json`: per-mode results and reproducible statistics.
- `run_state.json`: markers for starting/saving paid conditions. If the previous run left only a started marker, automatic rerun is prohibited until usage from unsaved requests is checked.

Old v1–v4 source and results remain unchanged. The new real-time runner only reuses their sandbox, acceptance policy, and audit interfaces.
Unit tests use short sleeps and local fake models to verify that sleeping does not block drafting, API intervals actually overlap, unfinished responses remain hidden, macros skip actions,
branches can disagree, budgets/deadlines are enforced, and usage from requests issued before the deadline is recovered afterward.

## Interpretation limits

This is a real concurrency experiment in a separate research runner, not end-to-end production Leader/Worker validation.
Flash with an artificial speed difference is not Pro: reasoning policies, accuracy, tokens, caching, and cost may differ.
Old macros are not recalibrated. Official segments committed by SMC cannot prove their own predictions correct; the report scores only independently actor-confirmed windows.
There is only one task, one run per mode, and a fixed order. API-server variation and caching may affect comparisons.
This round tests only 0.1-second tools, with no 30-second tool or long-text context test.
