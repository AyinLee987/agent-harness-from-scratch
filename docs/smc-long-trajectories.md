# Long-trajectory experiment: real models and immediate simulated tools

Both model roles use `deepseek-v4-flash`. Tools operate in a local in-memory sandbox and immediately return short results,
without sleeping or accessing external business systems. Each call has an assumed default cost of **30 seconds and 10,000 tokens**.
These figures go only into the simulation ledger. They are not API usage, and no 10k-token text is added to the context.

## Running

Run from the project root, using `DEEPSEEK_API_KEY` from the existing `.env`:

```powershell
# Start with one sequential task
python -m examples.smc_long_experiment --limit 1 --modes sequential

# Five tasks × three modes; skip saved runs with the same configuration
python -m examples.smc_long_experiment

# Changed assumed costs require a new directory, separate from existing results
python -m examples.smc_long_experiment --tool-seconds 60 --tool-tokens 20000 --output experiments/smc/long-virtual-60s

# Regenerate the summary without calling the model
python -m examples.smc_long_experiment --report-only
```

Launch as a module (`-m`), rather than executing `examples/smc_long_experiment.py` directly.
For VS Code debugging, use `"module": "examples.smc_long_experiment"` in a named launch configuration
at the project root, rather than a single-file `program` entry.
Use `--help` to investigate imports without incurring model charges.

Run only one experiment process at a time. Each completed task/mode pair saves a full JSON record; changed source or cost settings prevent mixed runs.
Interrupting an unfinished pair may leave its incurred API costs out of the final file; rerunning is not a free retry.
An exception saves the result and stops further paid calls. Inspect the error before continuing.

## Task design

| Test task | Consecutive requests | Expected tool steps |
|---|---:|---:|
| Enable mobile data | 4 | 33 |
| Enable roaming | 4 | 33 |
| Unlock SIM | 5 | 46 |
| Buy a data package | 5 | 46 |
| Change plan | 6 | 55 |

Each task must complete every request in sequence, continuing after the first customer.
The model chooses business-tool calls; `finish_request` only checks and records completion, without fixing the problem for the model.
Scoring reports business completion and strict workflow success separately. Expected steps guide task design; actual counts come from model trajectories.
Customer, line, and device IDs differ from the old reference tasks. Consecutive action structures overlap with old trajectories, and the longest normalized overlap is saved.

The experiment reuses 20 frozen reference records and 10 macros from `experiments/smc/deepseek-v4-flash-v2/`.
Only the 15 strict successes are eligible for retrieval. The drafter receives at most two references per call; the actor receives no old trajectories.
None of the four old plan-change references passed strict scoring. This is a coverage gap in the existing library; old records are not relabeled for new results.
The five long test tasks are excluded from macro mining and reference prompts.

## Three ledgers

| Field | Meaning |
|---|---|
| `wall_seconds` | Actual simulator runtime, including real model requests |
| `usage.actor/drafter` | Actual API prompt/completion tokens, cached tokens, call counts, and latency |
| `simulated.elapsed_seconds` | Virtual end-to-end time derived from dependencies and result readiness |
| `simulated.tool_work_seconds` | Sum of assumed durations for all started tools; **not** parallel completion time |
| `simulated.tool_tokens` | Assumed tokens for all started tools, including discarded branches |
| `committed_tool_tokens` / `discarded_tool_tokens` | Two disjoint portions of simulated tool cost; do not add them to the total again |
| `simulated.drained_seconds` | Time when all started virtual requests have finished |

`tools[]` stores each tool's arguments, result, virtual start/completion times, assumed costs, actual stub duration, and commit status.
`calls[]` stores the inputs, outputs, usage, and timing of each real model call. All customers in the trajectories are synthetic.
Started work is charged in full, with no cancellation refund. Reusing a tool result does not charge it again.

## Timeline simulation and limitations

This is a **discrete-event simulator**; the program does not actually wait 30 seconds.
API requests are sampled sequentially in real time, then their measured latencies are placed on two virtual parallel lanes for the actor and drafter.
Tools finish immediately on isolated snapshots, but their observations and state become visible only after the corresponding virtual completion event.
Canceling a draft does not release a model lane before its request finishes.

The previous experiment's ready-only policy is retained: when the actor returns, only completed draft tools can be accepted; unfinished tools are not awaited as anchors.
SMC also needs consecutive actions in the ready queue that match a frozen macro. When tools are slow and the two model roles have similar speeds,
the queue may never become ready in time. SA/SMC failing to accelerate while spending more tokens is a valid result; macro hits are not manufactured.

The virtual model excludes model-service contention, cache changes, rate limits, and queueing. Virtual time therefore does not measure deployment latency,
and actual simulator runtime cannot establish deployed parallel throughput. Each task/mode runs once in this round; no statistical significance is claimed.
The full current-task history is retained, but assumed tool tokens do not enter the context. This tests long action chains, not long-text context pressure.

Per-pair limits: 90 committed tools, 200 model calls, 1.5 million real model tokens, and 600 seconds of actual runtime.
An already-issued request may take up to the adapter's additional 30-second timeout; no new request starts after a limit is reached.
The default whole-round limit is 12 million real model tokens. Prompt budgets reserve estimated usage; actual billing follows server-reported usage.

## Output and tests

Output directory: `experiments/smc/long-virtual-v1/`.
`report.md` contains the report, `summary.json` contains aggregates and audits, and `tests/` contains complete trajectories.
`config.json` stores source and reference-library hashes, `tasks.json` stores tasks, and `macros.json` stores frozen macros.

```powershell
python -m pytest tests/test_smc_virtual.py tests/test_smc_long_tasks.py tests/test_smc_long_experiment.py tests/test_speculation.py -q
```

Fake models in offline tests validate the simulator only; they do not replace a real model after an experiment fails.
