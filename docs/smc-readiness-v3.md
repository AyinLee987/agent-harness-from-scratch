# v3: first test whether a multi-step lead can form

This round asks only whether continuous drafting with the same model can pre-execute several consecutive actions in time. It does not claim to reproduce the paper's speedup.
It retains v2's `deepseek-v4-flash`, task history, compact references, and 512/128 output limits, with the low-benefit gate disabled.
The old macro library is only a shadow candidate matcher: no macros are committed, so reliability estimates from the old configuration do not affect the official trajectory.

## Fixed experiment design

- One 33-step mobile-data task, with 3 sequential and 3 SA repeats, alternating mode order.
- Each tool has an assumed cost of 0.1 seconds and 10,000 tokens. Tools return immediately, without sleeping or artificially slowing the actor.
- Actor/drafter latencies are measured from real API requests; the simulator schedules sequential samples onto two virtual lanes.
- In-flight waits retain v2's 30-second cap. With this round's fixed 0.1-second tools, actual remaining waits are at most approximately 0.1 seconds.
- Per-condition limits: 90 actions, 200 model calls, 700,000 real tokens, and 600 seconds of actual runtime. Whole-round limit: 1.5 million real tokens.
- Unfinished/discarded model requests and tools still count toward their respective costs. An issued API request may take up to an additional 30-second timeout.

## Online observations

Record `readiness[]` at the actor response event, before accepting any tool result:

| Metric | Definition |
|---|---|
| `ready_depth` | Number of completed but uncommitted items in the current uncanceled branch queue |
| `valid_ready_depth` | Length of the ready prefix with a continuous state chain and safe tools, starting from current official state |
| `usable_two_step_lead` | The actor proposes exactly one tool action that exactly matches the first action of a valid prefix at least two steps long |
| `candidate_length` | Length of an old-macro candidate meeting anchor and depth requirements; still not committed |
| `future_checks` | Post-run comparison of each ready draft against subsequent actor-confirmed official actions/observations |

In-flight tool IDs are recorded but excluded from the ready queue. Unreturned model predictions are not read.
`future_checks` does not influence current-run model decisions or add model calls. It is a shadow audit at candidate events, not the paper's complete staged audit.
When no candidate exists, report a zero denominator rather than zero accuracy. First-action agreement also does not establish whole-macro correctness.

## Preregistered continuation conditions

Proceed to macro recalibration only if usable two-step events account for at least 5% of actor tool decisions, occur in at least two repeats, all tasks succeed, and all audits pass.
This threshold only controls further experimental spending; it is not a paper parameter or statistical-significance criterion.
If it is unmet, stop expanding tasks or adjusting macro thresholds. The conclusion is insufficient evidence under these settings, not proof that the model or paper can never yield speedup.

## Running and output

```powershell
python -m examples.smc_readiness_experiment
python -m examples.smc_readiness_experiment --report-only
```

Results are in `experiments/smc/long-readiness-v3/`. `config.json` freezes source files, thresholds, and old macro/reference-library hashes.
`tests/` stores six complete trajectories. `report.md` and `summary.json` report costs, readiness distributions, paired speed, and the calibration continuation decision.
Changed configuration or source requires a new directory. A saved failure blocks further paid requests so failures cannot be silently skipped.

v1/v2 source and results are not modified; neither are the production ReAct and thread executor.
This still does not measure concurrent deployment performance or long-text context pressure. Three repeats of one task cannot be treated as three independent tasks when assessing generalization.

## Validation

```powershell
python -m pytest tests/test_smc_readiness.py tests/test_smc_inflight.py tests/test_smc_inflight_report.py tests/test_smc_virtual.py -q
```

New tests verify that probes do not change virtual timelines, read-only candidates do not skip the actor, in-flight results are not ready, stale state does not count as a valid lead,
shadow audits detect suffix disagreement despite first-action agreement, and one favorable repeat cannot trigger the continuation condition.
