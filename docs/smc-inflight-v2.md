# Long trajectories v2: in-flight reuse and cost fallback

This is a separate engineering variant of the research simulator. It does not change the production ReAct/thread executor or overwrite v1 source and experiment records.
Both model roles use `deepseek-v4-flash`. Tools execute isolated sandbox logic immediately; duration and tool tokens are assumed ledger costs only.

## Changes

1. Tools have distinct running, ready, committed, and discarded states. After the actor confirms an in-flight tool with the same name, arguments, and starting state that is safe to speculate, the runner waits within a bound and reuses its result.
2. Wait timeout, actual action disagreement, state changes, and tool failure cause fallback. An unreturned model prediction is not a known action. Results stay out of model context until their virtual completion events.
3. Retrieve at most two successful references, retaining only action templates with slots rather than old tool observations or customer IDs. Current-task history is not truncated. Output limits are 128 for the drafter and 512 for the actor; the drafter is prompted to return one tool and no explanation per call.
4. After the first 6 actor tool decisions, stop launching drafts for this run if estimated local time savings are below 5% and the completed drafter/actor token ratio exceeds 0.75. Started work remains chargeable, and usable results can still be accepted.
5. Record first-action agreement, 2/4-step window agreement, ready hits, in-flight reuse, macro skips, and fallback reasons separately. Every control action in a scored window must be actor-confirmed, so a macro's own output cannot prove its correctness.

The gate thresholds are heuristics fixed before the pilot, not paper parameters or statistically optimal values.
Estimated time savings guide online fallback only; they do not measure actual counterfactual gains. The gate closes once per run and does not restart automatically.
For a 30-second tool, a draft that leads by only 0.15 seconds typically saves 0.15 seconds plus one duplicate tool charge when reused, rather than 30 seconds.
Without ready subsequent tools, there are no actual macro skips.

## Running

```powershell
python -m examples.smc_inflight_experiment
python -m examples.smc_inflight_experiment --report-only
```

Defaults: one 33-step long task × 0.1/30-second tools × sequential/sa/smc, totaling six conditions; each tool has an assumed cost of 10,000 tokens.
The overall real-model budget is 2.5 million tokens. Each condition allows at most 1.5 million tokens / 90 tool steps / 200 model calls / 600 seconds of actual runtime.
An already-issued request may take up to the adapter's additional 30-second timeout. Model usage follows server-reported usage; assumed tool tokens do not enter context.
The default output is `experiments/smc/long-inflight-v2-pilot/`. Saved conditions support resuming. Changed configuration/source requires a new directory; after a failure is saved, further paid calls stop.

An ablation with the gate disabled must use a new directory:

```powershell
python -m examples.smc_inflight_experiment --no-gate --output experiments/smc/long-inflight-v2-no-gate
```

This documents the command; it does not mean that ablation has run. Adding `--limit 5` substantially increases paid calls; inspect the small comparison first.

## Trajectory fields

| Location | Contents |
|---|---|
| `calls[]` | Complete model inputs/outputs, role, input-state hash, branch ID, real tokens, measured and virtual times |
| `tools[]` | Arguments, results, before/after state hashes, start/end times, final phase, commit status, actor confirmation request |
| `decisions[]` | Candidate tools when the actor returns, reuse/fallback reasons, wait and recovery times |
| `gate_events[]` | Drafting shutdown time, model usage completed by then, and local estimated time savings |
| `actions[]` | Complete trajectory actually committed to official state, distinguishing actor/anchor/macro sources |
| `summary.json` | Costs, paired single-step evidence, 2/4-step windows, and audits |

Runtime matching considers only returned predictions. Reports may pair late predictions retrospectively, but do not count them as successful runtime reuse.
Report pairing also requires identical non-system current-task history; identical state alone is insufficient to pair read-only steps.
Agreement is not business correctness. Business goals and strict workflow compliance are scored separately. A zero denominator means unmeasured, not 0% accuracy.

Virtual model latencies come from sequential API samples scheduled onto two virtual lanes; they do not test concurrent deployment throughput.
One run per condition on a single task supports exploratory judgments only. Cross-batch comparisons of old v1 and new v2 also mix in network, cache, and model-sampling changes.

## Tests

```powershell
python -m pytest tests/test_smc_inflight.py tests/test_smc_inflight_report.py tests/test_smc_virtual.py tests/test_smc_long_tasks.py tests/test_smc_long_experiment.py tests/test_speculation.py -q
```

New cases cover executing an identical action only once, withholding early results, timeout fallback, state changes during waits, action budgets, low-benefit shutdown, retaining valid macros, avoiding false macro counts for batched actions, and excluding self-confirmation from multi-step statistics.
