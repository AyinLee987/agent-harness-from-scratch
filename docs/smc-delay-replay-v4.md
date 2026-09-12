# v4: simulate a slow actor and fast drafter using recorded trajectories

This offline scheduling experiment fixes model responses. It is not a new model evaluation and does not change the production Leader.
Inputs are three v3 SA trajectories for the same 33-step long task; all recorded models were `deepseek-v4-flash`.
It adds 0 model API calls and 0 real model tokens, with no actual sleep.

## Adding latency

Each actor request's simulated duration is its measured historical duration plus 0, 1, 2, or 4 seconds, including the final-answer request.
The drafter retains its historical duration. The same actor delay applies to sequential, SA, and SMC, rather than selectively slowing one mode.
Model and tool completion events are rescheduled. Results become available for decisions or commits only at their completion time.
When SMC skips an actor request, it also skips that request's added delay.

The experiment retains v3's short-tool setting: 0.1 seconds and 10,000 simulated tokens per tool, with immediate execution on isolated in-memory state.
This round does not rerun the 30-second tool condition or stress long-text context; the 10,000 simulated tokens are not injected into model context.

SA reuses only single-step draft results. SMC can also commit subsequent steps through the frozen macro library, skipping actor requests.
The low-benefit gate is disabled, draft depth is capped at 4, and in-flight reuse retains a maximum 30-second wait.
Each replay allows at most 90 official actions, 200 historical model requests, and an estimated historical-token budget of 1.5 million.

## Limits of recorded responses

`RecordedModel` in `examples/smc_delay_replay.py` has no network backend. Responses must come from the same source run and role,
matching both the environment-state fingerprint and normalized conversation. Tool-call IDs are normalized, and system-message insertion positions are ignored, while order and content are retained.
This explicitly assumes that position changes preserve the fixed response; it does not prove prompt equivalence for a real model.

An unrecorded context raises `ReplayGap`, saves the completed prefix, and stops that condition. Responses are neither borrowed across repeats/roles nor completed with a model call.
The token estimate sums historical usage for requests selected by the replay. It is not a new bill and cannot predict Pro tokens, caching, or pricing.
Issued requests count toward the budget even if unfinished or unused. Server contention, real concurrent queueing, and cache changes are not modeled.

Sequential mode also takes actor responses and latency from the corresponding SA source trajectory to preserve source pairing. Its baseline therefore differs from v3's independently measured mean.
SMC retains the old macro library, without creating or adjusting macros using test trajectories. Those macros have not been recalibrated for an actual slow-actor/fast-drafter pair.
Matching final states and actions shows only that replaying fixed trajectories preserves task results; it does not establish success rates after changing models.

## Results

30 of 36 conditions replayed completely. Source trajectory 2 lacks drafter contexts in nonzero-delay SA/SMC conditions, producing 6 data gaps.
The main comparison consistently uses source trajectories 1 and 3, which cover every condition, so means at different delays use the same samples.
These are two historical runs of one task, not two independent tasks, and cannot estimate generalization performance.

| Extra delay per actor request | Sequential simulated seconds | SA simulated seconds | SMC simulated seconds | Actor requests skipped by SMC |
|---:|---:|---:|---:|---:|
| 0 seconds | 33.34 | 31.60 | 31.36 | 0.5 |
| 1 second | 67.34 | 64.04 | 41.82 | 12 |
| 2 seconds | 101.34 | 98.04 | 63.82 | 12 |
| 4 seconds | 169.34 | 166.04 | 107.82 | 12 |

With 1 extra second per request, SMC reduces time by 37.9% versus sequential and 34.7% versus SA; actor calls fall from 34 to 22.
Historical model-token estimates are 114,048 for sequential, 240,494.5 for SA, and 198,422.5 for SMC. SMC still uses 74.0% more than sequential
and 17.5% less than SA. All complete conditions have 330,000 simulated tool tokens, which must remain separate from actual model usage.

This supports the mechanism that a speed difference can let drafting build a multi-step lead, giving macros an opportunity to skip slow actor calls.
It does not mean actively adding sleep makes a real system faster: SMC with 1 extra second takes 41.82 seconds, still slower than sequential without added delay at 33.34 seconds.
It simulates relative gains when the actor is already slow, covering only this task, recorded responses, and short tools. It does not identify an exact benefit threshold.

## Experimental actor and production Leader use different execution paths

The Leader in the current production source does have tools:

- `app/server.py::_build_leader_runtime` first copies ordinary `REGISTRY` tools into `leader_registry`,
  then registers `orchestrator.leader_tools()` and passes that registry to `ReActAgent`.
- `agent/multi_agent/tools.py::create_leader_tools` provides four delegation/management tools:
  `spawn_subagent`, `get_subagent_status`, `wait_subagents`, and `cancel_subagent`.
- This describes the current source's Leader construction path. It does not mean every route uses the Leader, nor verify the configuration of an already-running older process.

The actor in earlier experiments did not use this production entry point or call `spawn_subagent`:

1. Experiment scripts directly construct actor/drafter model adapters and sandbox environments.
2. `examples/smc_virtual.py::_model` passes `environment.schemas()` as the model's tools argument.
3. Historical real calls are issued by `examples/smc_experiment.py::ExperimentLLM` with `tool_choice="auto"`.
4. The model returns tool names and arguments. The experiment runner executes them through `environment.fork().execute(call)`;
   `agent/speculation/environment.py` forwards them to the project's tool dispatcher.
5. The experiment runner's `_launch` automatically starts draft branches. They are not production Workers delegated by the actor.

This round replaces model adapters with `RecordedModel` and makes no new API requests.
It is a separate mechanism experiment reusing the project's model/tool/budget contracts, not an end-to-end reproduction of the production Leader/Worker path.
Earlier use of "main agent" for both actor and Leader was imprecise. Production integration, worker-thread contention, cancellation propagation, and real concurrency overhead still require separate validation.

## Review and complete trajectories

```powershell
python -m examples.smc_delay_experiment
python -m examples.smc_delay_experiment --report-only
python -m pytest tests/test_smc_delay_replay.py tests/test_smc_delay_experiment.py -q
```

Saved conditions are not executed again. Changed input or source hashes require a new output directory. v1/v2/v3 code and results remain unchanged.

- [Findings and limitations](../experiments/smc/long-delay-replay-v4/findings.md)
- [Complete statistical report](../experiments/smc/long-delay-replay-v4/report.md)
- [Machine-readable summary](../experiments/smc/long-delay-replay-v4/summary.json)
- [Complete SMC trajectory with 1 extra second](../experiments/smc/long-delay-replay-v4/tests/long-mobile_data-sa-1-plus1-smc.json)

All three zero-delay SA replays exactly reproduce original actions, timelines, and token totals. All 13 audits pass.
The final states, action arguments, and observations of all 30 complete replays match their source trajectories. There are 13 new tests;
240 SMC, budget, Leader/Worker, and delegation regression tests passed in total.
