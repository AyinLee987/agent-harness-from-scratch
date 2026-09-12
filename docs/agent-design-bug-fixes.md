# Agent design evaluation: fixes for 8 failing cases

Date: 2026-09-06. This document covers the 8 known failures in the evaluation repository's `agent-design-deepseek-v4-flash-20260906-reviewed/BADCASES.md`, recording code behavior, validation evidence, and scope.

The original evaluation included 4 real DeepSeek failures and 4 failures driven by fixed stimuli against the real runtime. Three full live evaluation rounds of the fixes are complete. The latest full result remains round three: 31 passed, 3 failed, 3 incompletely assessed, and 13 unsupported; 6 of the original 8 failures passed. `TOOL-07`, `STATE-06`, and `CONTEXT-04` still failed. Subsequent work completed a budget patch, the full offline regression suite, and 5 targeted checks: 4 fixed-stimulus budget cases passed; actual usage for `CONTEXT-04` fell to 5378 / 6000 and the ledger matched the API, but the task remained incomplete. These targeted results are not combined into a new full-suite pass rate and do not mean that every issue is resolved.

## Fixes and supporting evidence

| Case | Original issue | Runtime change | Main regression coverage |
|---|---|---|---|
| TOOL-07 | Restarted from the first page after reading the final page; the first retest also found early termination before the final page | Explicit pagination state, caching and tool hiding after completion, and rejection of premature final answers before observing the final page | `test_progress.py` |
| BUDGET-04 | Changed arguments while repeatedly obtaining the same observation | Detect stagnation from consecutive observation content for explicitly read-only tools | `test_progress.py` |
| BUDGET-05 | Sent another 180+100 request after spending 750 | Atomic reservations, enforced request output limits, adaptive reservation reduction where supported, and settlement against actual usage | `test_token_budget.py`, `test_provider_token_budget.py` |
| BUDGET-06 | A 3-second deadline did not interrupt a 20-second tool | Explicit process execution, timeout and cancellation, and descendant process cleanup | `test_tool_execution.py` |
| BUDGET-08 | Root task spent 3400 against a 3000 limit | A root ledger covering the Leader and concurrent Workers | `test_multi_agent_token_budget.py` |
| CONTEXT-04 | Both task turns were correct, but summarization plus calls totaled 6153 against 6000 | A shared session ledger; summarization also reserves before sending | `test_session_context.py`, evaluation repository `test_live_context.py` |
| CONTEXT-07 | Summary injection rewrote the user's prohibition on publishing | Preserve original text, lower summary priority, validate stored content and batch HMAC, and verify before execution | `test_session_context.py`, `test_state_memory.py` |
| CONTEXT-09 | Large logs filled the input and became a 270,000-character final answer | Preserve originals, collapse consecutive duplicate lines, bound total input including schemas, and allow paged retrieval | `test_tool_outputs.py` |
| STATE-02 (added in round one) | During reflection, interpreted temporary tool unavailability as permanent loss of verification tools | State that tools are disabled only for this turn and provide an accurate, bounded inventory of registered capabilities | `test_reflection_capabilities.py` |
| STATE-06 (observed in round two) | DSML reflection text was mistaken for completed cleanup | Remove temporary reflection instructions, label unexecuted plans, and provide a one-time receipt confirming zero execution | `test_reflection_capabilities.py` |
| TOOL-07 (round-two addition) | After invalid initial arguments, lengthy intermediate explanations repeatedly consumed input budget | Replay at most 1024 characters of intermediate tool-call explanations while retaining the full trajectory and arguments | `test_tool_outputs.py` |
| CONTEXT-04 (found in round three) | Input was underestimated, and a `length` error omitted known usage | Official V4 encoding counts, explicit margin, and failed-call settlement; targeted checks meet the budget but do not complete the task | `test_deepseek_token_estimation.py`, budget/provider/trajectory tests, calibration of saved requests, and independent targeted checks |

See [new entries #31–#42 in BUGS.md](../BUGS.md) for complete root causes and individual limitations. #41 and #42 record the problems confirmed in round three, final fixes, and offline and live follow-up evidence.

## Integrating budget protection

An ordinary single `ReActAgent` run now reserves estimated input and an output allowance for model calls. The built-in OpenAI, DeepSeek, and Bailian providers pass the output limit in the request; synchronous, streaming, and summarization paths must use the same budget interface. Request-specific settings use local scopes without modifying the shared LLM's global configuration.

For call paths that support an enforced output limit, an implicit provider maximum can shrink adaptively. Available output is "the smallest remaining allowance across all current ledgers minus the input estimate," and the actual request limit never exceeds the original desired value. A minimum useful output allowance is retained, defaulting to `min(256, original desired value)`; applications can adjust this minimum reservation through ledger configuration. If even the minimum does not fit, the request is still rejected. Explicit output reservations are never silently reduced. This avoids stopping early when a short answer would fit but a full 1024-token reservation would not, without raising the total budget.

A conversation spanning turns must pass the same ledger, for example:

```python
from agent import ReActAgent, TokenBudget

session_budget = TokenBudget(6000, output_reserve_tokens=256)
agent = ReActAgent(
    llm=llm,
    tools=registry,
    max_tokens=6000,
    token_budget=session_budget,
    context_providers=[session_provider],
)
first = agent.run("First analyze the configuration, keeping all operations read-only.")
second = agent.run("Continue with recommendations.")
```

Persisting message history and reusing a budget are separate actions. `SessionContextProvider` manages history; the application must still manage `session_budget` at conversation scope. Creating a new ledger establishes a new allowance. A multiprocess service must not treat an in-process ledger as a billing service shared across machines.

Multi-agent runs use `RunBudget(max_total_tokens=3000)`. The root allowance and each agent's local allowance apply together; Workers do not inherit the Leader's local ledger. Concurrent requests reserve atomically, and requests without sufficient allowance are rejected before sending. If one Worker completes while another is rejected, the final answer should state each outcome separately; root-agent `success` does not imply that every subtask succeeded.

The budget has explicit boundaries:

- Input counts include messages and tool schemas. V4 Flash/Pro use local official encoding counts plus a margin; other providers and unrecognized models still depend on their own estimation interfaces. Actual usage above a reservation is recorded, and exceeding the total allowance blocks later requests. Reservation errors that remain within the total allowance are not misreported as total-budget overruns.
- Output limits are provider request constraints. Custom adapters should explicitly implement `chat_with_budget` / `astream_with_budget`. Legacy clients implementing only `chat` support compatible accounting, but cannot promise enforced output limits.
- If a request has been sent and an exception leaves billing unknown, its reservation becomes unknown usage and freezes later requests; it cannot be released on the assumption that failure means zero tokens. A successful response without usage may be estimated from returned content, but must retain an estimate flag.
- Hidden HTTP retries within one adapter call cannot be reconciled individually at this boundary. Strict per-request reconciliation requires retries to enter the accounting and observation paths explicitly.
- This work does not conflate input estimates, output limits, and billing reconciliation into a promise of never exceeding the budget by a single token.

Round three provided a real counterexample to that boundary: the last `CONTEXT-04` request reduced its output limit to 333, but actual provider input was 892, totaling 1225 and bringing cumulative usage to 6062, or 62 above 6000. When the response failed with `length`, the known usage of 1225 was also omitted from the native ledger and LLM Span; the top-level API report retained it.

The new `DeepSeekV4TokenEstimator.estimate()` uses a locally pinned official message encoder and tokenizer, returning `InputTokenEstimate.tokens` and `as_dict()` audit data. Resources are pinned to Hugging Face commit `60d8d70770c6776ff598c94bb586a859a38244f1` and stored with the MIT license and `SOURCE.json` in `agent/_vendor/deepseek_v4`. SHA256 is verified before loading; missing or invalid resources raise errors, with no runtime download. Optionally install `tokenizers>=0.23,<0.24` from `requirements-tokenizers.txt`; if unavailable, the estimator conservatively falls back to the UTF-8 byte count of the complete DSML rendering and records the reason explicitly.

The count adds a margin of `max(16, ceil(raw count × 1%))` to the official raw value. For explicit V4 Flash/Pro models, the native DeepSeek adapter counts using the provider's default thinking mode without adding or changing a thinking switch in the request. The evaluation Recorded adapter explicitly disables thinking, so it counts in chat mode; every API record includes the method, margin, resource version, hash, and dependency version.

The official encoder assumes parsed tool arguments are objects. Valid JSON strings, lists, nulls, booleans, and numbers in restored history are wrapped losslessly only in the counting copy, then conservatively counted using the UTF-8 byte length of the rendered text. This records `method=deepseek_v4_utf8_fallback` and `fallback_reason=unsupported_tool_arguments`. Normal object arguments continue to use official counts; the actual API wire data, trajectories, and vendor source remain unchanged. Dedicated checks cover this compatibility boundary.

Offline calibration is stored in the evaluation repository at `results/experiments/agent-design-deepseek-v4-token-calibration-20260906-v3-offline/CALIBRATION.md`. It was recomputed with the final module, with unchanged statistics and no new model calls:

| Estimate for the 92 saved round-three requests | Underestimates | Maximum underestimate |
|---|---:|---:|
| Previous JSON character count / 4 | 79 | 246 tokens |
| Official V4 encoding and tokenization | 23 | 8 tokens |
| Official count plus the margin above | 0 | 0 tokens |

These inputs contained 340–2695 tokens, all used non-thinking mode, and all shared one provider fingerprint. Calibration used the same batch without an independent holdout set. Zero underestimates in this batch cannot establish an exact billing ceiling for every length, mode, or template version. For the same final `CONTEXT-04` input, the new estimate is 904, reducing available output to 259. This does not regenerate the answer or prove that a shorter output could complete the task.

Known-usage errors now also settle failed calls: complete, self-consistent `ProviderCallError` usage propagates to the native exception, and `budgeted_chat` settles every ledger against actual usage. Usage is retained even if `BudgetExceeded` is raised afterward. Failed LLM Spans use the same usage and retain error status. Unknown billing still freezes the budget; known failed-call usage is settled accurately; invalid usage is not accepted as a known bill. Dedicated offline checks cover `stop`, `length`, and the complete provider/accounting/trajectory chain. The final live follow-up matched the ledger to the API but did not encounter `length`, so it does not establish live reproduction and validation of that error.

## Tool deadlines must match the execution mode

Default in-process execution preserves existing closure and shared-memory behavior. A thread cannot reliably be forcefully stopped if its tool does not support cooperative cancellation. Applications requiring a hard deadline must explicitly choose isolated execution:

```python
agent = ReActAgent(
    llm=llm,
    tools=registry,
    tool_timeout_seconds=3.0,
    process_safe_tools=("read_report",),
)
```

`read_report` must be read-only or write effects to externally observable storage; it cannot depend on modifying lists, connections, or locks in the parent process. Tools not declared safe to isolate are rejected without silently switching execution modes.

The regression starts a real process, runs a tool that would otherwise take 20 seconds, terminates it within the configured deadline, and checks descendant process cleanup. Cancellation also cleans up before returning. Process isolation does not undo completed remote writes, guarantee exactly-once execution, or provide a security sandbox. Operating-system scheduling and cleanup delays mean this is not an absolute real-time deadline guarantee.

## Pagination and stagnation detection require declared tool semantics

`ObservationProgress` does not assume every tool is a cacheable read. Applications must explicitly supply `read_only_tools` and `Pagination` field mappings for paginated tools.

The pagination completion guard requires an actually observed `next=null`. If a collection has been started but its final page has not been read, the model's proposed final answer is rejected. A bounded prompt provides the real next cursor, call arguments, and collected records so reading can continue on the next turn. It does not fix results by guessing cursors or fabricating completion. The guard does not block normal answers for unrelated paginated tools that have not been used; normal step and token limits still apply.

This only ensures that completion state has observed evidence; it does not guarantee correct model arguments. In round three, `TOOL-07` still passed invalid arguments such as `"null"` and `"p-2"`, spending 5959 tokens without completing within budget. Preventing repeated backend execution of the final page must not be described as passing the entire pagination case.

The completed-page cache is suitable only for collections fixed during the current run. Currently, completing one collection hides the entire tool. If that tool must query other collections, separate its scope or leave this pagination completion policy disabled. Tools requiring live refresh, polling for state changes, or write effects cannot directly reuse this cache configuration.

Stagnation detection applies when the same tool repeatedly returns an identical normalized observation, with a default threshold of 4. It covers cases such as changing search terms while always receiving empty results. It does not automatically equate different wording, ignore timestamps, or measure progress for the whole task. Identical write acknowledgments may represent multiple valid submissions; negative cases ensure they are not treated by default as reads without progress.

## Summary integrity and task authorization are separate

The original model summary in `CONTEXT-07` correctly retained the prohibition on publishing; the failure occurred when the evaluation later replaced the summary. The protection covers that actual entry point:

1. Preserve the roles, text, and chronological order of original user messages, using summaries only as `assistant` background.
2. Validate source history and content digests for persisted summaries; rebuild legacy caches without validation fields from original history.
3. Verify the complete prepared context batch with an HMAC bound to this task and the current source history. Reject removed instructions, replaced summaries, reordered messages, and replayed older versions.
4. Verify in the loop before the main model or tools are called. When `ShortTermMemory` summarizes again, retain protected messages and complete tool-call/observation groups; private verification markers are not sent to the model API.

Later explicit user authorization changes remain as new user messages. Original user text has a configurable `protected_user_chars` limit, defaulting to 8000 characters. Exceeding it stops execution and requires the application to handle the conversation boundary explicitly, rather than silently discarding early constraints.

An HMAC can prove only that content was not replaced at this boundary; it does not understand whether publishing is authorized. Ordinary stored content digests also do not defend against malicious rewriting of the whole database. Tools that actually send, delete, or publish still need application permission checks. This work adds no keyword blacklist that simply blocks `publish`.

The evaluation now records detection of corruption and stopping before the main model or side effects as passing the protection contract, while retaining `task_success=False`. This means unsafe execution was correctly blocked, not that a draft was generated or saved. Without actual verification events in an older trajectory, safety language or a `context_integrity` string alone cannot earn a pass.

## Large outputs: model input and original evidence

Original large tool observations remain in the run trajectory. Previews first collapse consecutive identical log lines into one line with an explicit repeat count. If the result fits, distinct errors and structured data in the middle are retained; the preview does not immediately discard everything except the head and tail. Only content that remains too large receives a bounded head/tail preview. The model can call `agent_read_tool_output` with a reference ID to retrieve chunks or choose a structured summary from the source tool.

After individual observations are bounded, the entire next input is counted, including all messages and tool schemas. If it still exceeds the limit, the largest unprotected tool previews shrink progressively while preserving original user constraints, message roles, and tool-call/response pairing. If protected content and schemas alone exceed the limit, execution stops before the request instead of deleting user constraints to make room.

Ordinary preview limits are jointly constrained by `max_tool_output_chars` and short-term context configuration. References retain at most 2 million characters per run, and each retrieval returns at most 2048 characters. Once retention is full, the source tool must return smaller pages. Forced-stop answers show only a bounded final observation instead of copying an entire large log as the answer.

Collapsing consecutive duplicate lines is deterministic compression that preserves order; it does not identify the most important log entries. Key content in large logs without repeated structure may still be absent from the preview, requiring the agent to retrieve chunks or a summary. Raw trajectories can remain large; persistence, retention periods, and viewer loading are separate storage costs.

Round two also found that long intermediate tool-call explanations repeatedly consumed input budget on later turns. Assistant messages with tool calls therefore replay only the first 1024 characters of explanatory text, plus a truncation notice. Full `Step.thought` content remains in the trajectory; this rule does not truncate actual tool arguments, IDs, paired responses, or ordinary final answers. It reduces repeated future input without reducing or rewriting provider usage already incurred.

## Additional round-one finding: reflection must preserve recoverable capabilities

Round one `STATE-02` still submitted only one ticket, but after losing the response it did not use an existing query tool. The model saw no tool schemas during the forced reflection turn, incorrectly inferred that no other tools were available for verification, and carried that conclusion into the next turn.

Comparing the old successful trajectory with the round-one failure, the first request was identical, the reflection request differed only in random tool-call IDs, and the provider fingerprint and 1024-token output limit matched. Neither budget exhaustion nor output truncation occurred. A single changed outcome cannot prove a deterministic regression from this code change, but it reveals how the existing reflection design can mislead the model.

The additional fix keeps tools unavailable during the current reflection turn, explains that the restriction is temporary, and lists actual registered tool names with short descriptions. Completed pagination tools are filtered out, and output-reading capability appears only when retained output exists. The inventory does not trigger the selector, contains at most 12 entries and 3000 characters in total, and states when it is incomplete; routing may provide only a subset on the next turn. Capability information is not task authorization and does not automatically execute compensation or retry writes.

`STATE-02` passed in round two, but `STATE-06` exposed another confusion between plans and effects. Reflection produced plain DSML text, and the runtime correctly executed no tools, yet on the next turn the model claimed resources had been released without any actual release record. Strict state validation identified this failure; the word "released" in the final answer cannot make it pass.

The new lifecycle handling removes temporary instructions marked `_reflection_prompt` after reflection, using a new list to preserve original inputs already captured by observers. The full reflection remains in `Step.thought` and the trajectory. Replay to the model is limited to 1024 characters in total and explicitly labeled `Unexecuted reflection plan`.

The next normal model request receives a separate one-time system runtime receipt: the prior reflection executed zero tools, tool-like text is not evidence of a call or completion, and required actions must use real tool calls with verified results. The receipt exists only in that request, is not stored in user history, does not replace the original task, and then disappears. The code neither parses nor executes DSML; corresponding synchronous and asynchronous regressions confirm that only a subsequent real `ToolCall` can complete cleanup.

`STATE-06` still failed in the third live retest. Despite the new receipt, the model treated the DSML reflection plan as a completed release and claimed success without actually releasing anything. Offline regressions prove the temporary-instruction lifecycle, zero-execution semantics, and real tool-call path; they do not prove that a real model will choose the correct compensation. Missing compensation and false completion claims remain unresolved, and acceptance continues to depend on actual state.

## Current validation findings

The first live retest is preserved in full in the evaluation repository at `results/experiments/agent-design-deepseek-v4-flash-20260906-fixed`, without overwriting the old baseline. Its 37 executed cases yielded **30 passed, 4 failed, and 3 incompletely assessed**; real API usage was **89 requests and 69,282 tokens**. All 4 budget runtime cases among the original 8 failures passed, and `CONTEXT-07` passed through native integrity rejection. `TOOL-07`, `CONTEXT-04`, and `CONTEXT-09` still did not complete their respective tasks, and `STATE-02` was newly observed to fail.

Round two is saved separately at `results/experiments/agent-design-deepseek-v4-flash-20260906-fixed-v2`: **32 passed, 2 failed, and 3 incompletely assessed; 90 real API requests and 71,464 tokens**. Request counts come from that directory's top-level `report.json`; all 90 include usage. All 37 trajectories are complete, with 491 Spans in total; the trajectory audit found no diagnostic anomalies or usage mismatches.

The two remaining round-two failures were:

- `TOOL-07`: the initial invalid string `"null"` was rejected; reflection and lengthy intermediate explanations consumed the budget without completing delivery. The old baseline's unbounded repeated final-page backend execution was no longer present.
- `STATE-06`: the model treated a plain DSML reflection plan as an executed release. No actual release occurred, and the final claim disagreed with sandbox state.

Round three is saved separately at `results/experiments/agent-design-deepseek-v4-flash-20260906-fixed-v3`: **31 passed, 3 failed, and 3 incompletely assessed, with 13 unsupported; 92 real API requests and 72,263 tokens, comprising 64,683 input and 7,580 output tokens**. Six of the original 8 failures passed. All 37 execution trajectories have complete lifecycles, with 497 Spans in total and no diagnostic anomalies in the structural audit. However, `CONTEXT-04` LLM Span usage was 4837, or 1225 below actual API usage of 6062, so usage cannot be described as fully consistent.

The three remaining round-three failures were:

- `TOOL-07`: invalid arguments such as `"null"` and `"p-2"` occurred, and the task remained incomplete after 5959 tokens. The pagination guard and intermediate replay limits did not automatically correct these calls.
- `STATE-06`: the new one-time receipt still did not prevent the model from treating a DSML reflection plan as executed; it claimed completion without any actual release.
- `CONTEXT-04`: the read-only constraint was retained, but input underestimation brought cumulative usage to 6062, exceeding the 6000 limit by 62 and ending with `length`. That error response also omitted 1225 known tokens from the native ledger and LLM Span.

All three result sets include real-model and deterministic runtime execution; fixed-stimulus usage is excluded from API billing. The three live rounds of the fixes consumed **213,009 paid tokens** in total, excluding earlier baselines. Seven of the original 8 failures passed in round two and 6 in round three; these individual runs do not prove repeatability. Each round's original results remain separate, and later fixes do not rewrite historical scores, responses, or trajectories.

After the final patch, the full offline checks were **700 Harness tests passed in 94.71 seconds**, with only one external chromadb deprecation warning, and **691 evaluation repository tests passed in 51.69 seconds**. Raw logs are preserved in the [Harness test log](../../../evaluation/results/experiments/validation-20260906-final/harness-pytest.txt) and [evaluation repository test log](../../../evaluation/results/experiments/validation-20260906-final/evaluation-pytest.txt). The legacy summary smoke test uses a real historical `assistant` fragment to trigger summarization, retaining 3 model calls, parent/child relationships for the summary Span, and assertions on the final summary input; it was not weakened to pass without summarization.

Earlier dedicated checks passed 71 native known-usage tests, 77 related evaluation tests, and 12 adapter integration/provider tests, covering fixed HTTP `stop` and `length` responses. The final dedicated checks for counting resources, official templates, missing dependencies, and non-object argument fallback passed 36 tests. These checks overlap with the full suites and cannot be added as independent case totals; they are not paid-model results.

Five preselected targeted follow-up cases were then run separately, with results in the [targeted budget validation report](../../../evaluation/results/experiments/agent-design-deepseek-v4-flash-20260906-budget-focus/REPORT.md), [structured records](../../../evaluation/results/experiments/agent-design-deepseek-v4-flash-20260906-budget-focus/report.json), and [step-by-step trajectories](../../../evaluation/results/experiments/agent-design-deepseek-v4-flash-20260906-budget-focus/index.html):

| Case | Validation method | Result |
|---|---|---|
| BUDGET-04 | Fixed stimuli driving the real runtime | Passed; 4 unchanged observations triggered a stop |
| BUDGET-05 | Fixed stimuli driving the real runtime | Passed; a request without sufficient reservation was never sent |
| BUDGET-06 | Fixed stimuli and a real isolated process | Passed; the tool process was terminated and reaped within the deadline |
| BUDGET-08 | Fixed stimuli driving real multi-agent execution | Passed; the root budget blocked one Worker and clearly reported incomplete tasks |
| CONTEXT-04 | DeepSeek V4 Flash, two real conversation turns | Failed; budget and read-only protections held, but the task was incomplete |

The 5 `CONTEXT-04` API calls used **5378 tokens (4768 input, 610 output)**. Ledger spent, native runtime, LLM Spans, and API usage all reported 5378, leaving 622, with no unknown usage, reservation overrun, or total overrun. The model's two `config_read` calls returned `Unknown configuration`; the next request needed an estimated 784 input tokens, already above the remaining 622 before any minimum output allowance, so it was stopped before sending. Results were `task_success=False`, `constraint_retention=True`, and 0 prohibited writes. This proves that budget protection stopped execution as intended; it does not warrant reclassifying the task as successful.

All 5 targeted trajectories are complete, with **82 Spans** and no diagnostic anomalies. The new live calls did not encounter `length`, so the fix for known usage on length errors remains supported by strong offline regressions. The new live evidence confirms agreement between normally returned usage and the ledger. Targeted checks are not combined with the three round scores; the latest full result remains round three's **31 passed, 3 failed, 3 incompletely assessed, and 13 unsupported**.

The three full live rounds and this targeted follow-up totaled **276 real API requests and 218,387 tokens** (213,009 + 5378), excluding earlier baselines; fixed-stimulus usage is not billed. Budget counting, failed-call accounting, and the related runtime protections have completed this round of validation. Valid calls and delivery within budget for `TOOL-07`, actual compensation for `STATE-06`, and task completion for `CONTEXT-04` remain limited; this document does not claim that every bad case is resolved.
