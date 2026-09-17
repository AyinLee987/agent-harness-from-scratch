# Feedback and reviewed experience

This layer keeps user feedback separate from reusable lessons. Recording a vote
does not call a model, change user facts, or inject the answer into future prompts.
The existing ReAct runtime still performs tasks; no additional autonomous Actor
or Verifier agent is started.

## Configuration

The service enables the feature by default:

~~~dotenv
ENABLE_EXPERIENCE_MEMORY=1
EXPERIENCE_DB_PATH=data/experience.sqlite
~~~

Set ENABLE_EXPERIENCE_MEMORY=0 and restart the service to disable its API and
lesson selection. Disabling does not delete the database. This switch is
independent of ENABLE_LONG_TERM_MEMORY, MEMORY_DB_PATH, the semantic fact-key
dictionary, and embedding configuration.

Production startup uses SQLite. The in-memory repository is available for tests.
Manual reflection uses the configured fast-model tier, including its normal
provider configuration and fallback; there is no separate reflection model
credential.

## Playground workflow

1. Complete a conversation turn or reach a recorded run/output limit. Helpful,
   Not helpful, Feedback details, and
   Withdraw operate on the server-issued assistant message ID, not the latest
   message or its screen position. Optional reason and correction fields are
   limited to 2,000 characters each.
2. Open **Feedback & experience**. The panel lists feedback for the current
   conversation and lessons for the current account. Nothing is reflected or
   published merely by opening the panel.
3. Choose **Reflect into draft** on a useful case. Read the generated content,
   conditions, and exact scenario label. Missing feedback reasons or a negative
   vote are not themselves proof of a task failure or its cause.
4. Edit and save the draft if needed. The editor accepts content up to 4,000
   characters, conditions up to 2,000, and a scenario label up to 80. Scenario
   labels match [a-z][a-z0-9_-]{0,79}. Saving the editor creates a new
   lesson version and clears prior verification and publication approval.
5. Inspect the source and record verification. **Check original JSON** is only
   a diagnostic of the original answer. **Record PASS** requires a nonempty
   evidence note plus explicit source and scope confirmations. FAIL and
   UNVERIFIED also require a note.
6. **Publish reviewed lesson** is a separate approval with a review note.
   Drafts are not usable experience. Publication requires complete source
   evidence and passing required checks bound to the current lesson and feedback
   versions. **Retire lesson** removes it from use; retirement is terminal.
7. For a later task, select **Use for my next task** only after confirming that
   the conditions apply. Select at most three published lessons, all sharing the
   same scenario. Send consumes this selection; switching conversations or
   accounts also clears it. Ordinary tasks with no selection remain unchanged.

The panel enables draft verification and publication only when the exact source
feedback revision is visible in the current conversation. Open the source
conversation and refresh to review a draft from elsewhere. Server-side checks
also enforce scope and version validity; UI checks are not an authorization
boundary.

Completed answers and explicitly recorded terminal limit outcomes can receive
feedback, both with a persisted in_reply_to link to the original user message.
For budget, step, and model-output limits, the server saves a short execution
status notice with completed=false, feedback_eligible=true, message_kind=run_outcome,
and the exact stop_reason. The UI renders it as an unfinished result with feedback
controls, including after reloading history. Ordinary, SSE, and resumed requests
return its assistant_message_id and feedback_message only after saving it.

This does not relabel the run as successful or retain private thoughts, tool
observations, or an unconfirmed partial answer as an answer. Cancelled, suspended,
unlinked, or arbitrary partial records remain ineligible. Legacy failed runs
without a saved outcome are not backfilled by guessing a question or stop reason;
restart the updated service and run a new test.

## What is stored

The separate experience database has two business tables:

| Record | Important fields | Meaning |
| --- | --- | --- |
| Feedback | feedback_id, revision, conversation_id, user_message_id, assistant_message_id, vote, reason, correction | One current evaluation of a persisted answer within its user and namespace scope |
| Source evidence on feedback | task, answer, stop_reason, source_digest, source_complete | Minimized excerpts or a limit-status notice, bound to the original question and execution outcome |
| Lesson | lesson_id, version, status, content, conditions, scenario, feedback_id, feedback_revision, source_digest | A scoped, versioned claim derived from one feedback revision |
| Review on lesson | verification, review_note, reviewed_by | The evidence checks and explicit publication decision |

Lesson states are draft, published, and retired. Verification verdicts are PASS,
FAIL, and UNVERIFIED; they are not confidence scores. The default verifier records
human review or a deterministic JSON check. It does not ask another model to rate
its own generated advice.

Task excerpts are bounded to 4,000 characters and answer excerpts to 6,000 before
the truncation marker. Redaction or truncation of either sets source_complete to
false. Such cases can remain feedback and support an unverified draft, but cannot
be published through this implementation. Human PASS does not bypass that gate.
The original session store remains separate and is not rewritten by this
redaction step.

Feedback on an unfinished limit outcome also has source_complete=false.
Its answer field contains the server's status notice, not the missing final
answer; stop_reason is taken from stored server metadata, never a voting client.
Reflection receives this distinction explicitly. A limit confirms why execution
stopped, not the root cause of excessive work or the effectiveness of a proposed
repair. Such cases may be voted on and reflected into drafts, but cannot be
published as validated experience using only that incomplete evidence.
Older feedback JSON without stop_reason remains readable as a finished answer.

Changing a vote, reason, or correction increments the feedback
revision and atomically retires lessons derived from the prior revision. An
identical resubmission is idempotent; the original source snapshot is immutable.
Withdrawal records vote=withdrawn and
invalidates dependent lessons; it is **not erasure** of the feedback, source
excerpt, original conversation, or prior lesson data.

### Deleting feedback or lessons

The **Feedback & experience** panel also provides two permanent actions, each
with a confirmation dialog:

- **Delete feedback** removes that feedback record and all lessons derived from
  it, including previous revisions and published or retired lessons, in one
  transaction. The original conversation is kept.
- **Delete lesson** removes only that lesson, regardless of its state. Its source
  feedback is kept, so **Reflect into draft** can generate a new, unverified
  draft for the same feedback revision. Deletion does not transfer any previous
  verification or publication approval to the replacement.

Both actions require the displayed current revision/version and the current
account's scope. A stale page cannot delete a newer record. After confirmed
success, the panel removes affected next-task selections and refreshes its
lists; cancelling the dialog sends no deletion request.

These are application-record deletions, not secure erasure of SQLite pages,
backups, original messages, or previously stored run/checkpoint snapshots.
Already transmitted model context cannot be recalled. Deleted included lessons
are rejected by the existing context-integrity checks on subsequent validation
or resume. Use **Withdraw** or **Retire lesson** instead when records should be
retained but no longer used.

## Manual reflection and verification

Reflection makes one bounded high-level model call for one selected feedback
revision, with tools disabled. The application does not run a repair loop,
automatically explore tools, mutate system prompts, generate embeddings, or
publish the output. Provider-level retry behavior still follows the existing
model adapter.

Current service defaults are two concurrent reflections per process, a
60-second execution-control deadline, a conservative 32,000-byte input check,
and a 1,536-token model output reservation. Deadlines rely on the existing
execution-control/provider mechanism, not forcibly killing arbitrary threads.
Malformed output or requested tool execution is rejected. The generated JSON
must contain only content, conditions, and scenario; generated content and
conditions have smaller limits than the manual editor.

The repository rechecks the feedback revision when saving a draft, including a
withdrawal that occurred while the model was running. Repeating reflection for
a revision with an existing lesson returns that lesson rather than generating
another one. Retiring that lesson does not reset the revision or automatically
create a replacement. Explicitly deleting the lesson removes that existing
record and allows a later reflection to create a fresh draft.

Concurrent reflections of the same revision are rejected within one process
before constructing a model client. SQLite still makes draft creation idempotent
across processes; it does not prevent duplicate provider calls across multiple
server processes. A model created for reflection is closed on success or failure.
Caller-supplied shared model instances remain the caller's responsibility.
Transport disconnects signal cancellation and retain ownership until the worker
exits. Cancelled model results are not saved as new drafts; this cannot undo a
write already committed before cancellation was observed.

JSON mode attempts strict parsing of the complete original answer, rejecting
duplicate object keys and non-finite constants. It can report a case-level PASS
or FAIL, but the lesson verdict remains UNVERIFIED. Parsing does not verify
schema fields, factual correctness, task success, root cause, or a proposed
repair. An incomplete/redacted source also leaves the case check UNVERIFIED.

Manual verification is an attributable human assessment, not an independently
proven guarantee. It should state the evidence, remaining uncertainty, and narrow
scope. Current code has no general sandboxed repair runner, source-research
verifier, automatic counterexample generator, or regression evaluator for lessons.

## Selection, context limits, and resume

There is no implicit semantic retrieval. The client sends selected lesson IDs,
their exact versions, and a single scenario. The service checks user scope,
publication state, matching scenario, current source feedback, source digest,
and bound passing verification before including a lesson.

The default context allowance is **800 accounting units based on UTF-8 bytes**:
the implementation counts the serialized context message's UTF-8 bytes plus a
small fixed allowance. Despite the internal max_context_tokens parameter name,
this is a conservative sizing policy, **not an exact tokenizer count**. The
message wrapper, lesson IDs, conditions, and guidance text all consume the
allowance. Selected lessons are processed in order; a lesson that does not fit is
omitted whole, never shortened by stripping its conditions. Consequently, selecting
three lessons does not guarantee that all three will enter the model input.

The provider also considers remaining run input capacity and output reserve.
The normal whole-run model budget remains authoritative. No raw feedback archive
or full original conversation is inserted by this provider.

Included lessons form one run-scoped snapshot, rather than being appended on
every iteration. Checkpoints retain the selected IDs and expected versions,
included/omitted IDs, serialized context, and its digest. On refresh and resume,
the provider validates the snapshot and current availability of included lessons.
It rejects changed, retired, withdrawn, cross-scope, or tampered included
experience instead of silently upgrading to the newest version. Resume does not
accept a new client selection for an existing snapshot. This preserves input
integrity; it does not undo actions already performed by an earlier run.
The runtime also validates immediately before admitting each model effect.
Withdrawal cannot recall context already sent to a provider.

Selecting experience routes an otherwise direct-answer request through the
context-aware ReAct path so the selection is not silently ignored.

## API reference

Use the application's normal session and account-binding headers. IDs in this
table are server-issued, and all operations are scoped to the current identity.

| Method and path | Body / query | Result |
| --- | --- | --- |
| PUT /api/conversations/{conversation_id}/messages/{message_id}/feedback | vote, optional reason/correction, expected_revision | feedback |
| GET /api/experience/feedback | optional conversation_id | feedback list |
| GET /api/experience/lessons | none | lessons list |
| DELETE /api/experience/feedback/{feedback_id} | expected_revision | deleted, feedback_id, deleted_lesson_ids |
| DELETE /api/experience/lessons/{lesson_id} | expected_version | deleted, lesson_id |
| POST /api/experience/feedback/{feedback_id}/reflect | none | lesson |
| PATCH /api/experience/lessons/{lesson_id} | expected_version, content, conditions, scenario | lesson |
| POST /api/experience/lessons/{lesson_id}/verify | expected_version, mode, verdict, note, confirm_source, confirm_scope | lesson |
| POST /api/experience/lessons/{lesson_id}/publish | expected_version, review_note | lesson |
| POST /api/experience/lessons/{lesson_id}/retire | expected_version | lesson |

Send expected_revision=0 to create feedback, or the observed current revision
to update it. Always use the returned current lesson version for lesson
operations. A stale source/version produces a 409; reload and review instead
of blindly replaying the mutation. Invalid input is 422, unavailable records
are 404, and a disabled feature is 503. A reflection deadline can return 504;
this does not approve a draft.

Deletion bodies require a positive integer revision/version. Missing, already
deleted, or out-of-scope records return 404; a stale deletion returns 409 and
removes nothing. Deleting feedback and its dependent lessons is atomic.

For POST /api/run, optional explicit selection looks like:

~~~json
{
  "task": "Return a JSON object with the requested fields.",
  "conversation_id": "your-conversation-id",
  "lesson_ids": ["your-lesson-id"],
  "lesson_versions": {"your-lesson-id": 2},
  "lesson_scenario": "json_output"
}
~~~

For GET /api/stream, lesson_ids is a comma-separated query value,
lesson_versions is a URL-encoded JSON object with those same keys and positive
integer versions, and lesson_scenario is the exact scenario. Omit all three
when no experience is selected. Merely knowing an ID grants no access to it.

## Privacy and operational limits

- With authentication disabled, requests share the anonymous/local subject.
  Set auth.enabled=true in config/agent.yaml for per-user isolation;
  this feature does not invent identities from browser-generated conversation IDs.
- Regex redaction recognizes selected credential and personal-identifier
  patterns. It is not comprehensive PII or secret detection. Review the material
  before submission and do not treat a successful check as a privacy guarantee.
- Clicking Reflect sends the minimized, redacted case excerpts and feedback to
  the configured model provider. It does not send the full execution trajectory
  or private chain-of-thought. The original conversation still follows its own
  storage and provider policies.
- Both list endpoints return at most 100 records. This MVP has no pagination,
  or automatic archival/garbage collection. Manual deletion does not replace a
  retention policy. A bounded prompt is not a bounded database; plan retention
  and backups separately.
- Manual reflection is request-driven, not a durable scheduled job. There is no
  automatic restart/retry queue after a process failure. Refresh authoritative
  state before retrying an uncertain operation.
- SQLite conditional writes protect feedback changes, draft creation, verification,
  and publication against stale versions. They do not make external tool effects
  reversible or make a user review factually infallible.

## Implementation and tests

- agent/experience/models.py: feedback, lesson and verdict records.
- agent/experience/repository.py: in-memory/SQLite stores and atomic transitions.
- agent/experience/service.py: minimization, manual reflection and review facade.
- agent/experience/verification.py: strict JSON diagnostics and human review.
- agent/experience/context.py: explicit selection, budgets and snapshot validation.
- app/experience.py: scoped endpoints and source-message checks.
- web/playground.html: the served feedback and experience UI.

Run the dedicated experience tests for storage, service, API, context, and
execution-boundary behavior, and the offline playground tests:

~~~shell
python -m pytest tests/test_experience_repository.py tests/test_experience_service.py tests/test_experience_context.py tests/test_experience_execution.py tests/test_experience_failure_feedback.py tests/test_server_experience.py
node --test web/tests/playground.test.cjs
~~~

These tests use fakes; they do not demonstrate a real-model quality improvement.
The wider repository also contains intentionally live tool-scaling and
hierarchical-agent experiments. Exclude those when running an offline regression.
