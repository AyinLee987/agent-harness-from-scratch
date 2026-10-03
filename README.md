# agent-harness-from-scratch

SMC paper reproduction (arXiv:2609.03236): [method and commands](docs/smc-reproduction.md),
[measured DeepSeek results](experiments/smc/deepseek-v4-flash-v2/report.md).

Long-trajectory experiment with instant tools and separate simulated costs:
[usage and timing assumptions](docs/smc-long-trajectories.md),
[results](experiments/smc/long-virtual-v1/report.md).
Actor and speculative subagent both use `deepseek-v4-flash`; 20 reference tasks and 5 held-out tasks.

Opt-in in-flight reuse and low-gain fallback:
[v2 pilot guide](docs/smc-inflight-v2.md),
[six-condition results and full traces](experiments/smc/long-inflight-v2-pilot/report.md).

Continuous-drafting feasibility probe (no early shutdown; shadow macros only):
[v3 experiment guide](docs/smc-readiness-v3.md),
[readiness and cost results](experiments/smc/long-readiness-v3/report.md).

Offline actor-delay sensitivity replay (no new model requests):
[v4 method and Leader/actor distinction](docs/smc-delay-replay-v4.md),
[latency/token findings and full traces](experiments/smc/long-delay-replay-v4/findings.md).

Real concurrent Flash/Flash pilot with a five-second actor sleep per request:
[v5 timing contract](docs/smc-realtime-sleep5-v5.md),
[measured results and full traces](experiments/smc/long-realtime-sleep5-v5/report.md).

A modular Python medical-question-answering agent: FastAPI admission and routing,
a shared ReAct runtime, medical RAG, conversation memory, bounded tools, and
optional Leader/Worker delegation. These are modules of the backend, not separate
microservices.

## Run Locally

Requires Python 3.10 or newer. From the repository root, install the Python
dependencies and start the backend-connected playground:

```powershell
python -m pip install -r requirements.txt
python -m uvicorn app.server:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. With no model provider configured, the application
uses `MockLLM`. To use a real model, copy `.env.example` to `.env`, configure its
provider and API key, and restart the server. The checked-in configuration
requires sign-in and currently allows account creation on the sign-in page.
Accounts can also be created locally with `python -m app.users USERNAME`.
Set `auth.allow_registration: false` in `config/agent.yaml` and restart to
require local provisioning. Run the backend tests with `python -m pytest -q tests`.

## Concurrency & observability

`/api/run`, `/api/stream`, and resume wait for gateway admission asynchronously,
without occupying a worker thread. Rate limiting runs before the bounded queue;
the checked-in `gateway.max_queue: 64` rejects excess waiters with HTTP 503 and
`Retry-After: 1`, after consuming a rate-limit token. The library default is
`max_queue: null` (unbounded); `gateway.enabled: false` admits immediately.
Queue time starts at admission, after authentication and request metadata writes.

The server lifespan owns a run executor and a separate default I/O executor.
`server.io_threads` defaults to 32; `server.execution_threads: null` selects twice
`gateway.max_concurrency` (16 with the checked-in configuration), or 32 when the
gateway is disabled. Admitted foreground execution and streamed effects use the
run pool. Short asynchronous storage calls and stream cleanup use the I/O pool;
Workers retain their own executor. Cancellation keeps a foreground slot occupied
until its thread exits. Shutdown drains the run pool before closing stores.

Resume now acquires admission before claiming a checkpoint. An unknown or already
claimed run therefore consumes a rate-limit token and may wait before returning
404/409; admission failure takes no claim. Existing checkpoint ownership and
uncertain-side-effect protections still apply.

In-process metrics record admission outcomes/wait time, executor usage, runtime
construction, admitted run lifetimes (including unstarted streams), SDK usage,
provider attempts, and storage-busy responses.
`/api/health` exposes `gateway.max_queue` and run executor `active`, `queued`, and
`max_workers`; uncached model inspection runs off the event loop. Enable `/metrics`,
HTTP request timing, and loop-lag sampling with `server.metrics_enabled: true` or
`METRICS_ENABLED=1` (`true`/`yes`/`on` also work). These default off, but other
in-process counters still record observations. `/metrics` is outside account
authentication; set `METRICS_TOKEN` to require `Authorization: Bearer <token>`.
Without that token, the enabled endpoint is public. HTTP labels use route templates,
and middleware passes streaming bodies through without buffering.

The lifespan owns pooled SDK connections and pre-warms ReAct/fast sync clients
off-loop. Async cache misses also construct off-loop; async clients are used only
on their owning loop. Closing an individual pooled model does not close shared
connections. Shutdown closes async clients and, when retained Workers have drained,
sync clients. A five-second retained-worker wait preserves sync clients still in use.

Use `models.react.provider: mock_latency` in a temporary `AGENT_CONFIG_PATH` file
to measure realistic waits without provider traffic; keep the fast tier on `mock`.
See [load testing, Windows smoke commands, and the metric glossary](docs/load-testing.md).
The load tool reports separate run/stream/read percentiles, SSE first-byte/first-token
timing, and selected metric deltas. One local smoke run (not a baseline) is recorded
there: with four run slots fully queued, read requests stayed at p99 7.9 ms, and every
rejected run/stream was a gateway 503/429. That historical run used immediate
retries; the load tool now honours `Retry-After` and reports application outcomes
and successful requests per second. A new baseline has not been measured yet.

Known limits: streaming runtime/direct-agent construction and pre-admission fast
model construction still occur on the event loop. Pre-warming reduces SDK setup
cost, but cold configurations or failed pre-warming can still construct sync clients
there. Streamed context validation and steering submission writes now run off-loop;
token reservation stays on-loop to preserve ownership if cancellation lands. Runtime
build timing exposes part of the remaining setup cost. New code uses Python 3.10
APIs, but execution on 3.10 is unverified and the pre-existing `Task.cancelling()`
usage in `app/request_lifetime.py` remains outside this change's scope.

### Provider protection & fairness

`models.react.limits` and `models.fast.limits` configure process-wide provider
gates shared by calls assigned to each tier, including retries and native streams.
RPM, TPM, and provider in-flight caps default to `null` (unlimited) in both the
library and checked-in YAML. RPM/TPM are token buckets with up to one minute of
burst capacity, not rolling-minute ceilings. Divide account quotas across every
tier and server process sharing that account. TPM reserves an estimate, settles
known usage, retains estimates for dispatched calls with unknown usage, and
refunds undispatched work; usage above the estimate creates debt.

Provider `Retry-After` pauses the tier; retries wait at least the provider's delay
or stop if it exceeds the remaining deadline or the configured cap (60 seconds
by default). Provider admission waits at most 30 seconds by default. Five
consecutive retryable provider failures open a tier's circuit for 30 seconds;
429s, permanent rejections, and cancellation are neutral. After the window, the
next acquisition closes the circuit and resets failures. Set `breaker_failures: 0`
to disable it. Local gate rejection before dispatch releases the run's token
reservation. Provider failures can end a run as `llm_unavailable`, including in an
HTTP 200 response, so clients must inspect `stop_reason` or the SSE `done` payload.

Explicit fast-tier resolution uses the fast gate even when its endpoint is copied
from react. An unnamed `auto` fast tier falls back to `_build_llm()` and shares
the react gate. `MockLLM` is ungated; `mock_latency` supports gates and seeded
429/503 injection. Embeddings and RAG endpoints are outside provider admission.

With authentication and the gateway enabled, the checked-in YAML allows four
queued-plus-admitted runs and 60 admissions per 60 seconds per account. Library
fallbacks leave both user caps disabled. The user lease precedes global admission
and remains owned until the ticket is released; a later global rejection releases
concurrency but still consumes the user's rate hit. User rejection returns 429
with a rounded-up `Retry-After`. Anonymous mode skips user limits. Tracking is
bounded at 10,000 users and fails open for new users when saturated.
`/api/health` always includes provider snapshots and includes aggregate
`gateway.users` when admission is enabled; it exposes no user IDs.
See [load testing](docs/load-testing.md) for limits, fault variables, metrics,
and the two Phase 2 smoke runs: with 20% injected faults, retried chat calls
recovered and reads stayed at p99 64 ms; with 100% 503s, the breaker opened and
runs failed fast as `llm_unavailable`. A fixed `MOCK_LLM_SEED` replays the same
fault draws in every request, so leave it unset for partial error rates.

## Overall Architecture

The checked-in configuration requires an account and currently permits
self-registration. Local account provisioning is also available with
`python -m app.users USERNAME`; this prompts twice for the password without
terminal echo. See [accounts, isolation, and the sandbox design](docs/auth-and-sandboxes.md)
for configuration, API clients, existing-data behavior, and temporary tool restrictions.

Authenticated code execution can use [tenant-owned CubeSandbox workspaces](docs/cubesandbox.md).
Install `requirements-sandbox.txt`, configure an existing cluster, and set
`ENABLE_SANDBOX=1`; verify a configured cluster with
`python -m app.sandbox_smoke`. Files are ephemeral in the default sandbox mode;
see [file location and retention](docs/sandbox-file-platform.md) for the local
persistent option. RAG is disabled by default. To enable it, install
`requirements-vectors.txt`, set `ENABLE_RAG=1`, configure the embedding endpoint,
and import a corpus as described in the [medical corpus guide](docs/medical-corpus.md).
The retrieval backend is SQLite FTS5 BM25 plus Faiss C++ exact cosine search.
Reference backends remain selectable with `RAG_BM25_BACKEND=python` and
`RAG_VECTOR_BACKEND=numpy`. See the [measured performance and concurrency report](docs/performance-2026-09-12.md)
for benchmark scope, ranking changes, and reproduction commands.

```mermaid
flowchart TD
    UI["Browser chat UI"] --> API["FastAPI /api/run and /api/stream"]
    API --> G["Gateway: admission, concurrency, cancellation"]
    API --> SQ["Durable supplemental-instruction queue"]
    API --> ATT["Optional session attachments in sandbox"]
    G --> R["Query router: intent, normalization, Skill selection"]
    SK["Local Skill repository: metadata catalog"] --> R
    R -->|"direct, no selected Skill"| D["Tool-free direct answer"]
    R -->|"retrieval"| RAG["Medical RAG: BM25 + dense, RRF, reranking"]
    RAG -->|"Evidence and citations"| C["Context preparation"]
    R -->|"react or selected Skill"| C
    MEM["Conversation history and summaries"] --> C
    ATT --> C
    SK -->|"Selected full instructions"| C
    C --> L["Leader: ReAct loop"]
    D -->|"NEEDS_TOOLS escalation"| C
    L <--> M["Model adapters"]
    L <--> T["Tool registry, validation, dispatch"]
    T <--> RAG
    T <--> SR["read_skill / read_skill_resource: read only"]
    SK --> SR
    T <--> W["Optional Researcher / Analyst workers"]
    T <--> EXT["Configured local tools, MCP tools, Jobs"]
    L <--> ST["ExecutionContext: budgets, active Skills, checkpoints"]
    L <--> SQ
    ING["Offline corpus import and parent-child chunking"] --> DB["SQLite corpus and embedding cache"]
    PARSE["File parsing: local PDF/text, opt-in image/audio adapters"] --> REVIEW["Saved source + parsed JSON; explicit review"]
    REVIEW --> ING
    DB --> RAG
    L --> OUT["JSON response or SSE events"]
    D --> OUT
    R -.->|"routing: classification and normalized question"| OUT
    RAG -.->|"rag_result: bounded candidate and evidence snapshots"| OUT
    OUT --> UI
```

The [core runtime diagram](docs/architecture.png) expands the facade, shared state graph, context inputs, and tool execution path.

The router, summaries, and RAG reranker also use model adapters; those edges are
omitted for readability. Every optional component still requires its own
configuration. Skill selection does not itself force initial RAG retrieval:
the original route's `needs_retrieval` decision is retained.

- [Skill setup, file format, routing, limits, and security boundaries](docs/skills.md)
- [Included medical-answer workflow Skill](skills/medical-evidence-answer/SKILL.md)
- [Medical corpus import, provenance, and retrieval configuration](docs/medical-corpus.md)
- [Multimodal parsing: local PDF, PaddleOCR image uploads, audio settings, reviewed ingestion](docs/multimodal-ingestion.md)

The backend-connected playground includes **Read image** for PNG/JPEG/WebP OCR.
Configure the image parser, restart the server, then review the extracted text
and select **Use this text** to add it to your draft. Sending remains a separate
action. With an authenticated, configured sandbox, a message can also include
up to four PDF or image attachments (20 MiB each, 40 MiB combined). Originals
are saved in the conversation's sandbox under `/session/upload`; any extracted
text is provided as untrusted context for that run. Neither path automatically
publishes files to the shared RAG corpus. See
[message attachments and file location](docs/sandbox-file-platform.md).

Skills are opt-in (`ENABLE_SKILLS=1`) and provide operating instructions, not
medical facts or additional permissions. Selected instructions are loaded in
full for the Leader and the fallback `generalist`; supporting text is read on
demand. Each run keeps its own activation state. Specialist Workers do not
inherit Skills, and the Skill interface does not execute bundled scripts or
install dependencies. See the Skill guide before enabling third-party content.

## Model Names from Environment Variables

The server loads `.env` at startup; existing process environment variables take
precedence. Set `REACT_MODEL` for the Leader, Workers, and direct answers, and
`FAST_MODEL` for intent routing, query decomposition, reranking, titles, and
summaries. Restart the server after changing `.env`.

For an existing DeepSeek deployment, for example:

```dotenv
REACT_MODEL=deepseek-reasoner
FAST_MODEL=deepseek-chat
```

A nonblank tier variable overrides its `models.react.model` or
`models.fast.model` value in `config/agent.yaml`. Otherwise, the YAML name wins,
followed by `DEEPSEEK_MODEL`, `BAILIAN_MODEL`, or `OPENAI_MODEL` for the selected
client, then the client's built-in default. Empty or whitespace-only environment
values are ignored. Direct Python callers can still override provider defaults
with `model=...`; `OpenAILLM` also honors `OPENAI_EMBED_MODEL` when no explicit
embedding model is passed.

With `models.fast.provider: auto`, an explicit fast model uses the ReAct
provider and endpoint. If neither `FAST_MODEL` nor a fast YAML model is set,
the fast tier inherits the complete ReAct model selection. Model-name variables
do not switch providers or enable API access: provider, endpoint, and key
selection still follow `config/agent.yaml` and the existing API-key settings.
See [.env.example](.env.example) for all model variables.

Each model tier also has `max_output_tokens` in `config/agent.yaml`, defaulting
to 4096. This per-call ceiling includes generated tool arguments and any
provider-counted reasoning; it is separate from the cumulative run token budget.
The budget ledger may lower it when less allowance remains. The former implicit
256-token reserve was too small for multi-Worker dispatch arguments.

Provider finish reasons are preserved in both synchronous and streamed calls.
Truncated, filtered, or incomplete responses fail explicitly instead of becoming
successful answers or executing partial tool calls. Check `finish_reason` in
`llm.call.completed` logs; a statement promising to dispatch Workers is not an
execution receipt. An unnamed automatic fast tier inherits the ReAct limit too.

## Supplemental Instructions During a Run

See the [steering insertion-point guide](docs/steering-insertion-points.md) for
all five code locations, the three logical safe-point categories, and the exact
final-commit cutoff.

The backend playground keeps the composer available while a task runs. Send an
additional requirement to steer the same running task. The SSE `request_started`
event provides `request_run_id` before routing or context preparation. The JSON response
and unfinished-run discovery expose the same request ID.

Submit `POST /api/runs/{request_run_id}/steer` with JSON such as
`{"submission_id":"addition-1","text":"Include the operating costs."}`.
Reuse the submission ID and identical text when retrying an uncertain response.
The response acknowledges durable queue acceptance; `GET` on the same URL returns
the ordered receipts. Their status is `queued`, `submitted` at the model-call
boundary (which does not guarantee provider success), or `unprocessed` with a
reason. A changed payload with the same ID is rejected; a new
submission after the task ends returns HTTP 409. Exact retries retain their
original identity, even after completion. Queues are scoped to the run's user.

Both `/api/run` and `/api/stream` use the same ReAct boundaries: before the next
model call, after a complete model response but before its tool batch begins,
and before final answer commitment. A started batch is committed when the loop
records its assistant tool-call message, before the first `tool_started` event.
On normal continuation, the complete batch of tool results is recorded before
any new user message is injected. Additions never interrupt model generation or
an active tool. When an unstarted plan or answer
is superseded, its full reply remains in the trajectory and the UI labels the
old draft separately. Original instructions and ordered additions are protected
from windowing and jointly guide tool selection and context compression.

The durable queue serializes admission with final commitment. An addition that
wins that race causes further reasoning, subject to the existing step and token
budgets. Exhaustion reports remaining additions as unprocessed. Direct answers
can hand off to the Leader with the same consumed budget and instruction cursor.
`steer_applied`, `steer_submitted`, and `answer_superseded` events expose progress;
the final response includes the authoritative `steering` snapshot.

Existing Workers continue with their dispatched instructions. Their results
include `instruction_version`, so the Leader can decide whether to reuse them.
`wait_subagents` may return current progress with `wait_reason="steering"` and
`success=null` for running Workers; this does not fail or cancel their work.

`STEERING_DB_PATH` defaults to `data/steering.sqlite`. Suspension keeps the queue
open; checkpoints retain the addition cursor, instruction version, and existing
tool cursor. Resume does not re-inject saved additions or repeat completed tool
results. This does not add automatic crash replay: uncertain execution claims
still require reconciliation, and external side effects are never rolled back.

## Live Process Inspection

In the backend-connected playground, expand a turn's execution process to see
the intent classification and normalized question, followed by each retrieval's
pre-rerank candidates and final evidence. Each expandable chunk includes its
text, source, scores, document_id (whole parent document), and parent_chunk_id
(parent section chunk). See [the frontend guide](web/README.md) for the controls.

The API emits `request_started` before routing, `routing` before `start`, and
`rag_result` after a completed Leader retrieval. `POST /api/run` exposes the
same routing and retrieval snapshots.
Worker retrievals appear in the final subagent snapshot, not as live Worker
events. These diagnostics do not trigger extra retrieval/model calls and are
not appended to model messages. Each retrieval display is limited to 60
candidates, 16 final chunks, 8,000 characters per chunk, and 256 KiB overall;
each agent run retains at most 16 retrieval snapshots and one limit notice,
within a 2 MB serialized budget. Truncation is explicitly marked and does not
change the actual evidence used by the model. Conversation history restores
messages, not these live process cards.

Final answers can also include a bounded `citations` snapshot. In the playground,
an `[E#]` label opens the source window saved for that answer; missing or
ambiguous mappings are marked unavailable. Saved conversation answers retain
their own source snapshots for history and export. The mapping identifies
delivered evidence windows; it does not verify that a claim is supported or
reconstruct the model input after later compression. See the
[frontend source guide](web/README.md).

## Request Lifecycle

Standalone baseline references: [English](docs/request-sequence-diagrams.en.md) /
[Chinese](docs/request-sequence-diagrams.md). They predate steering, message
attachments, and saved answer sources; the current additions are described in
this README and the [steering guide](docs/steering-insertion-points.md).

The original request diagrams were verified against the local implementation on
2026-09-17 and updated for steering, attachments, and answer-source snapshots on
2026-09-24. They cover the main reachable branches and error exits of a
question-answering request, rather than every exception type in third-party
libraries. Initialization, corpus ingestion, and memory-management endpoints do
not run on every question.

Skill routing, protected context, and checkpoint-validation branches were added on 2026-09-08.

Reading guide: solid arrows indicate calls; dashed arrows indicate returns. `alt` marks alternative branches, `opt` marks conditional behavior, and `loop` marks repetition. A stop branch ends its enclosing run; it does not continue through subsequent normal-path steps. Components with the same name across diagrams represent the same responsibility, not additional services.

## 1. Request Overview: Validation, Admission, Routing, Execution, and Response

```mermaid
sequenceDiagram
    autonumber
    actor U as User / Frontend
    participant A as FastAPI
    participant G as Gateway
    participant R as QueryRouter
    participant L as ReAct Runtime
    participant S as SQLite Storage
    U->>A: Submit question, optionally with conversation_id
    Note over U,A: POST /api/run, GET /api/stream for text, or multipart POST /api/stream for attachments
    alt Invalid request fields
        A-->>U: HTTP 422, runtime not entered
    else Valid request
        opt Multipart stream request with attachments
            A->>A: Validate and save files in the authenticated conversation sandbox
            Note over A,L: Bounded extracted text becomes untrusted context, not shared RAG data
        end
        opt Streaming request with explicit Skill names
            A->>A: Validate selected names before admission; invalid names return HTTP 422
        end
        A->>G: Acquire execution slot if Gateway is enabled
        alt Rate limited / Queue full / Service unavailable
            G-->>A: GatewayError
            A-->>U: HTTP 429 / 503
        else Admission granted
            opt SSE endpoint
                A-->>U: request_started with request_run_id before routing
            end
            opt Skills enabled
                A->>A: Parse explicit dollar-name selections from the original question
                Note over A,R: JSON requests validate here; SSE selections were validated before admission
                Note over A,R: Invalid explicit selection returns HTTP 422 without a router model call
            end
            alt Router disabled
                A->>A: Build local ReAct fallback; no router model call
            else Router enabled
                A->>R: Plan question with enabled Skill name/description catalog
                alt Valid classification
                    R-->>A: direct / retrieval / react, normalized question, skill_names
                else Classification fails or output is invalid
                    R-->>A: ReAct with original question, no mandatory initial retrieval
                end
            end
            opt Skills enabled
                A->>A: Re-resolve original explicit selections and merge valid router selections
                Note over A,R: Explicit selections have priority and survive disabled or failed routing
                A->>A: Selected Skill disables direct, preserves needs_retrieval
            end
            Note over A,L: SSE prepares the Leader before its buffered direct attempt; JSON builds it on handoff
            opt direct route, act_on_direct enabled, no selected Skill, attachment, or lesson
                A->>L: Direct answer path without tools
                alt Escalation sentinel returned
                    L-->>A: Tools needed, enter full ReAct
                else Steering supersedes buffered direct answer
                    L-->>A: Handoff state and consumed budget to the Leader
                else No escalation requested
                    L-->>A: Direct-path run result
                end
            end
            opt No direct return, or direct path hands off
                A->>L: Execute Leader with tools, root budget, and context providers
                Note over A,L: retrieval injects RAG first, react can still invoke the search tool
                L->>L: Prepare context and execute loop, Diagrams 2-7
                L-->>A: answer / stop_reason / usage / trajectory
            end
            alt JSON endpoint
                A->>A: Close Worker runtime and leave the execution thread's admission context
                A->>G: Release slot before checkpoint or conversation persistence
            else SSE endpoint
                A->>A: Close Worker runtime before saving checkpoint or final conversation output
                Note over A,U: Answer or error events may already have been emitted during iteration
                Note over A,G: StreamLifetime retains admission through stream delivery and persistence
            end
            alt Suspended while waiting for background Jobs
                A->>S: Save checkpoint, cursor, and pending_job_ids
                A-->>U: suspended, run_id, and resume endpoint
            else Normal completion or controlled stop
                opt Conversation enabled
                    A->>S: Persist conversation according to endpoint semantics, Diagram 8
                end
                A-->>U: JSON result or SSE events, Diagram 8
            else Unhandled exception
                A-->>U: Request fails, SSE may disconnect after headers are sent
            end
            opt SSE endpoint completes, fails, or disconnects
                A->>A: StreamLifetime.aclose attempts runtime cleanup
                A->>G: Exit admission even if a cleanup callback fails
            end
            Note over A,G: Unfinished cleanup retains execution ownership, not the Gateway slot
        end
    end
```

`direct` is a separate fast path. Its current construction does not attach Session/RAG/Skill providers. An explicitly or automatically selected Skill uses the full Leader path; Skill selection alone does not force initial retrieval. Direct SSE output is buffered and sent only after confirming that escalation is unnecessary. It must not be described as the Leader path with full conversation context already attached.

## 2. RAG: Queries, Parent-Child Lookup, Reranking, and Five Evidence States

```mermaid
sequenceDiagram
    autonumber
    participant L as Agent / RAG Tool
    participant R as RAGPipeline
    participant Q as Query Planning / Decomposition
    participant X as BM25 and Dense
    participant D as Document and Chunk Repository
    participant K as Reranker
    participant F as Evidence Context Assembly
    L->>R: Initial question or medical_evidence_search
    opt Query decomposition enabled
        R->>Q: Identify single-hop, independent, or dependent subquestions
        alt Independent subquestions
            Q-->>R: Set of parallel subquestions
            Note over R,Q: Current code retrieves each subquestion sequentially, then merges
        else Dependent subquestions
            Q-->>R: sequential, with a follow-up retrieval hint
        else Decomposition fails or is unnecessary
            Q-->>R: Use the original question
        end
    end
    loop Original question or each independent subquestion
        R->>Q: Normalize query and apply filters
        Q-->>R: RetrievalQuery
        R->>X: BM25 search over child chunks
        X-->>R: Hits, or mark this component as degraded
        R->>X: Dense search over child chunks
        X-->>R: Hits, or mark this component as degraded
        alt All configured retrievers fail
            R->>R: retrieval_failed
        else At least one retriever returns
            Note over R,X: An empty result list is a completed retrieval, not a component failure
            R->>R: RRF fusion and candidate deduplication by chunk_id
            loop Each candidate child chunk
                R->>D: get_chunk(child_id) and get_document(document_id)
                D-->>R: Child chunk and document
                R->>D: get_chunk(child.parent_chunk_id)
                D-->>R: Parent chunk
                R->>R: Build Evidence and Citation
            end
            R->>K: Rerank according to configuration
            alt Reranking succeeds
                K-->>R: Reranked list
            else Reranking fails
                K-->>R: Raise exception
                R->>R: Mark reranker as degraded, retain existing fused order
            end
            R->>R: Apply score threshold and evidence_limit
            alt Conflict detected
                R->>R: conflicting
            else Evidence meets configured staleness criteria
                R->>R: stale
            else Evidence count and source requirements are met
                R->>R: sufficient
            else Too little evidence or insufficient sources
                R->>R: insufficient
            end
        end
    end
    R-->>L: EvidenceBundle with chunks, parents, citations, status, gaps, and degraded components
    L->>F: assemble_evidence_context with the context token budget
    loop Each selected evidence item
        alt v5 plain-text chunk with context_spans
            F->>F: Verify the neighboring source window within the same document and parent
            F->>F: Read the exact window from normalized source text
        else Legacy or non-plain chunk
            F->>F: Use the retrieved child chunk text
        end
    end
    F->>F: Merge overlapping expandable windows from the same document and parent
    F->>F: Select complete windows that fit the token budget, without clipping source text
    opt A requested window is omitted or cannot be verified
        F->>F: Record omitted chunk IDs and add an omission notice
        F->>F: Change sufficient to insufficient, preserve other evidence states
    end
    alt Even the remaining metadata exceeds the budget
        F-->>L: Raise context assembly error
    else Context fits
        F-->>L: Delivered text, citations, included and omitted IDs, and final evidence state
    end
    Note over L,F: v5 expands selected neighboring windows, not the entire parent by default
    Note over L,R: Prompts require citations and disclosure of gaps or conflicts, not hard factual verification
```

During prior ingestion, sections become parent chunks and their contents are split into child chunks. Each child stores `parent_chunk_id`. Both levels are persisted, while BM25/Dense index only child chunks. The current `parallel` decomposition label denotes logical independence, not concurrent scheduling.

## 3. Context Preparation and the ReAct Main Loop

```mermaid
sequenceDiagram
    autonumber
    participant A as API / Orchestrator
    participant L as ReActLoop
    participant C as Context / Session / Compression
    participant M as Budgeted Model Call, Diagram 4
    participant T as Tool Execution, Diagrams 5-7
    participant S as SteeringStore
    A->>L: run / iter_run / aiter_run
    alt Resume from checkpoint
        L->>L: Restore history, trajectory, consumed budget, tool cursor, and active Skills
        L->>L: Validate saved Skill versions against the deployment repository snapshot
        Note over L,C: Missing, changed, or unavailable Skill stops before model/tool execution
    else New run
        L->>L: Create ExecutionContext and local budget
        opt Skills enabled for Leader
            L->>L: Load selected full instructions and record bounded active Skill state
            Note over L,C: Skill workflow cannot override system/user constraints or grant permissions
        end
        opt Context providers configured
            L->>C: Prepare the current question
            C->>C: Optional RAG, load conversation history
            opt Older history needs summarization
                C->>M: Generate summary within the budget
                M-->>C: Summary and usage, or budget/model error
            end
            C->>C: Preserve original user constraints, validate summary and context batch
            C-->>L: Protected messages and lower-priority summary, or preparation error
        end
        L->>L: Append current user question
    end
    loop Until completion, suspension, stop, or exception
        Note over L,S: With no unfinished tool batch, accepted additions enter as protected user messages before budget and prompt checks
        alt Cancellation or context integrity error
            L->>L: Stop with cancelled / context_integrity
        else Unfinished tool batch exists
            L->>T: Continue from cursor before requesting the model
            T-->>L: Complete tool results, or suspend/stop again
        else Step or token budget exhausted, or loop detected
            L->>L: Stop with an explicit stop_reason
        else Reasoning can continue
            L->>C: ManageContext
            C->>C: Compress history, preserving constraints, active Skill instructions, and tool_call/result pairs
            C-->>L: Bounded input, stop if it cannot fit or validation fails
            L->>L: Select tool schemas, completed pagination tools may be hidden
            L->>S: Recheck additions before model call
            Note over L,S: A new addition rebuilds the unsent prompt; context-management costs remain spent
            L->>M: CallModel with messages and tool schemas
            M-->>L: Model response / Controlled error / Exception
            Note over L,S: After a valid complete reply, steering can supersede an unstarted tool plan or answer
            alt Budget rejected
                L->>L: Stop for budget, skip this round's tool branch
            else Transient model errors exhausted
                L->>L: llm_unavailable, retain existing trajectory
            else Permanent or unclassified model exception
                L-->>A: Propagate exception for endpoint failure cleanup
            else Abnormal finish_reason or tool_calls finish without tool calls
                L->>L: Stop with llm_output_truncated / llm_content_filtered / llm_incomplete_response
                Note over L,T: Do not execute any tools from this incomplete response
            else Valid response in a reflection round
                L->>L: No tools offered this round, record an unexecuted plan
                L->>L: Restore tools next round, report zero tools executed in reflection
            else Model requests tools
                L->>L: Save tool_calls batch and next_call cursor
                Note over L,T: Recheck before batch commitment; once committed, steer waits for normal batch completion
                L->>T: Execute calls in this batch sequentially
                T-->>L: Per-call results, recorded in history and trajectory
                opt Successful read_skill or read_skill_resource
                    L->>L: Update bounded per-run Skill/resource state
                    Note over L,T: Skill tools read text only, including Python source, never execute it
                end
            else Model proposes a final answer
                alt A started pagination collection has no observed terminal page
                    L->>L: Reject early completion, provide the actual next cursor
                else No unfinished pagination constraint
                    L->>S: Atomically try final commitment at current steer cursor
                    alt New addition won the race
                        S-->>L: Continue and include the addition next round
                    else No newer addition
                        S-->>L: Run closed to further additions
                        L->>L: Accept final answer, finished
                    end
                end
            end
        end
    end
    L->>L: Assemble result, create a bounded stop explanation if no answer exists
    L-->>A: success, stop_reason, usage, trajectory, and optional checkpoint
```

Call-identity loop detection coexists with optional observation-stagnation detection. `ObservationProgress` requires explicit read/pagination tool configuration. Four consecutive identical normalized observations from the same tool mark stagnation. Detection is checked at the next reasoning entry; it is not a universal four-call cap on a single tool batch.

## 4. Model Budgets, Provider Retries, and Error Usage Accounting

```mermaid
sequenceDiagram
    autonumber
    participant L as Main Model / Summary / Worker
    participant B as Budgeted Call Adapter
    participant K as Active Budget Ledgers
    participant P as Model Provider
    L->>B: Request model with messages and tool schemas
    B->>B: Estimate input, supported DeepSeek V4 uses official encoding plus margin
    B->>K: Lock in a fixed order, atomically reserve input and output
    alt Any ledger is frozen or lacks capacity
        K-->>B: Reject and roll back this unsent request's reservations
        B-->>L: BudgetExceeded, no request sent
    else Reservation succeeds
        K-->>B: Reservation
        Note over B,K: Shrink implicit output cap when supported, reject below minimum useful output
        B->>P: Send request, passing output cap through supported adapters
        opt Provider path has a retry policy
            loop Transient failure with attempts and time remaining
                P-->>B: Timeout, rate limit, or retryable error
                B->>P: Retry after bounded backoff
            end
        end
        alt Success with valid usage
            P-->>B: Content, tool calls, and usage
            B->>K: Settle actual usage, release unused reservation
            B-->>L: Return response
        else Success without usage
            P-->>B: Content without billing information
            B->>K: Estimate from available content, mark estimated
            B-->>L: Return response with estimation flag
        else Failure with valid usage
            P-->>B: Error with known usage, such as length
            B->>K: Settle actual usage despite failure
            B-->>L: Exception retaining usage
        else Request dispatched but billing is unknown
            P-->>B: Exception with uncertain billing
            B->>K: Convert reservation to unknown usage, freeze further requests
            B-->>L: Propagate exception, do not treat retry as free
        end
    end
    Note over L,P: Exhausted transient failures may yield llm_unavailable, permanent errors propagate
    Note over B,K: Record actual overspend and block later calls, never rewrite it as within budget
```

Root and per-Agent budgets apply together. Cross-turn accounting requires the application to reuse the same ledger; the current Web entry point must not be claimed to share a cumulative budget merely because requests have the same `conversation_id`. Router classification and RAG auxiliary model calls also must not be assumed to enter this ledger automatically. Hidden retries inside an adapter lack guaranteed per-request reconciliation; this diagram describes the budget-adapter boundary.

## 5. Tools: Validation, Errors, Output Handling, Process Timeouts, and Cancellation

```mermaid
sequenceDiagram
    autonumber
    participant L as ReActLoop
    participant D as ToolDispatcher
    participant T as Registered Tool / MCP
    participant P as Isolated Child Process
    participant O as Observation Handling / Progress Policy
    L->>D: Tool name, arguments, and call ID
    D->>D: Resolve tool and validate schema, types, and constraints
    alt Tool missing or arguments invalid
        D-->>L: RecoverableToolError observation, tool not executed
    else Validation succeeds
        alt Regular in-process tool / MCP adapter
            D->>T: Execute local function or MCP request
            T-->>D: Result, classified error, or control signal
        else Process isolation explicitly selected
            D->>D: Check process_safe_tools and serialization requirements
            alt Tool cannot be isolated
                D-->>L: Reject before execution
            else Tool can be isolated
                D->>P: Start call and monitor deadline / cancellation
                alt Completes in time
                    P-->>D: Return result
                    D->>P: Reap invocation process
                else Timeout or cancellation
                    D->>P: Terminate and reap process tree
                    P-->>D: Cleanup complete
                    D-->>L: Timeout error or cancellation signal
                end
            end
        else Orchestration / Long-running tool wrapper
            D->>T: Delegate Worker, Diagram 6, or submit Job, Diagram 7
            T-->>D: Status / Result / SuspendRun
        end
        alt Normal return
            D-->>L: Raw observation
            L->>O: Optional injection scan, progress detection for declared read tools
            O->>O: Normalize repeated observations, pagination cursors, and terminal state
            O->>O: Retain large raw output, create bounded preview and chunk retrieval access
            O-->>L: Model-visible observation, original trajectory retained
            L->>L: Record tool_result before advancing the cursor
        else Recoverable error
            D-->>L: Error observation
            L->>L: Record the failed result, advance the cursor, and finish the tool batch
            L->>L: Force the next reasoning round to run without tools
            Note over L,D: Retry counters change error hints, global budgets and loop detection decide when to stop
        else Fatal error
            D-->>L: FatalToolError
            L->>L: fatal_tool_error or tool_timeout
        else Background work is unfinished
            D-->>L: SuspendRun, save checkpoint, Diagram 7
        else Cancellation control signal
            D-->>L: JobCancelled
            L->>L: cancelled
        end
    end
    Note over D,P: Cancelling a thread wait does not stop execution, isolation neither rolls back remote writes nor provides a security sandbox
```

Tool errors and control signals have separate hierarchies. `RecoverableToolError` / `FatalToolError` classify failures. `SuspendRun` / `JobCancelled` control execution and must not be incorrectly wrapped as tool failures, or vice versa.

### MCP: Discovery, Registration, and Tool Calls

This sequence expands the MCP adapter path above, from startup discovery and registration to model-selected tool execution. Thread and queue scheduling, optional schema filtering, and error branches are omitted.

```mermaid
sequenceDiagram
    participant A as 应用 / Agent
    participant R as ToolRegistry
    participant M as MCPManager
    participant S as MCP Server
    participant L as LLM

    rect rgb(235, 245, 255)
        Note over A,L: 第一阶段：启动、发现与注册
        A->>M: connect_all()
        M->>S: 通过 SDK 建立连接
        M->>S: list_tools() 请求可用工具列表
        S-->>M: 工具名、描述、inputSchema
        M->>M: 为每个工具创建 MCPTool
        Note over M: 例如 fetch → fetch__fetch
        M-->>A: 返回 MCPTool 列表
        A->>R: register_many(tools)
    end

    rect rgb(240, 250, 240)
        Note over A,L: 第二阶段：模型选择与工具执行
        A->>R: schemas()
        R-->>A: 模型可用的工具定义
        A->>L: 用户消息 + 工具定义
        L-->>A: 工具名 fetch__fetch + 参数
        A->>R: 经调度器执行工具
        R->>M: MCPTool.run() → manager.call()
        M->>S: call_tool("fetch", arguments)
        S-->>M: 工具执行结果
        M-->>R: 格式化后的文本
        R-->>A: 工具观察结果
        A->>L: 将工具结果加入对话
        L-->>A: 后续工具调用或最终回答
    end
```

## 6. Multiple Agents: Delegation, Concurrency, Waiting, Failure, and Cancellation

```mermaid
sequenceDiagram
    autonumber
    participant L as Leader
    participant O as Local Orchestrator
    participant W1 as Researcher
    participant W2 as Analyst
    participant B as Root Budget Ledger
    L->>O: spawn_subagent(role, task)
    O->>O: Validate role, ownership, count, depth, and repeated-task limits
    alt Validation or limits reject the task
        O-->>L: Recoverable error observation
    else Delegation accepted
        O->>O: Create task_id and submit to local thread pool
        O-->>L: Return task_id and status immediately
        opt Leader submits another independent subtask
            L->>O: spawn_subagent(other_role, task)
            O-->>L: Second task_id
        end
        par Researcher execution
            O->>W1: Independent context and tool set
            W1->>B: Reserve and settle model calls alongside local budget
            W1->>W1: Execute its own ReAct loop
            W1-->>O: Report, trajectory, usage, and stop_reason
        and Analyst execution if created
            O->>W2: Independent context and tool set
            W2->>B: Share root allowance with atomic reservation
            W2->>W2: Execute its own ReAct loop
            W2-->>O: Report, trajectory, usage, and stop_reason
        and Leader inspection and control
            alt Inspect one task
                L->>O: get_subagent_status(task_id)
                O-->>L: Current snapshot immediately, including pending or running and any available result
            else Wait for selected tasks
                L->>O: wait_subagents(task_ids, timeout)
                alt All selected tasks are terminal
                    O-->>L: succeeded / failed / cancelled / timed_out and results
                else Steering queued while Workers are still running
                    O-->>L: Current progress with wait_reason=steering; Workers continue
                else Wait window expires with unfinished tasks
                    O-->>L: RecoverableToolError, Leader decides next action
                end
            end
            opt Explicit cancellation or subtask timeout
                L->>O: cancel_subagent or runtime-triggered timeout
                O->>W1: Set cooperative cancellation signal
                Note over O,W1: Status change does not prove a blocked thread has stopped
            end
            L->>L: Continue reasoning or answer using actual subtask states
        end
    end
    Note over L,O: Closing a root run handles remaining tasks, Leader success does not imply every Worker succeeded
    Note over O,W2: Local orchestration, not an implemented cross-service A2A protocol
```

`par` indicates permitted concurrency, bounded by the thread-pool limit. Leader inspection and cancellation can interleave with Worker execution. A queued addition may wake `wait_subagents` with progress, without cancelling Workers. A timeout is a recoverable error; unlike `await_jobs`, it does not automatically produce a resumable checkpoint.

The fallback `generalist` gets tools allowed by the current account mode. With
authentication enabled, host-level MCP and local file/CLI tools are filtered
out; configured, tenant-scoped sandbox tools and optional RAG, memory, and Skill
reading are added separately. Unauthenticated legacy mode can expose enabled
host-level tools. `auto` prefers eligible specialists; `generalist` handles
tasks they cannot cover. It remains a leaf Worker and does not automatically
retry failed tasks. Existing Workers retain their dispatch instruction version
when the Leader receives a new supplemental requirement.

Workers now share one execution deadline across their calls, with process isolation for explicitly safe local tools and separate resource-stop state. `spawn_subagent` accepts an optional output contract and `role="auto"` for capability selection. See [Worker execution, contracts, and capability selection](docs/multi-agent-reliability.md) for interfaces, examples, and cancellation limits.

## 7. Background Jobs: Submission, Suspension, Resume, Claim Conflicts, and Crash Boundaries

```mermaid
sequenceDiagram
    autonumber
    actor U as User / Frontend
    participant A as API
    participant L as ReActLoop
    participant J as JobRunner and JobStore
    participant P as Job Child Process
    participant C as SQLite CheckpointStore
    L->>J: LongRunningTool submits tool and arguments
    J->>J: Atomically deduplicate by run_id, tool, and arguments, check queue capacity
    alt Reusable job exists in the same scope
        J-->>L: Existing job_id
    else New job accepted
        J->>P: Start independent process after queueing, default process mode
        J-->>L: New job_id
    else Serialization, admission, or startup fails
        J-->>L: Rejection or failure state, never a fabricated success result
    end
    opt Job accepted
        par Background Job lifecycle
            alt Job completes or fails
                P-->>J: Result or exception
                J->>J: Finish cleanup and publish terminal state
            else Duration timeout, stall, or cancellation
                J->>P: Terminate and reap process tree
                J->>J: Owner confirms cleanup before publishing terminal state
            end
        and Agent waiting and caller-triggered resume
            L->>J: await_jobs(job_ids, timeout)
            alt All Jobs become terminal within the wait window
                J-->>L: Each Job's status and result
                L->>L: Record observation, continue tool batch and reasoning
            else Some Jobs remain unfinished
                J-->>L: SuspendRun(pending_job_ids)
                L-->>A: checkpoint and pending_job_ids
                A->>C: Persist messages, trajectory, consumed budget, batch, and cursor
                A-->>U: suspended + run_id
            end
            opt Checkpoint was saved and caller chooses to resume
                U->>A: GET /api/runs/id to inspect ready
                A->>J: Read actual pending_jobs states
                A-->>U: ready and Job states, ready=false when claimed
                U->>A: POST /api/runs/id/resume
                A->>A: Await admission before claiming; rejection takes no claim
                A->>C: claim(run_id, owner), atomically increment revision
                alt Checkpoint missing or already consumed
                    C-->>A: Not found
                    A-->>U: HTTP 404
                else Another executor holds the claim
                    C-->>A: Claim rejected
                    A-->>U: HTTP 409
                else Claim succeeds
                    C-->>A: owner, revision, and checkpoint
                    A->>A: Build execution environment within acquired admission
                    alt Setup fails before execution starts
                        A->>C: Release original checkpoint with matching owner + revision
                        A-->>U: Request failed, resume may be retried
                    else Execution starts
                        A->>L: Restore checkpoint, including active Skill state
                        Note over A,L: Validate Skill versions against the deployment snapshot before pending tools
                        alt context_integrity and preparation_failed
                            L-->>A: Preparation stopped before model or tool execution
                            A->>A: Finish runtime cleanup and exit admission
                            A->>C: Release matching claim, retain original checkpoint
                            A-->>U: Same run_id, resume_available=true, resume_message
                            Note over U,C: Restore matching Skill deployment, then retry resume
                        else Preparation succeeds
                            L->>J: Retry unfinished await_jobs from the cursor
                            J-->>L: Actual Job states and results, or another SuspendRun
                            L->>L: Do not replay completed calls, finish pending tools before calling model
                            L-->>A: Result, suspension, cancellation, or exception
                            A->>A: Attempt runtime cleanup, then exit admission
                            alt Cleanup remains unfinished or an unknown failure has no confirmed cancellation
                                Note over A,C: Retain claim, including cancellation with unfinished cleanup
                                Note over U,C: Verify old executor stopped and reconcile external effects before manual release
                            else Suspends again after cleanup
                                A->>C: Update checkpoint and release matching claim
                                A-->>U: suspended
                            else Cancelled result or request control cancelled after cleanup
                                A->>C: Mark INTERRUPTED, clear checkpoint and pending_job_ids, release matching claim
                                Note over U,C: The original task may be restarted, the old execution cannot be resumed
                                A-->>U: Cancelled result or request failure, delivery may be interrupted
                            else Run returns another terminal result
                                A->>A: Persist conversation according to result semantics
                                A->>C: Consume checkpoint with matching owner + revision
                                Note over A,C: Integrity failure after execution does not retain a replayable old checkpoint
                                A-->>U: Result, business task may still have failed
                            end
                            Note over A,C: A process crash bypasses cleanup and retains the claim, no automatic expiry or takeover
                        end
                    end
                end
            end
        end
    end
```

The API does not automatically wake the original request when a Job finishes; the caller triggers resume. SQLite stores control state, not process memory that can resume on any machine. After a service crash, database status alone cannot prove an orphaned Job has stopped. There is no automatic exactly-once crash recovery; external writes require business-level idempotency and result reconciliation.

## 8. Output, Conversations, Long-Term Memory, Traces, and Disconnects

### Feedback and reviewed experience

The playground can save feedback on completed, persisted answers and explicitly
recorded run/output-limit outcomes, then manually turn a case into an unverified
lesson draft. Limit outcomes stay marked incomplete. Review the source and scope, record
verification, then explicitly publish; a vote never triggers automatic learning.
This layer is independent of user-fact memory, uses no semantic dictionary or
vector search, and defaults to ENABLE_EXPERIENCE_MEMORY=1 with
EXPERIENCE_DB_PATH=data/experience.sqlite.

For the next task, users may explicitly select at most three published lessons
with the same scenario. IDs and exact versions are bound to the run; the context
allowance is conservative UTF-8-byte accounting, not an exact tokenizer count.
Unselected cases and drafts do not enter normal answer prompts. See the
[feedback and experience guide](docs/feedback-experience.md) for the workflow,
API, privacy limits, authentication requirements, and resume behavior.

### Memory evidence and consolidation

Memory diagrams below were checked against the implementation on 2026-09-14.
Session history and per-run short-term context are separate from this optional
long-term pipeline. Its default extractor only accepts explicit remember
requests from the current user task; assistant answers are not user evidence.

The consolidated memory pipeline retrieves a semantic fact-key dictionary
before extraction, reuses equivalent attribute definitions, and commits new
learned definitions atomically with approved memories. New keys follow the
two-level `domain.attribute` convention; six generic starter definitions help
distinguish attributes such as birthplace, current residence, and office city.
Existing scoped keys remain usable without automatic renaming. Its read-only
`memory_dictionary_search` tool filters cosine similarity below 0.8 and returns
at most 20 matches. Authoritative definitions live in `MEMORY_DB_PATH`;
`MEMORY_DICTIONARY_DB_PATH` (default `data/memory_dictionary.sqlite`) is their
derived vector cache. Both are isolated by user and namespace.
See [the semantic dictionary flow](docs/memory-consolidation.md#semantic-fact-key-dictionary)
for extraction, publication, and recovery behavior.

Memory writes separate extracted evidence from the current facts available for
retrieval. Fact keys and cosine similarity find possible matches; evidence,
scope, and time determine whether to add, reinforce, update, or request review.
The diagram below adapts Codex's evidence-based consolidation approach to this
project's structured storage. See [Memory consolidation](docs/memory-consolidation.md)
for the source prompt, decision rules, and API details.

```mermaid
flowchart TD
    A["Eligible user task<br/>from a successful run"] --> SD["SemanticDictionary lookup<br/>Cosine at least 0.8, top 20"]
    SD --> B["MemoryExtractor / Proposer<br/>LLMMemoryExtractor implementation<br/>Propose atomic verbatim candidates"]
    B --> DR["Recheck each attribute description<br/>Reuse equivalent key or propose new"]
    DR --> C{DefaultMemoryPolicy}
    C -->|Skip| X[No persistence]
    C -->|Permission required| P[Process-local permission request]
    P -->|User permits storage| D["Journal ALL approved candidates<br/>as EXTRACTED before consolidation"]
    C -->|Approved| D
    D --> E["Same user, scope and kind<br/>Exact content, key and vector matches"]
    E --> F["Rules, then semantic comparison if needed<br/>MemoryManager validates the decision"]
    F --> G["Persist decision and expected versions<br/>PENDING proposal"]
    G -->|DUPLICATE| H[Plan supporting-evidence merge]
    G -->|ADD| I[Plan a new ACTIVE record]
    G -->|UPDATE| J["Plan new ACTIVE version<br/>Old version becomes SUPERSEDED"]
    G -->|CONFLICT| K["Keep current facts<br/>Durable pending review"]
    G -->|IGNORE| R["Reject proposal<br/>Preserve current records"]
    K -->|Replace selected complete records| L["Review exact record versions<br/>and replacement targets"]
    K -->|Keep existing| R
    H --> T["ONE transaction<br/>Validate versions and key meaning<br/>Commit records, definitions and APPLIED"]
    I --> T
    J --> T
    L --> T
    T -->|Committed| N["Authoritative current records<br/>and fact definitions in memory.sqlite"]
    T -->|Stale versions or incompatible definition| K
    N --> V["Publish or repair derived vectors<br/>Memory index and dictionary cache"]
```

The extractor is the proposer, not the writer. Dictionary/extraction failures
fall back to explicit-request text without learning a new definition. Storage
permission does not authorize replacing an old fact. Conflicts and unapproved
candidates do not publish learned definitions; cache failures do not undo an
authoritative commit. Approved evidence is journaled before consolidation, not
as one batch-wide transaction. `EPHEMERAL` approval additionally supplies a TTL.

The dictionary's 0.8/top-20 rule is separate from related-memory candidate
retrieval (exact/key matches plus vector matches at least 0.65, default limit
12). Neither similarity score alone authorizes replacement. `confidence` and
`importance` have been removed; policy and consolidation use evidence, scope,
time, and pin protection instead of fixed numeric scores.

### Long-term recall and prompt boundaries

```mermaid
flowchart TD
    A[Answering model] -->|memory_search query| Q["Embed query<br/>Bound user and namespace"]
    Q --> V["Derived memory vector index<br/>Default top 5"]
    V --> C["Recheck authoritative ACTIVE status<br/>and retention eligibility"]
    R[Memory repository] --> C
    C --> O["Compact tool result<br/>ID, up to 350 content characters<br/>Context and conflict warnings"]
    O --> A
    A -->|memory_details record_id| D["Check user and availability<br/>Full content, evidence quotes<br/>and unresolved conflicts"]
    R --> D
    D --> A
    R --> U["GET /api/memory<br/>Records and derived summary"]
    U --> UI["Playground overview<br/>No automatic prompt injection"]
```

Only formatted tool results enter the answering model's context, not the entire
stored record. Both memory tools omit `fact_key` and `fact_value`; consolidation
still uses them together with `content`. `memory_dictionary_search` separately
returns attribute definitions, not personal facts. The long-term UI summary is
not the session-history summary and is not automatically injected into prompts.
That UI summary sorts pinned records first, then by newest observation time.
Historical/uncertain content keeps its temporal labels; an ACTIVE status does
not prove that a fact is current or verified. Memory content is evidence, not
instructions. See [memory details](docs/memory-consolidation.md) for boundaries.

### Completion and delivery lifecycle

```mermaid
sequenceDiagram
    autonumber
    participant L as ReActLoop
    participant M as MemoryManager
    participant E as MemoryExtractor<br/>LLMMemoryExtractor / Proposer
    participant D as SemanticDictionary
    participant S as Conversation / Memory Storage
    participant A as API / StreamLifetime
    actor U as User / Frontend
    participant G as Gateway
    Note over A,U: SSE acquires admission before headers, records the question at stream start
    opt SSE with conversation_id
        A->>S: record_user_message
    end
    opt SSE path
        A-->>U: request_started with request_run_id before routing
        A-->>U: routing (classification, normalized question, actual plan)
    end
    loop Events during execution
        L-->>A: RAG_COMPLETED / THINK / TEXT / TOOL / REFLECTION / STEER / ERROR
        opt SSE path
            A-->>U: rag_result / think_start / text / tool_call / tool_result / steer progress / error
        end
    end
    L->>L: Assemble AgentResult
    opt Memory enabled and not suspended, cancelled or timed out
        L->>M: on_run_completed(event)
        alt Run unsuccessful
            M->>M: Skip memory writes
        else Run successful
            M->>E: extract(event), current user task as evidence
            E->>E: Validate input and default explicit-request eligibility
            opt Eligible task in the consolidated pipeline
                E->>D: search(task), cosine at least 0.8, top 20
                D-->>E: Fact-key definitions, not stored user facts
                E->>E: Ask extraction model for atomic verbatim candidates
                loop Each structured candidate
                    E->>D: search(attribute description) and get(proposed key)
                    D-->>E: Similar definitions and exact-key meaning
                end
                opt Unresolved dictionary choices
                    E->>E: Resolve keys with one bounded model call for the batch
                end
                Note over E,D: Ordinary lookup, extraction or alignment failure<br/>falls back to explicit-request text without learning a new key
            end
            E-->>M: MemoryCandidate list, possibly empty
            Note over M,E: Extractor proposes only<br/>Manager applies policy and coordinates persistence
            loop Stage each candidate before any consolidation
                M->>M: Apply storage policy, no confidence or importance score
                alt SKIP
                    M->>M: Discard candidate
                else REQUIRE_CONFIRMATION
                    M->>M: Queue process-local storage permission request
                else EPHEMERAL / PERSIST
                    M->>S: Journal approved EXTRACTED evidence, including TTL if needed
                end
            end
            loop Each staged candidate
                M->>M: Consolidate same-scope facts and validate decision
                M->>S: Persist PENDING decision and expected versions
                alt Supported decision
                    M->>S: Atomically commit records, learned definitions and proposal outcome
                    M->>M: Publish derived vectors, defer cache repair on failure
                else Uncertain conflict
                    M->>S: Retain PENDING proposal for review, current facts unchanged
                end
            end
        end
        alt Memory processing succeeds
            M-->>L: Processing result
        else Memory or indexing error
            M-->>L: Log warning, do not block answer delivery
        end
    end
    L-->>A: RUN_COMPLETED / Run result
    alt JSON endpoint
        A->>A: Close Worker runtime in the execution thread
        A->>G: Exit admission before checkpoint or conversation persistence
        alt Suspended
            A->>S: Save checkpoint, cursor, and pending_job_ids
        else conversation_id provided
            A->>S: record_turn or record user message plus limit feedback
        end
        A-->>U: RunResponse with request_run_id, steering receipts and answer citations
    else SSE normal completion
        A-->>U: answer
        A->>A: Close Worker runtime while StreamLifetime still owns admission
        opt conversation_id provided
            A->>S: Record actual final answer and bounded citation source snapshot
        end
        A-->>U: done with steering receipts, citations and terminal states
    else SSE suspended
        A->>A: Close Worker runtime while StreamLifetime still owns admission
        A->>S: Save checkpoint, cursor, and pending_job_ids
        A-->>U: suspended with resumable run_id, then done
    else SSE other controlled stop
        A-->>U: error, unless an execution error was already reported
        A->>A: Close Worker runtime while StreamLifetime still owns admission
        opt Limit stop with conversation_id
            A->>S: Record limit feedback linked to the user message
        end
        A-->>U: done
        Note over A,S: Regular Leader stops without a successful answer do not append a partial model answer
    else Unhandled exception or disconnect
        Note over A,U: Delivery of error / done is not guaranteed
    end
    opt SSE completion, failure, or disconnect
        A->>A: StreamLifetime.aclose runs remaining cleanup callbacks
        A->>G: Exit admission even if a cleanup callback fails
    end
    Note over A,L: SSE disconnect neither cancels background Jobs automatically nor creates a checkpoint
    Note over A,G: Incomplete cleanup retains the execution claim, not the Gateway slot
    Note over L,A: Core emits RunEvent and structured logs, evaluation adapters can record JSONL Spans and full traces
```

Direct SSE has a separate buffered response branch; not every output guarantee
of the regular Leader path applies to it unconditionally.

### Disconnect and resource cleanup

The diagrams below separate the shared request middleware from the SSE
endpoint's cleanup callbacks. A completed response followed by http.disconnect
does not trigger cancellation. Sending errors, receive-pump errors, and outer
task cancellation have distinct paths. Verified against local code on 2026-09-13.

#### Request cancellation and middleware exit

```mermaid
sequenceDiagram
    autonumber
    actor X as Outer caller
    participant T as ASGI transport
    participant P as Receive pump
    participant M as Request middleware
    participant A as Inner ASGI app task

    M->>A: Start app task with request ExecutionControl
    M->>P: Start the single receive pump
    Note over M,A: Every cancel() is idempotent<br/>If event is set, return<br/>Otherwise set event before cancelling the live app task

    alt Pump receives http.disconnect
        T-->>P: http.disconnect
        alt response_complete is true
            P->>P: Exit pump without cancelling
        else Response is not complete
            P->>M: Set disconnected and call cancel(client_disconnected)
            P->>P: Exit pump
        end
    else Pump receives an exception
        T-->>P: receive() raises an exception
        P->>M: Save receive_error and call cancel(receive_failed)
    else Response send fails
        A->>M: owned_send(message)
        M->>T: send(message)
        T-->>M: Raise OSError
        M->>M: Set disconnected and call cancel(send_failed)
        M-->>A: Re-raise the send error
    else Outer caller cancels the middleware task
        X->>M: Task.cancel()
        Note over M: Handle CancelledError below
    end

    opt A subsequent owned_receive() enters with disconnected true
        A->>M: owned_receive()
        M-->>A: Replay http.disconnect
    end

    alt Middleware await raises CancelledError
        M->>M: Snapshot externally_cancelled on handler entry
        M->>M: cancel(request_task_cancelled)
        M->>A: _drain(worker) with AnyIO and asyncio shields
        Note over M,A: Repeated cancellation does not abandon the app task
        A-->>M: App task finishes
        alt receive_error is recorded
            M->>M: Select receive_error for propagation
        else externally_cancelled or not disconnected
            M->>M: Select CancelledError for propagation
        else Clean disconnect with no external cancellation snapshot
            M->>M: Consume CancelledError
        end
    else Middleware await raises ExecutionCancelled
        alt disconnected is true
            M->>M: Consume ExecutionCancelled
        else No transport disconnect was recorded
            M->>M: Select ExecutionCancelled for propagation
        end
    else App returns normally or raises another exception
        M->>M: Keep normal completion or propagate the other exception
    end

    M->>P: finally cancels and drains the receive pump
    P-->>M: Pump has exited
    M-->>X: Return or propagate the selected exception
```

The cancellation helper sets the shared event before cancelling the live app
task, and returns immediately if that event is already set. Workers observe the
request through their parent_control chain. The owned_receive replay applies
only to a subsequent call entering after disconnected is true, not an already
blocked queue read.

externally_cancelled is captured when the CancelledError handler is entered.
Repeated cancellations during _drain do not abandon the app task, but do not
refresh that snapshot. receive_error propagation belongs to that handler,
not every exit path.

#### SSE cleanup callbacks and resource ownership

```mermaid
sequenceDiagram
    autonumber
    participant A as SSE endpoint / response
    participant I as Leader calls / tool executor
    participant L as StreamLifetime
    participant C as Endpoint close_runtime
    participant H as close_worker_runtime helper
    participant G as HTTP admission
    participant Q as RequestRun

    A->>L: Register recovery.interrupt callback
    A->>L: acquire(_admission)
    L->>G: Enter admission context
    A->>L: Register close_runtime callback
    Note over A,G: Runtime is running when request cancellation arrives

    alt Async Leader model stream is active
        A->>I: Cancel pending chunk wait and close stream
        I-->>A: Cooperative stream cleanup finishes
    else Isolated Leader tool is active
        I->>I: Observe cancellation and terminate process tree
        I-->>A: Return after reaping or retain pending cleanup handle
    else Owned synchronous Leader call is active
        A->>I: run_in_thread drains the actual thread
        Note over A,G: Keep HTTP slot until thread exit
        I-->>A: Cooperative cancellation or I/O timeout or actual return
    end

    A->>L: finally / response owner calls aclose()
    L->>L: Start or reuse close task and shield it
    L->>C: Execute registered close_runtime callback
    C->>H: close_worker_runtime(orchestrator, execution_policy)
    H->>H: Close Workers and defer unfinished runtime as needed
    loop Leader tool processes still need reaping
        H->>I: cleanup_pending()
        Note over H,G: Keep HTTP admission until Leader reaping is confirmed
    end
    alt Helper raises after its cleanup finally
        H-->>C: Propagate original exception
        C->>Q: preserve_claim()
        C-->>L: Re-raise original exception
    else Helper returns nonempty unfinished IDs
        H-->>C: Return unfinished IDs
        C->>Q: preserve_claim()
        C-->>L: Raise RuntimeError for incomplete Worker cleanup
    else Helper returns no unfinished IDs
        H-->>C: Return empty list
        C-->>L: Return normally
    end
    Note over L,G: ExitStack continues even when a callback raises
    L->>G: Exit registered admission context
    L->>Q: Execute registered recovery.interrupt callback
    alt Request not started or already settled
        Q->>Q: No-op
        Note over Q: Includes preserved claim and completed or suspended records
    else Started and not settled
        Q->>Q: Save INTERRUPTED metadata and release claim
        Note over Q: Preserve original task without a replay checkpoint
    end
```

close_worker_runtime handles resource cleanup and deferred Worker ownership.
The SSE endpoint's close_runtime wrapper handles preserve_claim and the
RuntimeError for unfinished Workers. StreamLifetime invokes the registered
RequestRun.interrupt callback through ExitStack; it does not implement that
business operation itself.

HTTP admission and Worker capacity are separate. Leader calls and pending
Leader tool processes retain HTTP admission until actual execution/cleanup
finishes. Unfinished Workers can continue under the shared cleanup supervisor,
retaining their Worker slots until STOPPED. The supervisor does not finalize
preserved recovery claims.

StreamLifetime shields its close task rather than making aclose immune to
cancellation. Its idempotent stack remains responsible for admission release,
including when the response body never starts or a cleanup callback raises.

For non-streaming /api/run, the execution thread owns admission in a context
manager. Later session/checkpoint writes can occur after that slot is released,
while remaining owned until they finish. SSE instead uses the response lifetime
and callback order shown above.

Persistence depends on timing: SSE with a conversation records the question at
stream start, and stores an assistant answer only if its finalization path is
reached. Cancelled ReAct results skip the completion memory hook, but already
completed writes are not undone and already started owned writes are drained.
Durable Jobs and shared MCP/database services keep their independent lifetimes.

See the [full disconnect cleanup diagrams](docs/disconnect-cleanup-sequence.md)
for the separate Worker cleanup sequence, queue cancellation, and recovery
details, and [HTTP request cancellation](docs/request-cancellation.md) for
implementation and verification notes.

The detailed disconnect diagrams still show the former blocking admission
context; the [current admission flow](#concurrency--observability) uses async
tickets owned by the request or stream lifetime. Worker cleanup ownership is unchanged.

## Implementation Scope and Important Interview Distinctions

Medical corpus download/import, provenance, Markdown chunking, embedding-cache
configuration, and local validation results are documented in
[docs/medical-corpus.md](docs/medical-corpus.md).

Markdown tables retain v4 row semantics in the v5 chunker: small tables stay whole, large tables use row
groups, embeddings use table descriptions, and keyword retrieval retains exact
values. Input and evidence budgets preserve whole rows. See
[docs/rag-tables.md](docs/rag-tables.md) for source mapping, limits, and reindexing.

Long prose, including medical paragraphs, uses bounded v5 slices with exact
normalized-parent coverage checks. Retrieval expands each matched core with its
immediate neighbors from the same parent, merges overlapping source windows, and
records what actually fits the answer budget. See the [v5 long-text implementation and A/B experiment](docs/rag-long-text-v5.md)
and the earlier [chunking audit](docs/rag-chunking-audit-2026-09-11.md).

Existing parent chunks can be exported with their source headings and rebuilt
into a separate v5 database. See the [parent-based corpus rebuild](docs/rag-parent-rebuild.md)
for the offline command, the completed 1,028-document migration, and paired
database/cache configuration.

| Capability | Current implementation boundary |
|---|---|
| Synchronous and SSE paths | Share the ReAct state machine, but differ in transport, conversation persistence, and disconnect behavior |
| Recovery | Resume saved suspension checkpoints, not automatic persistence after every step or recovery from any crash |
| Multiple Agents | Local Leader/Worker orchestration, no implemented cross-service A2A protocol |
| Background Jobs | Default to process mode; explicit cooperative mode cannot forcibly stop threads |
| Hard timeouts for regular tools | Require explicit process isolation and a declaration that the tool is safe to isolate |
| Stagnation and pagination control | Require configured read/pagination semantics, not enabled for every tool by default |
| Cross-turn budgets | Require application-managed ledger reuse; the same conversation ID does not imply a shared cumulative budget |
| RAG parent chunks | v5 plain-text hits read bounded neighbor windows from their parent; legacy chunks retain core-only formatting |
| Evidence states | Heuristic checks and response rules, not hard guarantees of factual correctness or business authorization |
| Full traces | Core events/logs and evaluation JSONL Spans are not the same default persistence switch |
| Skills | Opt-in local, read-only workflow packages for Leader and fallback generalist; bounded loading, protected instructions, independent activation state; specialist Workers do not inherit them |
| Supplemental instructions | Durable run-scoped queue; safe-point insertion and final-commit race are serialized; started calls and tool batches continue, and existing Workers retain their original dispatch instructions |
| Message attachments | Authenticated multipart stream path with a configured sandbox; extracted text is untrusted run context, not corpus publication; file lifetime follows sandbox mode |
| Answer sources | Bounded, answer-scoped mappings of delivered evidence windows; citation presence does not verify claim support or reproduce the prompt after compression |

## Code References

- [Memory consolidation](docs/memory-consolidation.md): two-phase evidence extraction, versioned updates, durable conflict review, and scoped retrieval.
- [Feedback and reviewed experience](docs/feedback-experience.md): manual case reflection, evidence-bound publication, and explicit versioned context selection.
- `app/server.py`: `_plan_run`, `_run_direct`, `_build_leader_runtime`, `run`, `stream`, and `resume_run`.
- `agent/trigger/react_loop.py`: context preparation, Think/Act, model-effect execution, cursors, terminal states, and memory callbacks.
- `agent/trigger/router.py` and `agent/trigger/gateway.py`: routing fallback and admission.
- `agent/skills/` and [Skill guide](docs/skills.md): local package discovery, routing selection, bounded reading, and run-state validation.
- `agent/rag/chunking.py`, `repository.py`, `retrieval.py`, `pipeline.py`, and `context.py`: chunking, indexing, retrieval, parent lookup, and actual model context.
- `agent/token_budget.py` and `agent/retry.py`: reservations, settlement, unknown usage, and provider retries.
- `agent/tools.py`, `agent/tool_execution.py`, and `agent/progress.py`: tool validation, execution isolation, pagination, and stagnation.
- `agent/multi_agent/orchestrator.py`, `agent/jobs/runner.py`, and `agent/jobs/tools.py`: distinct Worker and Job lifecycles.
- `agent/state/checkpoints.py`, `agent/memory/context.py`, and `agent/memory/manager.py`: checkpoints, conversations, and long-term memory.
- `agent/state/steering.py`, `app/attachments.py`, and `app/citations.py`: supplemental instructions, session attachments, and answer-scoped source mappings.
- `docs/reliability-fixes.md`, `docs/agent-design-bug-fixes.md`, and `BUGS.md`: known limitations and repair records.
