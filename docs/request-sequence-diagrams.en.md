# Agent Harness: Sequence Diagrams from User Question to Response

Verified against the local implementation on 2026-09-17. These diagrams cover the main reachable branches and error exits of a question-answering request, rather than every exception type in third-party libraries. Initialization, corpus ingestion, and memory-management endpoints do not run on every question.

Reading guide: solid arrows indicate calls; dashed arrows indicate returns. `alt` marks alternative branches, `opt` marks conditional behavior, and `loop` marks repetition. A stop branch ends its enclosing run; it does not continue through subsequent normal-path steps. Components with the same name across diagrams represent the same responsibility, not additional services.

Skill routing, protected context, and checkpoint-validation branches were added on 2026-09-08. See the [Skill guide](skills.md) for configuration, examples, limits, and security boundaries.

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
    Note over U,A: POST /api/run or GET /api/stream
    alt Invalid request fields
        A-->>U: HTTP 422, runtime not entered
    else Valid request
        A->>G: Acquire execution slot if Gateway is enabled
        alt Rate limited / Queue full / Service unavailable
            G-->>A: GatewayError
            A-->>U: HTTP 429 / 503
        else Admission granted
            opt Skills enabled
                A->>A: Parse explicit dollar-name selections from the original question
                A->>A: Validate explicit names and selection limit before routing
                Note over A,R: Invalid explicit selection returns HTTP 422 without a router model call
            end
            A->>R: Plan question with enabled Skill name/description catalog
            alt Router disabled
                R-->>A: ReAct with initial RAG injection allowed
            else Valid classification
                R-->>A: direct / retrieval / react, normalized question, skill_names
            else Classification fails or output is invalid
                R-->>A: ReAct with original question, no mandatory initial retrieval
            end
            opt Skills enabled
                A->>A: Re-resolve original explicit selections and merge valid router selections
                Note over A,R: Explicit selections have priority and survive disabled or failed routing
                A->>A: Selected Skill disables direct, preserves needs_retrieval
            end
            opt direct route, act_on_direct enabled, and no selected Skill
                A->>L: Direct answer path without tools
                alt Escalation sentinel returned
                    L-->>A: Tools needed, enter full ReAct
                else No escalation requested
                    L-->>A: Direct-path run result
                end
            end
            opt No direct return, or direct path escalates
                A->>L: Build Leader, tools, root budget, and context providers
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

During prior ingestion, sections become parent chunks and their contents are split into child chunks. Each child stores `parent_chunk_id`. Both levels are persisted, while BM25/Dense index only child chunks. The default v5 plain-text format records core source spans and neighboring `context_spans`; context assembly validates these windows against the stored source, merges overlaps, and delivers whole windows within its token budget. Legacy or non-plain chunks retain their child text. Retrieval status and delivered-context status can differ when a window is omitted. The current `parallel` decomposition label denotes logical independence, not concurrent scheduling.

## 3. Context Preparation and the ReAct Main Loop

```mermaid
sequenceDiagram
    autonumber
    participant A as API / Orchestrator
    participant L as ReActLoop
    participant C as Context / Session / Compression
    participant M as Budgeted Model Call, Diagram 4
    participant T as Tool Execution, Diagrams 5-7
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
            L->>M: CallModel with messages and tool schemas
            M-->>L: Model response / Controlled error / Exception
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
                    L->>L: Accept final answer, finished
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

`par` indicates permitted concurrency, bounded by the thread-pool limit. Leader inspection and cancellation can interleave with Worker execution. A `wait_subagents` timeout is a recoverable error; unlike `await_jobs`, it does not automatically produce a resumable checkpoint.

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
                A->>C: claim(run_id, owner), atomically increment revision
                alt Checkpoint missing or already consumed
                    C-->>A: Not found
                    A-->>U: HTTP 404
                else Another executor holds the claim
                    C-->>A: Claim rejected
                    A-->>U: HTTP 409
                else Claim succeeds
                    C-->>A: owner, revision, and checkpoint
                    A->>A: Acquire admission and build execution environment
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
See [the semantic dictionary flow](memory-consolidation.md#semantic-fact-key-dictionary)
for extraction, publication, and recovery behavior.

Memory writes separate extracted evidence from the current facts available for
retrieval. Fact keys and cosine similarity find possible matches; evidence,
scope, and time determine whether to add, reinforce, update, or request review.
The diagram below adapts Codex's evidence-based consolidation approach to this
project's structured storage. See [Memory consolidation](memory-consolidation.md)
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
instructions. See [memory details](memory-consolidation.md) for boundaries.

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
        A-->>U: routing (classification, normalized question, actual plan)
    end
    loop Events during execution
        L-->>A: RAG_COMPLETED / THINK / TEXT / TOOL / REFLECTION / ERROR
        opt SSE path
            A-->>U: rag_result / think_start / text / tool_call / tool_result / reflection / error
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
        A-->>U: RunResponse
    else SSE normal completion
        A-->>U: answer
        A->>A: Close Worker runtime while StreamLifetime still owns admission
        opt conversation_id provided
            A->>S: Record actual final answer
        end
        A-->>U: done, including main-task and subtask terminal states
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

Cancelling the wait for synchronous `/api/run` also cannot automatically kill its thread. The actual execution thread's context owns admission and exits it before endpoint-level checkpoint or conversation persistence. SSE keeps admission until `StreamLifetime` closes. Both paths exit admission even when runtime cleanup reports failure; unfinished resources retain execution ownership separately. On resume, cancellation after completed cleanup marks the run `INTERRUPTED`, clears replay state, and releases its claim, while unfinished cleanup or an unknown outcome retains the claim. Direct SSE has a separate buffered response branch; not every output guarantee of the regular Leader path applies to it unconditionally.

## Implementation Scope and Important Interview Distinctions

| Capability | Current implementation boundary |
|---|---|
| Synchronous and SSE paths | Share the ReAct state machine, but differ in transport, conversation persistence, and disconnect behavior |
| Recovery | Resume saved suspension checkpoints, not automatic persistence after every step or recovery from any crash |
| Multiple Agents | Local Leader/Worker orchestration, no implemented cross-service A2A protocol |
| Background Jobs | Default to process mode; explicit cooperative mode cannot forcibly stop threads |
| Hard timeouts for regular tools | Require explicit process isolation and a declaration that the tool is safe to isolate |
| Stagnation and pagination control | Require configured read/pagination semantics, not enabled for every tool by default |
| Cross-turn budgets | Require application-managed ledger reuse; the same conversation ID does not imply a shared cumulative budget |
| RAG parent chunks | v5 plain-text context expands verified neighboring source windows and merges overlaps within a token budget; legacy or non-plain chunks retain child text |
| Evidence states | Heuristic checks and response rules, not hard guarantees of factual correctness or business authorization |
| Full traces | Core events/logs and evaluation JSONL Spans are not the same default persistence switch |
| Skills | Opt-in local, read-only workflow packages for Leader and fallback generalist; bounded loading, protected instructions, independent activation state; specialist Workers do not inherit them |

## Code References

- `app/server.py`: `_plan_run`, `_run_direct`, `_build_leader_runtime`, `run`, `stream`, and `resume_run`.
- `agent/trigger/react_loop.py`: context preparation, Think/Act, model-effect execution, cursors, terminal states, and memory callbacks.
- `agent/trigger/router.py` and `agent/trigger/gateway.py`: routing fallback and admission.
- `agent/skills/` and [Skill guide](skills.md): local package discovery, routing selection, bounded reading, and run-state validation.
- `agent/rag/chunking.py`, `repository.py`, `retrieval.py`, `pipeline.py`, and `context.py`: chunking, indexing, retrieval, parent lookup, and actual model context.
- `agent/token_budget.py` and `agent/retry.py`: reservations, settlement, unknown usage, and provider retries.
- `agent/tools.py`, `agent/tool_execution.py`, and `agent/progress.py`: tool validation, execution isolation, pagination, and stagnation.
- `agent/multi_agent/orchestrator.py`, `agent/jobs/runner.py`, and `agent/jobs/tools.py`: distinct Worker and Job lifecycles.
- `agent/state/checkpoints.py`, `agent/memory/context.py`, and `agent/memory/manager.py`: checkpoints, conversations, and long-term memory.
- `docs/reliability-fixes.md`, `docs/agent-design-bug-fixes.md`, and `BUGS.md`: known limitations and repair records.
