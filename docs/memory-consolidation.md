# Evidence-based memory consolidation

Long-term memory separates extracted evidence from the current facts an agent
can retrieve. Semantic similarity retrieves possible matches; it does not
authorize replacement. This adapts the evidence, recency, and uncertainty rules
in [Codex's official consolidation prompt](https://github.com/openai/codex/blob/3d2ee51ca2d5db578f328aa75e20aa22c0197c9a/codex-rs/memories/write/templates/memories/consolidation.md)
to this project's structured SQLite repository.

```mermaid
flowchart TD
    A[Completed user task] --> B[Phase 1: bounded atomic extraction]
    B --> C{Storage policy}
    C -->|Skip| X[No persistence]
    C -->|Permission required| P[Process-local permission request]
    P -->|User permits storage| D[Durable EXTRACTED evidence]
    C -->|Approved| D
    D --> E[Same scope and kind: fact key plus vector candidates]
    E --> F[Phase 2: evidence and time comparison]
    F --> G[Persist decision and expected record versions]
    G -->|Duplicate| H[Add supporting evidence]
    G -->|New fact| I[Insert current record]
    G -->|Supported update| J[Atomic version replacement]
    G -->|Uncertain| K[Durable conflict review]
    K --> L[User selects complete records to replace or keeps existing]
    L --> M[Check reviewed versions in transaction]
    M --> J
    H --> N[Current authoritative records]
    I --> N
    J --> N
    N --> O[Compact search and summary]
    O --> Q[On-demand memory details and sources]
    K --> O
```

## Enable it

Configure the existing long-term-memory embedding endpoint and enable memory:

```dotenv
ENABLE_LONG_TERM_MEMORY=1
MEMORY_DB_PATH=data/memory.sqlite
MEMORY_PIPELINE=consolidated
MEMORY_EXTRACT_IMPLICIT=0
```

`MEMORY_EMBEDDING_MODEL`, `MEMORY_EMBEDDING_API_KEY`, and
`MEMORY_EMBEDDING_BASE_URL` retain the existing RAG/OpenAI fallback rules in
`.env.example`. Extraction and semantic comparison use the existing configured
fast model. Restart the application to apply configuration. The implementation
does not enable memory or modify a local `.env` automatically.

`consolidated` is the default when long-term memory is enabled. `legacy` keeps
the explicit-request extractor and deterministic comparison; unstructured legacy
records retain additive behavior. MemoryManager itself still defaults to a
no-op extractor and a deterministic consolidator for dependency-free library
usage and tests.

By default, only explicit `remember ...` / `记住 ...` requests are extracted.
`MEMORY_EXTRACT_IMPLICIT=1` also allows extraction from other current user
messages. Storage policy still applies: unrequested user statements need
permission, and default policy rejects model-inferred facts. This switch does
not grant blanket permission to store everything said by either participant.

## Evidence and current views

- Phase 1 returns at most eight atomic candidates from the current user task.
  Each carries a verbatim source quote, run reference, fact key/value, scope,
  observation time, temporal context, and evidence category. Assistant answers
  are not supplied as user evidence. Credentials and negative remember requests
  are filtered by this extractor.
- All approved candidates in a completed batch are journaled before any of them
  enters retrieval or consolidation. Unconfirmed sensitive candidates remain in
  the existing process-local permission queue; they are not written to the
  durable evidence journal.
- The existing database gains a JSON-backed proposal table. Its lifecycle is
  `EXTRACTED → PENDING → APPLIED/REJECTED`. A candidate's source payload remains
  unchanged when its decision changes. A conflict remains PENDING.
- Current records reference their supporting evidence IDs. Repeated observations
  add provenance to one current record instead of duplicating the fact. Those
  references are not assumed to be statistically independent votes.
- Updates create a new record and mark the previous version SUPERSEDED in the
  same transaction. Old versions and their evidence remain available for audit.
  Physical deletion after the existing tombstone grace period also removes
  evidence owned by the deleted record, preserving evidence still shared by
  another active record.

## Conflict decisions

| Situation | Default behavior |
| --- | --- |
| Same scoped content or same atomic value with compatible temporal context | Aggregate provenance; retain one current record |
| Different independent fact or explicitly different project scope | Store separately |
| Same fact key, newer current user-stated/verified evidence of at least equal strength | Replace one atomic current version |
| Older, tied, inferred, historically qualified, or otherwise ambiguous evidence | Keep current memory and persist a conflict |
| Model suggests replacing an old unstructured/compound record | Require explicit review |
| Pin-protected memory | Require an explicit replacement decision |
| Malformed model result, unsupported reference, or ambiguous semantic comparison | Defer to review instead of applying an unchecked relation |

An observation timestamp is separate from `updated_at` and `last_accessed_at`.
Reading or re-embedding a record never makes its factual evidence newer.
Historical statements are marked in search and detail output and do not refresh
the date of a current fact. Observation time is not a full valid-time interval
model; temporal classification still depends on extraction quality.

The Memory panel shows the candidate, old records, source quotes, evidence
categories, and observation times. Storage permission and conflict resolution
are separate actions. Permission to save a health-related statement does not
implicitly approve replacing an existing fact.

Only a unique matching fact key is preselected for replacement. Ambiguous
neighbors and compound records require selecting **Replace this entire memory**.
The request carries those explicit record IDs. Nearby evidence that is not
selected stays active. A version change between review and confirmation returns
409 and applies no replacement; the user can dismiss that stale request and
submit a fresh correction.

## Reads, recovery, and limits

`memory_search` returns compact scoped entries with evidence/time labels and
unresolved-conflict warnings. `memory_details` returns the full current entry,
up to eight source records, and related pending contradictions. The UI's short
summary is derived from current rows rather than a separately persisted summary
that could drift from its sources. Both tools enforce namespace and user scope.

Startup rebuilds the derived vector index and resumes up to eight EXTRACTED
proposals. The library's `resume_consolidation()` can process further bounded
batches. A failure after planning leaves a visible PENDING change for review.
Index publication failure never rolls an already committed database update back;
the current manager repairs its derived index on a subsequent recall.

This is a two-phase pipeline inside the existing completion hook, not a new
background scheduler or an exact copy of Codex's file hierarchy. Model calls
can add final-answer latency. Extraction uses one bounded call; comparison can
use one additional call per candidate when deterministic rules are insufficient.
Nested token budgets remain charged, and cancellation propagates. Older custom
providers without `chat_with_budget` have response-length checks but cannot be
forced to respect a provider-side completion cap.

The repository serializes decision commits across SQLite connections, but each
process still owns its own derived vector index. This remains a single-user,
small-scale application: candidate scans are scoped Python/SQLite operations,
not a distributed retrieval service. Existing unstructured memories are read
compatibly and are not bulk re-extracted or rewritten on upgrade.

## API and implementation map

| API | Purpose |
| --- | --- |
| `GET /api/memory` | Current records and compact summary |
| `GET /api/memory/conflicts` | Durable pending changes with related evidence |
| `POST /api/memory/conflicts/{id}/resolve` | `resolution`: `keep_existing` or `use_candidate`; optional explicit `replace_record_ids` |
| `GET /api/memory/pending` | Separate process-local storage permission requests |
| `POST /api/memory/pending/{id}/confirm` | Permit storage, then still run consolidation |
| `POST /api/memory/pending/{id}/reject` | Reject storage permission |

The core modules are `agent/memory/extraction.py`, `consolidation.py`,
`manager.py`, `models.py`, and `repository.py`. Adapted runtime prompts live in
`agent/memory/prompts/`. Offline tests cover extraction, temporal/conflict
decisions, transactions, interrupted batches, index failure, user isolation,
API/SSE wiring, and browser review behavior.
