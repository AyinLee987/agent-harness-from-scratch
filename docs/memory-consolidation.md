# Evidence-based memory consolidation

Long-term memory separates extracted evidence from the current facts an agent
can retrieve. Semantic similarity retrieves possible matches; it does not
authorize replacement. This adapts the evidence, recency, and uncertainty rules
in [Codex's official consolidation prompt](https://github.com/openai/codex/blob/3d2ee51ca2d5db578f328aa75e20aa22c0197c9a/codex-rs/memories/write/templates/memories/consolidation.md)
to this project's structured SQLite repository.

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

## Enable it

Configure the existing long-term-memory embedding endpoint and enable memory:

```dotenv
ENABLE_LONG_TERM_MEMORY=1
MEMORY_DB_PATH=data/memory.sqlite
MEMORY_DICTIONARY_DB_PATH=data/memory_dictionary.sqlite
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

## Semantic fact-key dictionary

The consolidated server pipeline shares a `SemanticDictionary` between the
extractor and manager. Authoritative attribute definitions live in
`MEMORY_DB_PATH`, in the same repository and commit transaction as the facts.
`MEMORY_DICTIONARY_DB_PATH` holds derived document embeddings and remains
compatible with older dictionary files. A definition is a `fact_key`, its
`kind`, and a generic `description`: for example, `location.current_city`
describes the user's current primary city of residence. Actual city values and
source quotes belong in the memory repository, not in definitions. Definitions
are separated by namespace and authenticated subject; they are reusable across
that user's conversations and project scopes, not exposed to other users.

New keys must have exactly two nonempty segments, `domain.attribute`. Each
segment matches `[a-z][a-z0-9_]*`; the complete key is at most 120 characters.
Domain names are open-ended, but attributes should distinguish the relation,
not just the value type: `location.birth_city`, `location.current_city`, and
`work.office_city` are different even when all values name the same city.
Personal names, concrete values, and project identifiers do not belong in a
key. These semantic restrictions are prompt guidance; syntax checks alone do
not prove that a selected attribute is correct or that a description is generic.

The server enables six small, generic starter definitions, including those
three city attributes, response language, response length, and time zone. They
are schema suggestions, not assertions about a user's location or preferences.
Standalone SDK dictionaries remain empty unless constructed with
`include_common_definitions=True`. Existing scoped definitions take precedence
over a conflicting starter definition. Existing keys are never renamed: older
one-level or multi-level keys may still be reused when that exact scoped key
already exists, while newly invented keys must obey the two-level convention.

Before generating keys, extraction always retrieves matching definitions for
the current task and supplies them to the fast model. Each dictionary lookup
embeds the query, computes raw cosine similarity against definition embeddings,
drops scores below **0.8**, sorts descending, and returns at most **20** matches.
Exactly 0.8 is included; fewer than 20 matches are not padded. Dropping a search
hit never deletes a memory or rejects the current user statement. This uses the
existing memory embedding provider for dense RAG-style retrieval, independently
of the medical document retrieval/reranking pipeline.

The extractor also retrieves matches for each atomic `fact_description`, so a
multi-topic task cannot hide an attribute behind a diluted whole-task vector.
It reuses matching keys with the same meaning and kind. A bounded batch model
call can resolve alternate key spellings against these retrieved definitions;
it may select only offered keys or retain its proposed new key when none is
equivalent. Similar topics, such as birthplace and current residence, must not
be merged on cosine score alone. New definitions are limited to 300 characters;
the prompt excludes personal values, names, project names, and source quotes.
Malformed responses fall back to the existing unstructured explicit-request
path without publishing a definition.

Learned definitions commit atomically with their approved current memory and
proposal outcome. Rejected candidates, unconfirmed sensitive statements,
inferred facts skipped by policy, and pending conflicts do not teach new
definitions. The repository's write transaction rechecks the definition
against all project scopes for that user and kind. If another writer acquired
the key with a different meaning, no new fact is committed and no old fact is
superseded; the losing proposal remains pending as a conflict. This applies to
normal writes, duplicate reinforcement, and manual conflict resolution, even
through separate SQLite connections. A caller's earlier lookup is not the
atomicity guarantee.

`MemoryManager` binds its dictionary to the repository's `MemoryDefinitionStore`
interface. `SemanticDictionary.get()` returns a `MemoryFactDefinition` without
requiring embeddings; search results still contain scored vector entries. A
missing or failed vector-cache publication does not undo a committed fact or
hide its authoritative key meaning. Search can rebuild the missing vector,
and the manager retries cache publication during recovery. Existing scoped
cache entries are imported lazily under the repository's immutable-definition
checks; conflicting cache meanings never override authoritative definitions or
an incompatible active record. Existing records are not silently renamed or
rewritten during this compatibility path. Custom repositories using the
dictionary must implement the same atomic definition-commit contract.

A later deletion of a fact still does not delete its generic schema key. The
prompt's generic-description rule, existing credential screening, approval
policy, and user isolation provide partial protection, not a complete detector
for personal information. Definition revisions, deletion provenance, and
privacy cleanup are not introduced by this naming/atomicity change. In
particular, a personal value missed by screening can still survive in a learned
description; do not treat the dictionary as guaranteed free of personal data.

`memory_dictionary_search(query)` exposes the same search as a read-only tool
to the Leader and generalist. Its JSON result includes keys, descriptions,
kinds, and scores; namespace, subject, threshold, and result limit are bound by
the runtime, not model arguments. This tool supplies schema suggestions, not
facts about a user. It cannot author arbitrary definitions or replace
`memory_search` and `memory_details`; reads may initialize configured starter
definitions, import legacy entries, or repair derived vectors. Extraction
performs retrieval automatically, so key reuse
does not depend on the main answering model choosing to call the tool.

The dictionary caches vectors with their embedding model ID and refreshes
them on a provider-model change. SQLite definitions are visible across service
instances, but semantic lookup still scans the scoped entries exactly. The
fixed 0.8 cutoff is a similarity threshold, not a calibrated probability; key
selection still depends on model judgments, without adding a new verifier
model call. Concurrent proposals can still
create differently named, equivalent keys. The implementation does not claim
automatic global synonym normalization or rewrite existing facts.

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

## Retired numeric scores

`MemoryCandidate` and `MemoryRecord` no longer expose `confidence` or
`importance`. The extractors previously assigned fixed values rather than
calculating calibrated probabilities or importance. Storage and consolidation
continue to use evidence category, source trust, observation time, scope, and
pin protection. The compact memory summary sorts pinned records first, then by
newest observation time; vector search remains cosine-ranked.

SDK callers must stop passing the removed constructor arguments. SQLite readers
accept old records and proposals by ignoring only these two legacy attributes
at the record root or inside a proposal's `candidate`. Same-named properties
inside user metadata are preserved. New writes do not recreate the attributes.

To remove the obsolete properties from an existing database, use the standalone
stdlib-only migration from the project root. Supply absolute paths, replacing
the examples below with the configured `MEMORY_DB_PATH` and a new backup path:

```text
python scripts/migrate_memory_scores.py --database "ABSOLUTE_MEMORY_DB_PATH"
python scripts/migrate_memory_scores.py --database "ABSOLUTE_MEMORY_DB_PATH" --apply --backup "ABSOLUTE_NEW_BACKUP_PATH"
```

The first command is read-only. Before applying, stop all application and SDK
writers, and deploy the updated code so an old process cannot write the scores
back. The apply command refuses an existing backup path, creates a consistent
SQLite backup, and removes the exact JSON properties from all record and
proposal states in one transaction. It checks that all other stored values and
tables remain unchanged before committing; errors roll back the migration.
An already-clean database needs no data changes. Output contains aggregate
counts and paths, not memory contents.

IDs, statuses, versions, content hashes, source evidence, and replacement links
are not changed. Neither embeddings nor dictionary definitions need rebuilding
for this migration, and session/checkpoint databases are outside its scope.
Keep the backup for recovery and verify the migration before restarting the
application. Legacy-reader compatibility also permits opening an older backup.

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
can add final-answer latency. Extraction uses one bounded call, plus at most
one bounded batch call for dictionary key resolution and definition/query
embeddings. Comparison can use one additional call per candidate when
deterministic rules are insufficient.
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

The core modules are `agent/memory/dictionary.py`, `extraction.py`, `consolidation.py`,
`manager.py`, `models.py`, and `repository.py`. Adapted runtime prompts live in
`agent/memory/prompts/`. Offline tests cover extraction, temporal/conflict
decisions, transactions, interrupted batches, index failure, user isolation,
API/SSE wiring, and browser review behavior.
