# Rebuilding the RAG corpus from parent chunks

`python -m app.rag_rebuild` exports the active corpus and rebuilds it with the
v5 chunker in a new SQLite database. The command is offline: it constructs no
model or embedding provider and does not generate embeddings. The source
database remains unchanged.

## How source content is preserved

The command opens the source through a SQLite `mode=ro` connection and creates
a consistent SQLite backup at `source.snapshot.sqlite`. This snapshot retains
all document statuses and their chunks, including superseded history. Only
`ACTIVE` documents are exported for reimport into the new database.

For each active document, the exporter sorts its original parent chunks by
character offset and verifies that each parent's text exactly matches its
slice of `Document.normalized_content`. It inserts the intervening source
slices from that same normalized document, preserving headings and blank
lines that parent bodies omit. It then checks the reconstructed document and
its checksum against the stored normalized source. A gap that overlaps
substantive body text under v5 parsing is rejected; missing body content is not
silently replaced with a newly accepted source slice.

The new documents retain their original raw content and source metadata.
Document and chunk IDs are regenerated, and `rag_rebuild_history` records the
old document ID, source database, snapshot, original chunker version, and
rebuild time. The new database contains the active corpus only; historical
versions remain available in the original database and snapshot.

The export directory contains:

| Artifact | Content |
| --- | --- |
| `source.snapshot.sqlite` | Complete source database snapshot, including history |
| `documents.jsonl` | Original active document payloads |
| `parents.jsonl` | Original parent payloads for active documents |
| `documents/00001.md`, etc. | Reconstructed normalized documents, including source headings and blank lines |
| `manifest.json` | Status, counts, checksums, old/new IDs, source gaps, and validation results |

Source normalization is not a promise of raw byte identity. Exported Markdown
matches the stored normalized source; the original raw text remains in the
document payloads and database snapshot.

## Running the offline command

Run from the repository root with fresh output paths. The completed
2026-09-12 rebuild used:

```text
python -m app.rag_rebuild --source-db data/rag.sqlite --export-dir data/rag_exports/parents-20260912 --target-db data/rag-v5-20260912.sqlite
```

Those output paths now exist. Repeating the command with them is intentionally
rejected; choose new paths for another run. Existing export directories,
target databases, conflicting target sidecars, and source/output path aliases
are refused.

`--max-context-tokens` defaults to `8192`. This command uses UTF-8 byte counting
as its conservative embedding-input budget, including each child's document
metadata and section context. It does not call a tokenizer service.

Documents or parents carrying `parsing` or `context_parsing` metadata are
rejected. Parsed PDF/image provenance needs an explicit provenance rebuild;
this plain-text command does not manufacture page or region mappings for new
chunks.

## Status and serving readiness

The manifest progresses through `exporting`, `preflight`, `building`, and
`complete`. Successful completion records `target_ready: true`, counts, a
target checksum, and `sqlite_quick_check: "ok"`.

Here, `target_ready` means that the offline corpus rebuild completed. It does
not establish embedding-cache or retrieval readiness. The command reports
`embeddings_built: false`; embedding generation is a separate operation.

Failures after export initialization are recorded, when storage permits, as `failed` with
`target_ready: false` and an error. A failure during publication can leave a
partially populated target database. Keep the export and snapshot for
diagnosis, use fresh output paths for a retry, and never configure a failed or
incomplete target to serve requests. Path checks can fail before a manifest is
created.

## Completed rebuild on 2026-09-12

| Measure | Source | Rebuilt corpus |
| --- | ---: | ---: |
| Active documents | 1,028 | 1,028 |
| Historical documents | 36 superseded | Retained in source and snapshot |
| Active parent chunks | 3,283 | 3,308 |
| Active child chunks | 3,863 | 3,437 |

The source audit found no parent-text mismatches, overlapping parents,
substantive coverage gaps, or broken active child-to-parent references. All
1,064 source documents passed raw-to-normalized and normalization-idempotence
checks. The active corpus had 124,513 characters outside parent bodies;
these consisted only of Markdown headings and blank lines and were preserved
during reconstruction. No parsed-provenance metadata was present.

The rebuild module's test suite passed **26 tests**. The migration produced
these artifacts:

| Artifact | Path |
| --- | --- |
| New corpus database | `data/rag-v5-20260912.sqlite` |
| New embedding cache | `data/rag_embeddings-v5-20260912.sqlite` |
| Export and manifest directory | `data/rag_exports/parents-20260912` |
| Portable text export (without SQLite files) | `data/rag_exports/parents-20260912.zip` |
| Full validation report | `data/rag_exports/parents-20260912/validation.json` |

A separate operation using the existing embedding
provider populated the new cache with **3,435 unique v5 inputs**: **57** reused
cached embeddings and **3,378** newly generated embeddings, each with
**1,024 dimensions**. There are two repeated input occurrences across the 3,437
child chunks, so the unique cache-input count is smaller than the child count. This provider
operation is separate from `app.rag_rebuild` and does not make the CLI an
embedding-generation command.

Independent validation compared every rebuilt document's raw and normalized
content, checksum, source metadata, version, and dates against the snapshot.
All 2,268,498 normalized characters were preserved. All 1,028 documents passed
v5 chunk validation, and all 3,437 child vectors loaded through a cache-only
provider that rejects remote calls. The dense index passed a known-passage
self-retrieval check. Three lexical queries returned verifiable source windows
for asthma, blood glucose, and high blood pressure. These checks establish
data fidelity and retrieval operation, not clinical answer accuracy.

The completed run's manifest was supplemented with `embeddings_built: true`,
the cache path, and `validation_status: "passed"` after that separate validation.
The standalone CLI continues to report only its offline work. Original corpus,
cache, and `.env` checksums remained unchanged.

## Selecting the new database and cache

The current `.env` was not switched by this rebuild. Before a future cutover,
verify the completed manifest, source fidelity, cache coverage and model
compatibility, and retrieval behavior against the new pair. Update both paths
together:

```dotenv
RAG_DB_PATH=data/rag-v5-20260912.sqlite
RAG_EMBEDDING_CACHE_DB_PATH=data/rag_embeddings-v5-20260912.sqlite
```

Retain the existing embedding model and provider endpoint settings that were
used to populate this cache. Do not substitute a different model merely
because its output has the same dimension. Preserve the original database and
cache so a rollback can restore their paired configuration. This document and
the rebuild command do not change the running application's configuration.
