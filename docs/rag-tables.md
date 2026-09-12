# Markdown table ingestion

The `medical-parent-child-v5` chunker retains v4 table semantics independently from surrounding prose. A small table is returned intact. A large table has a complete parent and bounded child row groups that repeat its header and explicitly associated qualifiers. No row is split midway through a cell. The new bounded prose and neighbor-window behavior is described in [long-text v5](rag-long-text-v5.md).

## Stored text and retrieval text

- `Chunk.text` contains the original table or row group, including header, separator, and attached qualifiers. Its offsets refer to `Document.normalized_content`; parsed source regions are preserved separately.
- `Chunk.contextual_text` contains document context, table title (or section fallback), the header, first nonempty cell from each row as its identifier, and explicit qualifiers. These deterministic descriptions are embedded instead of the full numeric table.
- BM25 indexes both the description and table body so exact identifiers and values remain searchable. Dense retrieval alone cannot guarantee a match for a value omitted from its description.
- `table_id` is the complete table parent's ID. Child metadata contains the row interval, total row count, completeness flag, and precise source spans. Parent lookup does not automatically inject a potentially enormous table.

Titles and descriptions are not model-generated summaries. Table bytes remain in the source asset/raw document; canonical Markdown processing retains pipe-bearing lines before Unicode compatibility normalization, normalizes line endings, and removes trailing whitespace. This prevents literal fullwidth pipes/backslashes from becoming new delimiters.

## Qualifiers and unsupported structures

Adjacent, explicitly labelled captions (`Table:` / `Table 1:` / `表1：`), scope/unit lines (`Scope:`, `Applicable population:`, `Units:`, and the corresponding supported Chinese labels), and trailing `Note:` / `Footnote:` / `[^id]:` lines are attached with source spans. Indented note continuations are included. An arbitrary neighbouring paragraph is not assumed to describe the table. Give important applicability and footnotes explicit labels in source Markdown.

Empty cells and escaped pipes retain their positions. Rows with a different column count are preserved with an ingestion warning that is also shown in retrieved evidence; no values are guessed or silently shifted. This is not a complete CommonMark or spreadsheet parser. Merged cells, inferred hierarchies, unlabelled continuations across pages, and remote notes need explicit source preparation or a future structured parser.

CSV/XLSX remain unsupported at the file ingestion entry point. PDF extraction remains native text extraction with a review gate, not table reconstruction. These formats were not silently routed through the Markdown table handler.

## Limits

1. The chunker's `max_tokens` (default 400) bounds table body size using the existing approximate counter. Header and qualifiers count toward every row group. A single oversized row/header/qualifier is rejected before indexing; shorten the source or explicitly raise the chunker budget after review. Ordinary prose, including medical-marker paragraphs, now uses bounded v5 cores.
2. `DenseRetriever.max_input_tokens` defaults to 8192 and checks complete embedding inputs, including document prefixes, before any document batch is sent. Queries are checked too. The server and ingestion CLIs read `RAG_EMBEDDING_MAX_INPUT_TOKENS`. The default counter charges one token per UTF-8 byte, conservatively for byte-based tokenizers; custom integrations can inject a model-specific `count_tokens` function. It is not an exact count for arbitrary remote providers.
3. `format_evidence_context(..., max_tokens=8192, count_tokens=...)` bounds the complete rendered evidence text, including citation/source metadata. It omits whole evidence blocks instead of truncating tables. Omission is explicit; a sufficient status becomes insufficient even if some blocks remain. Existing conflict/stale states are preserved. Citation numbering advances only for included windows. This budget does not cover the rest of the conversation/system prompt, whose existing model budget still applies.

Partial table evidence displays its row range and warns against claiming totals, extrema, or whole-table comparisons. Use further evidence searches for the remaining identifiers. There is no SQL aggregation engine or automatic full-table calculation in this change.

## Upgrade existing data

Existing persisted chunks are not rewritten merely by changing the code. Reingestion creates a new document revision with v5 chunks; the old active revision remains live if publication fails. Existing embedding cache entries are reused when their complete input text is unchanged.

The server rescans the 12 files under the configured `RAG_SOURCE_DIR` at startup. The separately imported MedlinePlus corpus is outside that directory and needs its own existing importer. To replay the saved archive while retaining the importer's provenance, use the following from the repository root:

```powershell
python -m app.medical_corpus --archive data/medical_corpus/medlineplus-2026-09-05/mplus_topics_compressed_2026-09-05.zip --snapshot 2026-09-05
```

This publication command can call the configured embedding API and update the corpus database. Back up the database before operating on the production corpus, and restart the backend after CLI publication so its in-memory indexes refresh. Parsed PDF/image/audio documents must go through their original reviewed parsing/publication workflow, not an ordinary text replay that discards provenance.

During implementation, a read-only dry run over all **1,028 active documents** found **13 table-bearing documents and 20 v4 table children**, with no source validation errors, table warnings, or embedding inputs over the default byte-counted limit. No production database or vector cache was written, and no model API was called. This is structural validation, not a semantic retrieval benchmark.

## Tests

```powershell
python -m pytest -q tests/test_rag_table_audit.py tests/test_rag_tables.py tests/test_rag_chunking.py tests/test_parsed_ingestion.py
```

The previous three expected failures for bugs #66 and #67 are now ordinary passing tests. Additional coverage checks complete small tables, bounded large tables, exact-value BM25 lookup, qualifier attachment, source coverage, SQLite persistence, embedding input rejection, and whole-block evidence budgeting. The historical audit remains in `rag-table-audit-2026-09-11.md`.

Validation completed with 1,586 passed and 7 skipped in the full suite. After the final footnote/source-handling refinements, the focused RAG/parsing suite passed 307 tests with 1 skip. The existing Chroma deprecation warning is unrelated to this change.
