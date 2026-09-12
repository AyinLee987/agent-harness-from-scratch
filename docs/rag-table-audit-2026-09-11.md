# RAG table ingestion audit — 2026-09-11

> Historical pre-fix results. The subsequent v4 implementation fixes #66/#67 and changes table storage, retrieval descriptions, and budgets. The three expected failures described below are now passing regressions; `--runxfail` no longer reproduces them against current code. See [the current table design and upgrade guide](rag-tables.md).

The current pipeline handles regular Markdown tables but can silently lose table structure on edge cases. PDF extraction does not reconstruct tables, and the file ingestion entry point rejects CSV/XLSX.

## Scope and method

The audit exercises the real text/PDF parsers, projection, default parent/child chunker, validation, ingestion publication, and dense indexer. A recording embedding provider captures exactly what the indexer sends and supplies deterministic two-dimensional vectors. All repositories and vectors are in memory. The PDF fixture is a real generated PDF whose cells are positioned as rows but painted in column order; it goes through the normal isolated PDF parser process.

No production corpus, credentials, existing indexes, or runtime implementation was changed. No remote OCR, chat, or embedding API was called. This tests structural integrity and failure handling, not real embedding quality, retrieval relevance, or generated-answer accuracy.

## Results

The added suite has **12 passed and 3 expected failures**. The expected failures represent two unresolved bugs, not passing functionality. Each is strict: a future repair becomes an unexpected pass until the marker is removed.

Related chunking, parsed-ingestion, parser, CLI, endpoint, configuration, remote-adapter, and asset-store regression coverage completed with **253 passed, 1 skipped, and the same 3 expected failures**. Running the audit with `--runxfail` reproduced **3 actual assertion failures and 12 passes**, confirming the failures concern missing headers in captured embedding inputs.

| Input / condition | Observed result | Assessment |
| --- | --- | --- |
| Standard 100-row Markdown table | 100 child embedding inputs, each with header and its own complete row; source spans preserved | Passed |
| Empty cells with spaces, including first/last cells | Header and row remain structured | Passed |
| Escaped ASCII pipe inside a cell | Remains one cell in the tested case | Passed |
| Compact empty first/last cell, then 100 more rows | Later chunks lose headers; ingestion still succeeds without warnings | Bug #66; two expected failures |
| Literal fullwidth pipe inside a cell | NFKC changes it to a delimiter; later chunks lose headers without warnings | Bug #67; one expected failure |
| A row with fewer cells than its header | Remaining rows fall back to plain-text chunking without warnings | Input-quality handling limitation |
| Scope paragraph before a table, footnote after it | Parent retains both, but individual embedding inputs omit applicable context | Retrieval-context limitation |
| One row containing 2,000 repeated words | Full row exceeds the default 400 approximate-token soft limit and is sent intact to embeddings; publication succeeds with a warning when the provider accepts it | No per-input hard size guarantee |
| Same long row, synthetic provider rejecting inputs above 1,000 approximate tokens | Provider error propagates; document becomes FAILED and has no active chunks | Publication fails closed; does not prevent the oversized request |
| `.csv` / `.xlsx` file entry points | Unsupported extension error before codec parsing | Unsupported formats, not a vectorization crash |
| Two-column native-text PDF | Extracted order is `Item, Alpha, Beta, Value, 10, 20`, losing explicit row pairing | Table reconstruction unsupported |
| PDF publication without review | Rejected before embedding; explicit reviewed publication accepts the flattened text | Review gate works; review flag does not repair layout |

## Why successful embedding is insufficient

Dense indexing embeds each child's `contextual_text`; it does not interpret table cells or restore lost headers. A provider can return a valid vector for damaged text. Existing source-span validation verifies that spans match the normalized document, not that every row retains its header, units, applicability, or footnotes.

The parent chunk retains broader context, but parent text is not part of each child's embedding input. The current evidence formatter also renders the child text rather than automatically expanding the whole parent. Keeping a parent identifier is therefore insufficient to guarantee context reaches the answer model.

Oversized atomic rows are deliberately preserved to avoid splitting tightly related statements. This protects local relationships but makes `max_tokens=400` a soft limit. The embedding adapter bounds batch item count, not individual input tokens. The synthetic rejection test demonstrates failure handling only; it does not assert a particular live provider's limit.

## Recommended order of work

1. Fix #66 and #67 with a table-aware parser and accurate source mappings. Add table coverage checks and visible warnings for row-width anomalies. Version the changed chunking behavior before reindexing.
2. Attach table caption, applicability, units, and relevant footnotes to row-level evidence. Add retrieval and final-context tests that require these qualifiers, not merely the numeric value.
3. Add explicit CSV/XLSX parsing into a shared table representation with sheet/table identifiers, rows, columns, and source locations. Establish policies for merged cells, repeated headers, missing values, and formulas rather than inferring them silently.
4. Use a layout-aware parser for PDF tables while retaining review and provenance. Native text extraction alone cannot certify cell relationships; scanned tables also need OCR.
5. Add an embedding-provider input budget that includes contextual prefixes. Split oversized cells only with repeated row/column context and provenance, or reject them for review before calling the provider.

## Reproduction

Run from the project root using its Python environment:

```powershell
python -m pytest -q tests/test_rag_table_audit.py -rx
python -m pytest -q tests/test_rag_table_audit.py --runxfail --tb=short
```

The second command intentionally exits with three assertion failures while #66 and #67 remain open. The suite uses only local fixtures and recording embeddings.
