# Maintaining the medical RAG corpus

The local runtime database is `data/rag.sqlite`. Git ignores `data/` and `.env`; copying the code does not automatically include the imported corpus, vector cache, or credentials.

## Import validation on 2026-09-07

The production import added 1,016 English MedlinePlus topic summaries to the existing 12 curated Chinese documents, for **1,028 ACTIVE documents** and 1,028 stable logical IDs. All use `medical-parent-child-v2`, with 3,283 active parent chunks and 3,863 searchable child chunks (7,146 chunks in total). Previous versions remain as SUPERSEDED and are excluded from the active document count.

One new English topic with an empty summary was excluded; none of the 1,016 imported documents failed. All active chunks had zero structure/source-location validation errors and zero length warnings. The longest contextual_text in the new corpus is 1,741 characters; the current reranking limit of 2,000 covers every complete child chunk in this batch.

All 134 relevant offline tests passed. A real warm startup loaded the entire database in approximately 2.12 seconds with document embedding API calls explicitly prohibited, confirming reuse of cached document vectors. This was one local measurement, not a service latency guarantee.

Seven retrieval smoke tests used real models (6 Chinese queries and 1 English query): shingles, migraine, kidney stones, GERD, lactose intolerance, A1C, and a heart surgery table question. All ranked the expected topic first, and all had an empty `degraded_components` list. Each retrieval took approximately 3.02–5.45 seconds. The inputs are in `tests/fixtures/rag_medical_smoke.json`; regular pytest runs do not automatically trigger these paid calls. These are a few positive smoke tests, not an evaluation of clinical accuracy or corpus-wide recall. The default relevance threshold may still retain low-scoring candidates; evidence gating and clinical acceptance require separate evaluation.

The original ZIP, per-topic Markdown, import manifest `manifest.json`, and actual retrieval validation `validation-report.json` are in `data/medical_corpus/medlineplus-2026-09-05/`. The pre-import database backup is `data/rag.before-medlineplus-2026-09-07.sqlite`; no existing documents were deleted.

## Sources and boundaries

This expansion uses the 2026-09-05 snapshot of the [official MedlinePlus XML dataset](https://medlineplus.gov/xml.html), importing only nonempty `full-summary` content for English health topics. These are consumer health summaries, not complete clinical guidelines or comprehensive prescribing information for every medication. The original text is preserved; medical facts are not translated in bulk by a model.

The [official content use policy](https://medlineplus.gov/about/using/usingcontent/) identifies health topic summaries as reusable public domain content and requires attribution. Each document retains `Source: MedlinePlus, National Library of Medicine.` and the original URL. The importer does not fetch `site` external links, A.D.A.M. encyclopedia entries, ASHP drug monographs, images, or third-party page bodies.

The stable topic ID becomes `logical_id`, and the snapshot date becomes `version`. The XML generation date is not a medical review date, and `date-created` must not be presented as the most recent update date. Documents carry `language=en`, `jurisdiction=US`, `document_type=health_topic`, `summary_only=true`, and `review_required=true`. The answer model can see the jurisdiction, language, document type, and review flag; a retrieval hit or `sufficient` status does not imply clinical validation.

The original 12 curated Chinese documents remain in `data/rag_sources/curated-2026-09-07/`. Bulk source files, Markdown, and manifests are stored in `data/medical_corpus/`, outside the directory scanned automatically at startup, so filenames and the default jurisdiction cannot overwrite authoritative source metadata.

## Importing and reusing the corpus

Run from the project root using the Python environment with the project dependencies installed:

```powershell
python -m app.medical_corpus --snapshot 2026-09-05 --prepare-only
python -m app.medical_corpus --snapshot 2026-09-05
```

Run `python -m app.medical_corpus --help` for offline ZIP, output directory, count limit, and database options. Rerunning the same snapshot skips identical versions that are already active; a failed document does not replace the previous active version. For future snapshots, confirm that the download page actually provides that date; historical archives cannot be assumed to remain online indefinitely.

Current relevant `.env` settings:

```dotenv
ENABLE_RAG=1
ENABLE_LLM_RERANKER=1
RAG_RERANK_MAX_PASSAGE_CHARS=2000
RAG_DB_PATH=data/rag.sqlite
RAG_SOURCE_DIR=data/rag_sources
RAG_EMBEDDING_BATCH_SIZE=20
RAG_EMBEDDING_CACHE_DB_PATH=data/rag_embeddings.sqlite
```

LLM reranking uses `models.fast`; if its provider is `auto`, it inherits the main model's provider. Each retrieval makes one additional model call, increasing latency and cost. If the model fails, the pipeline records `reranker` in `degraded_components` and falls back to RRF ordering. The switches above take effect after the backend process restarts.

Document vectors are cached separately by endpoint, model, and complete `contextual_text`. The cache file does not store API keys, but its vectors are still derived corpus data. The first import requires the vector API; subsequent startups reuse the disk cache and rebuild the search index in memory without requesting unchanged document vectors again. Query vectors and LLM reranking still call external models. Changing the endpoint, model, or chunk text creates new cache entries and must not be treated as a free operation.

## Markdown chunking v5

The current default is `medical-parent-child-v5`. Markdown tables remain separate evidence units: small tables stay whole, and large tables produce bounded row groups pointing to a complete table parent. Embeddings use the title, header, explicit qualifiers, and row identifiers; BM25 also indexes original values. See [Markdown table ingestion](rag-tables.md) for limits, provenance, and upgrade instructions. The import counts above describe the historical v2 corpus; a code upgrade alone does not reindex the separately imported bulk corpus.

Ordinary and clinical prose now use bounded continuous cores with complete normalized-parent coverage. Answer context reads adjacent cores within the same parent and preserves their source positions and extraction provenance; see [long-text v5](rag-long-text-v5.md). Table rows, headers, and attached qualifiers must fit the configured chunk budget together; oversized table units are rejected for review instead of being cut mid-row. Provider input and evidence-context limits are separate from the approximate chunk-size target. This is not a complete CommonMark parser; PDF layout recovery, merged cells, and distant contextual dependencies require separate handling.
