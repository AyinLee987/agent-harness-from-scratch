# Redis semantic retrieval-result cache experiment

The proposed cache can reduce retrieval work, but a cosine threshold alone is
not a reliable decision that two medical requests can reuse the same evidence.
At similarity **strictly greater than 0.90**, the single-worker mixed workload
improved mean retrieval-stage latency from **17.23 to 12.08 ms** (29.9%) and
throughput from **58.01 to 82.77 requests/s**. Its p95 increased from **29.66 to
32.28 ms**. Semantic hits retained, on average, **70% of the fresh query's top
20 chunks**. This is a performance/recall-agreement tradeoff, not a demonstrated
lossless optimization or a measured change in clinical answer accuracy.

Only experiment scripts, fixtures, tests, and reports were added. The running
application does not import the cache and its RAG behavior is unchanged.

## Artifacts

- [Pooled performance summary](../experiments/performance/semantic-cache-summary-2026-09-12.json)
- [All timed requests and runtime fingerprints](../experiments/performance/semantic-cache-2026-09-12.json)
- [Independent query-pair cosine analysis](../experiments/performance/semantic-cache-pairs-2026-09-12.json)
- [Authored queries and arrival sequences](../experiments/semantic-cache/queries.json)
- [Benchmark](../examples/benchmark_semantic_cache.py), [experimental cache](../examples/semantic_cache.py),
  and [real query-vector preparation](../examples/prepare_semantic_cache_queries.py)
- [Reproducible pooled summary](../examples/summarize_semantic_cache.py)

Real query vectors are retained locally in ignored `data/semantic_cache_queries.json`.
The original document/embedding databases were read-only inputs; derived FTS5
and Faiss indexes were built against one temporary, consistent corpus copy.

## What was measured

The machine used an AMD Ryzen 7 8845H, 8 physical/16 logical cores, approximately
15.3 GiB RAM, Windows, and Python 3.14.7. Redis 8.10.1 ran in a dedicated Docker
container exposed only at `127.0.0.1:16379`, limited to 2 CPUs and 512 MiB RAM.
Redis `maxmemory` was 384 MiB, with persistence disabled. Client version was
`redis-py 8.1.0`. The exact image digest and software versions are in the raw report.

The configured corpus was `data/rag.sqlite`: **3,863 active child chunks** with
**1,024-dimensional** vectors. Query vectors came from the actual configured
`qwen3.7-text-embedding` endpoint, with the same model/cache namespace as the
document vectors. No document vector was substituted for a query vector.

There were 88 authored queries, 78 distinct normalized embedding inputs, 14
anchor questions, 28 equivalent paraphrases/translations, 28 nearby questions
with changed meaning, 10 filter probes, and 8 unrelated questions. These are
deliberately constructed probes, not sampled production traffic. All named
source documents were verified active in the configured corpus. The dated
`rag-v5-20260912.sqlite` file was not used as the benchmark corpus.

Six variants ran over eight traffic scenarios, with 1 and 8 workers and three
independent passes: **288 cases and 14,688 timed requests**. Cases had independent
cache contents, and variant order was rotated. P50/p95 are pooled request
percentiles across passes; throughput is total requests divided by the sum of
case wall times, not the average of per-case throughput or percentiles.

The timed boundary was:

```text
Already planned query + already computed query vector
  -> cache lookup, if enabled
  -> on miss: FTS5 BM25 + Faiss dense search, 30 candidates per channel
       -> reciprocal rank fusion -> top 20 -> bulk load full child chunk text
       -> write the result to Redis, if enabled
  -> return recalled chunks
```

Query planning/embedding, heuristic or LLM reranking, parent/document evidence
assembly, answer generation, HTTP/auth, Workers, OCR, and sandbox execution were
outside timing. The application's configured LLM reranker was not bypassed or
benchmarked. Per-request latency starts when a worker begins the call; it does
not include waiting in the executor's pending queue. This measures active
retrieval calls, not frontend latency or whole-application concurrency capacity.

Redis searched recent query vectors with server-side `FT.SEARCH`, exact `FLAT`
KNN, float32 storage, and cosine distance. It did not transfer the cache's full
vector matrix to Python. Similarity >0.9 means cosine distance <0.1. Each entry
contained the original query ID, vector, and recalled chunk IDs/text/scores.
The prototype used a 300-second TTL and at most 128 entries, with atomic FIFO
retention. Hits neither refresh TTL nor create new alias centroids, avoiding
chains of individually similar hits drifting away from the original query.

The cache scope included embedding identity, corpus/vector fingerprints,
canonicalized retrieval filters, retrieval settings, and source-code hashes.
These were computed outside timing. Production would need an inexpensive,
authoritative corpus generation and tenant/ACL scope rather than hashing the
entire corpus on every request. Live publication/withdrawal races are not
covered by this immutable-snapshot experiment.

## Mixed traffic, one worker

The cache starts empty. Each pass contains 102 arrivals: all 88 query fixtures
plus 14 repeated anchors. Each table row pools 306 requests across three passes.

| Variant | Hit rate | Mean ms | P50 ms | P95 ms | Requests/s |
|---|---:|---:|---:|---:|---:|
| Fresh retrieval | 0% | 17.23 | 11.34 | 29.66 | 58.01 |
| Exact normalized-query cache | 13.7% | 17.41 | 13.08 | 31.98 | 57.43 |
| Semantic >0.85 | 48.0% | 10.69 | 5.68 | 31.65 | 93.50 |
| Semantic >0.90 | 43.1% | 12.08 | 11.84 | 32.28 | 82.77 |
| Semantic >0.95 | 31.4% | 14.67 | 12.88 | 32.66 | 68.13 |
| Semantic >0.98 | 18.6% | 17.90 | 13.79 | 33.52 | 55.85 |

At >0.90, the 132 hits comprise 42 exact-text hits and 90 semantic hits.
Client CPU fell from 17.16 to 10.57 ms per request; Redis CPU is separately
recorded. The mixed exact-cache hit rate was too low to offset lookup/write
overhead at this measured boundary. A miss still pays retrieval plus Redis
lookup and serialization/write costs, which explains why the mean can improve
while the miss-dominated p95 does not. A higher threshold is not automatically
a faster or better setting: >0.98 was slower on average than fresh retrieval.

## Warm traffic and concurrent bursts

`warm` and `semantic_variants` prefill only the 14 anchors. They do not prefill
every later question with its own answer. `exact_repeats` also prefills anchors,
then repeats those exact questions; it is the all-hit upper bound.

| Workload / variant | Workers | Hit rate | Mean ms | P95 ms | Requests/s |
|---|---:|---:|---:|---:|---:|
| Exact repeats / fresh | 1 | 0% | 15.27 | 29.38 | 65.47 |
| Exact repeats / exact cache | 1 | 100% | 0.87 | 1.36 | 1,145.49 |
| Exact repeats / semantic >0.90 | 1 | 100% | 1.26 | 1.88 | 790.14 |
| Equivalent variants / fresh | 1 | 0% | 20.45 | 29.72 | 48.90 |
| Equivalent variants / semantic >0.90 | 1 | 89.3% | 4.21 | 28.71 | 237.15 |
| Warm mixed variants / fresh | 8 | 0% | 135.17 | 228.97 | 58.14 |
| Warm mixed variants / semantic >0.90 | 8 | 40.5% | 74.03 | 160.95 | 100.61 |
| Initially empty mixed / fresh | 8 | 0% | 128.85 | 214.68 | 61.68 |
| Initially empty mixed / semantic >0.90 | 8 | 0% | 133.97 | 220.84 | 58.98 |

At eight workers the initially empty, grouped arrival sequence had zero hits
in all three passes. Related queries, including an exact repeat, arrive within
roughly one eight-request burst, before the first retrieval stores its result.
This prototype has no single-flight coordination. The prefilled scenarios do
hit normally. This is sensitivity to an explicit synthetic burst pattern,
not evidence that Redis cannot serve concurrent semantic hits or an estimate
of production hit rate.

## Similarity and recalled evidence

The independent pair audit compares each authored variant to its anchor using
real query vectors and strict > thresholds. Changed filters are excluded by
the scope check, even when the query text/vector is identical.

| Similarity threshold | Equivalent pairs eligible / 28 | Changed-meaning pairs eligible / 28 |
|---|---:|---:|
| >0.85 | 27 | 8 |
| >0.90 | 25 | 5 |
| >0.95 | 16 | 2 |
| >0.98 | 4 | 1 |

These proportions are fixture coverage, not production false-positive or
clinical-error rates. The nearby negatives change requested scope, which does
not necessarily make every shared evidence chunk unsuitable.

For actual >0.90 mixed semantic hits, the 30 unique source/target relationships
had a mean top-20 set overlap of **70%**. Twenty-nine changed the chunk set and
28 changed the document pool; all changed ordering. Five relationships were
explicitly labeled as changed-meaning requests. The equivalent-only scenario
had **67%** mean overlap on its 25 hits, showing that even equivalent wording
can produce different fresh hybrid rankings.

| Change relative to cached query | Actual Redis similarity | Chunk-set overlap with fresh top 20 |
|---|---:|---:|
| Chest pain present -> absent | 0.929758 | 65% |
| Milk consumed -> no milk consumed | 0.950262 | 80% |
| Pregnancy at 20 -> 30 weeks | 0.945810 | 85% |
| eGFR value 35 -> 25 | 0.940388 | 95% |
| Unit mL/min -> mL/s | 0.998556 | 100%, with different ordering |

The unit-change vectors were generated from distinct normalized input strings
and were not byte-identical. Its high similarity is not an accidental input
deduplication bug. Conversely, a linguistically equivalent English kidney-stone
question had similarity 0.902625 to its Chinese anchor, but only 35% chunk
overlap. Hybrid lexical ranking is sensitive to language and wording.

Therefore neither high overlap proves request equivalence nor low overlap
proves an incorrect final answer. The experiment does not run reranking or
answer generation and has no independently labeled clinical answers. The seven
pre-existing smoke title hints passed on fresh retrieval, but those are weak
document hints, not gold chunk relevance labels.

## Embedding cost and implementation decision

Preparing 78 unique inputs required 12 sequential single-input requests and
four batches, using the existing configured embedding provider. Single-input
latency had a **175.24 ms median** and **425.09 ms mean**, including a slow first
request of 2,075.74 ms. Twelve observations are descriptive, not an embedding
latency SLO. Batch timings are preparation costs, not per-query latency.

A new paraphrase still needs its embedding before semantic lookup. The roughly
5.16 ms mean mixed-workload saving cannot be called a 30% improvement in total
RAG or conversation latency. In particular, no LLM reranking or generation
time was saved by this measured boundary. An exact normalized-query result
cache placed before embedding could avoid that call as well; this is a design
opportunity, not an end-to-end improvement measured here.

The suggested next step is an exact-query cache before embedding, with explicit
model/index/filter/tenant invalidation and bounded single-flight handling for
identical concurrent misses. Semantic reuse can remain an optional second
layer, validated on actual traffic. It needs checks for numbers, units,
negation, population/pregnancy, disease subtype, requested task, and resolved
conversation context. Raising the cosine threshold alone did not separate the
positive and negative pairs tested here.

For a semantic hit, evaluate reuse of a wider candidate pool with reranking
against the current question, or retain a fresh lexical branch before fusion.
These alternatives were not benchmarked. Their quality and remaining speedup
need separate evaluation before changing production retrieval.

## Verification and reproduction

The dedicated Redis tests passed **86 cases**, including RESP2/RESP3, strict
thresholds, float32 validation, scoping, TTL, capacity, cleanup isolation, and
no alias-centroid drift. Without a configured Redis endpoint the same test file
passed 54 cases and skipped 32 integration cases. Every fresh/miss result and
every exact-text hit matched the recorded same-query baseline. An independent
check recomputed all **3,894 hits** from their actual source-query results with
zero metric mismatches. All 288 cases had zero scope or empty-result mismatches.
Measured implementation hashes matched the files after the run.

The experiment cleaned its own Redis keys. The container is retained but
stopped after the experiment; Docker Desktop and downloaded images are retained.
To rerun locally, start that container:

```powershell
docker start agent-rag-semcache-20260912
python -m pip install -r requirements-semantic-cache.txt -r requirements-vectors.txt
```

For a fresh setup, create the equivalent container once instead of `docker start`:

```powershell
docker run --detach --name agent-rag-semcache-20260912 --publish 127.0.0.1:16379:6379 --cpus 2 --memory 512m redis@sha256:298e5b3bc566bade82f46ad5511777a4a07a294097ce16ada2f6a42be5239df5 redis-server --save "" --appendonly no --maxmemory 384mb --maxmemory-policy allkeys-lru
```

Run from the repository root with its normal dependencies and private `.env`:

```powershell
python examples/prepare_semantic_cache_queries.py --single-samples 12
python examples/benchmark_semantic_cache.py --redis-url redis://127.0.0.1:16379/0 --queries data/semantic_cache_queries.json --corpus data/rag.sqlite --cache data/rag_embeddings.sqlite --passes 3 --concurrency 1 8 --thresholds .85 .9 .95 .98 --output data/semantic_cache_rerun.json
python examples/summarize_semantic_cache.py data/semantic_cache_rerun.json --output data/semantic_cache_rerun_summary.json
$env:SEMANTIC_CACHE_TEST_REDIS_URL = 'redis://127.0.0.1:16379/0'
python -m pytest tests/test_semantic_cache_experiment.py -q
Remove-Item Env:SEMANTIC_CACHE_TEST_REDIS_URL
docker stop agent-rag-semcache-20260912
```

Preparation reuses recorded query vectors when the input text and provider
identity match, and refuses a mismatch with the document-vector namespace.
Only missing fixture vectors cause API requests. Raw corpus/query vectors stay
local; the reports contain authored queries, identifiers, metrics, and hashes,
not source-document bodies or API keys. Model aliases and external latency may
change across later runs. No long-duration load test, large-cache cardinality
sweep, or live-provider whole-application benchmark was performed.

The protocol choices follow [Redis's semantic cache example](https://redis.io/docs/latest/develop/use-cases/semantic-cache/redis-py/)
and [vector search documentation](https://redis.io/docs/latest/develop/ai/search-and-query/vectors/).
