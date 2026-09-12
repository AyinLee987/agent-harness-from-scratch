# Retrieval and local HTTP performance, 2026-09-12

The reference implementation is commit `97fea19`. The comparison uses the same
active corpus and cached vectors on both sides, without calling an external
model or embedding provider. The measured implementations are Python BM25 plus
the original NumPy vector loop, and SQLite FTS5 plus native Faiss exact search.

## Reproduction

Run the commands from the repository root, without another test suite or
benchmark competing for the same CPU. Install `requirements-vectors.txt` before
the optimized run. The corpus and embedding cache remain local ignored files;
the reports contain fingerprints, public benchmark queries, and chunk IDs,
not source text, account records, cookies, or credentials.

```powershell
python examples/benchmark_retrieval.py --corpus data/rag.sqlite --cache data/rag_embeddings.sqlite --baseline-ref 97fea19 --samples 5 --output experiments/performance/retrieval-2026-09-12.json
python examples/benchmark_server.py --corpus data/rag.sqlite --cache data/rag_embeddings.sqlite --baseline-ref 97fea19 --loads 1 4 8 16 32 --requests-per-level 32 --output experiments/performance/http-rag-2026-09-12.json
python examples/benchmark_server.py --optimized-only --sqlite-state --corpus data/rag.sqlite --cache data/rag_embeddings.sqlite --loads 8 32 64 128 --requests-per-level 128 --queue-timeout 30 --output experiments/performance/http-defaults-2026-09-12.json
```

Use `--baseline-only` to run only the frozen reference. Supply `--namespace`
when the cache contains more than one embedding model identity. Omit both
`--corpus` and `--cache` from the HTTP command to measure orchestration without
RAG. The two measurements answer different questions.

## Measurement boundaries

The retrieval benchmark opens the real SQLite files read-only, makes one
consistent temporary corpus snapshot, then builds independent derived indexes.
It verifies cached float64 blob lengths and finite coordinates and refuses
missing vectors. Both backends receive identical float32 search vectors.
Query vectors are selected deterministically from cached document vectors by a
SHA-256 hash of the query. They are not embeddings of the actual query text;
this isolates execution cost and checks exact vector ranking, without testing
semantic relevance.

Index construction is reported separately. Query timings use warm indexes and
exclude SQL tracing. A separate pass counts SELECT statements. Wall time and
process CPU time are both saved; process CPU includes native worker threads.
The query set includes English, Chinese, a language filter, and an empty-result
filter. Each query has five timing samples, so its p95 is descriptive rather
than a production latency guarantee.

The HTTP benchmark starts separate reference and current app processes on
random loopback ports, plus an OpenAI-compatible fake HTTP provider. Each
model response waits 50 ms. The actual `/api/run`, authentication middleware,
ReAct driver, RAG pipeline, and conversation storage paths run over HTTP.
Two test accounts log in through real scrypt before measurement; one account
cannot read a marker stored in the other's conversation with the same public
conversation name. Account and session stores are in memory. The fake model
client is shared, excluding repeated client construction cost.

There are two warmup requests and 32 requests per load level, using a closed
loop: each client sends the next request only after its previous request
finishes. Concurrency levels are 1, 4, 8, 16, and 32. The gateway keeps its
default eight execution slots and 100 admissions per second, while this
bounded experiment explicitly shortens queue timeout from the shipped 30
seconds to two seconds. Client timeout is 20 seconds. Reports count successful
responses, 429s, 503s, transport errors, and timeouts separately; successful
request throughput does not count rejected requests.

Router calls, long-term memory, jobs, OCR, CLI execution, external sandboxes,
and deployment startup integrations are disabled in this HTTP experiment.
The fake completion never spawns a Worker. RAG uses the default
`HeuristicReranker`, rather than an LLM reranker. The local deployment examined
for this change has `ENABLE_LLM_RERANKER=1`, so its extra reranking model calls
are explicitly absent from these timings. The shared fake-provider client
also differs from production's per-request model client construction.
Optional RAG uses a copy of the actual corpus with fixed cached query vectors.
The results therefore do not establish live-provider latency, cost, medical
answer quality, sandbox execution throughput, or production user capacity.
The separate `http-defaults` run below restores the shipped 30-second queue
allowance and uses temporary SQLite auth/session stores, bringing these two
parts of the experiment closer to the normal server path. It retains the
other exclusions, including the fake provider and heuristic reranker.

## Ranking interpretation

Faiss uses an exact normalized inner-product index, with no approximate nearest
neighbor search. Floating-point accumulation can differ from NumPy; the code's
parity tests allow a small score tolerance and check stable handling of ties.

SQLite's builtin BM25 uses different scoring constants and an IDF floor from
the reference implementation. Top-20 lexical overlap measures agreement with
the old ranking, not relevance accuracy. A lexical ranking change must not be
described as a lossless optimization or as improved retrieval quality without
an independently labelled relevance evaluation.

## Saved results

The machine-readable retrieval results are in
[`retrieval-2026-09-12.json`](../experiments/performance/retrieval-2026-09-12.json).
The run used Python 3.14.7 on Windows, on an AMD Ryzen 7 8845H with eight
physical cores and 16 logical CPUs. Windows reports 15.3 GiB of physical RAM
available to the operating system. The corpus contains 3,863 active child
chunks and 1,024-dimensional cached vectors. The corpus/vector fingerprint is
`19bbea2ba5a1e130c18d526df3b34c3667e272459f072a541ae92d2e485db27f`.
The JSON also saves complete corpus-payload and implementation-file hashes.

Warm median wall time, five samples per unfiltered query:

| Query | Reference BM25 | FTS5 BM25 | Reference dense | Optimized dense |
|---|---:|---:|---:|---:|
| diabetes treatment blood pressure | 469.63 ms | 7.41 ms | 489.88 ms | 5.64 ms |
| 慢性肾病 高血压 糖尿病 | 467.68 ms | 0.75 ms | 491.50 ms | 5.10 ms |
| pneumonia fever antibiotic | 458.36 ms | 0.57 ms | 481.96 ms | 5.16 ms |
| asthma children inhaler | 471.12 ms | 0.77 ms | 475.35 ms | 5.01 ms |

The representative first query changes from **7,726 SELECTs to one** for
lexical search, and **7,726 to two** for dense retrieval. Most of the dense
retrieval improvement therefore comes from eliminating per-candidate chunk
and document reads as well as accelerating vector scoring. Vector scoring
alone changes from 18.68 ms to 0.53 ms on that query, approximately 35.5 times
faster. The combined dense path changes by approximately 86.8 times.

Every measured dense and vector-only top-20 list has the same IDs in the same
order as the reference, including the language filter. The largest common
score difference is `1.79e-7`. Both implementations return an empty list for
the deliberately unmatched language. The FTS5 top-20 lexical set overlaps the
reference by 80% for the diabetes query and 100% for the other three unfiltered
queries, with ordering changes. These four queries are not a labelled quality
evaluation.

Build costs are separate: the reference sparse/dense indexes take 289/600 ms,
while FTS5/Faiss take 600/308 ms. Faster queries do not make FTS5 index building
free. Process CPU samples for operations lasting only a few milliseconds can
be quantized by the Windows process clock; aggregate HTTP CPU totals are more
useful than treating a zero short-operation sample as zero CPU consumption.

The real-HTTP measurements are in
[`http-rag-2026-09-12.json`](../experiments/performance/http-rag-2026-09-12.json).
Both variants used the same corpus fingerprints as the microbenchmark. The
current child records the hashes of the source files it loaded in
`runtime.loaded_source_sha256`; these are authoritative for the measured
runtime, rather than assuming the pre-commit working tree had a new Git SHA.

Each row contains 32 timed requests. Throughput counts only HTTP 200 responses;
p95 below also uses only those successful responses.

| Concurrent clients | Reference HTTP 200 | Optimized HTTP 200 | Reference 503 | Optimized 503 | Reference successful req/s | Optimized successful req/s | Reference p95 | Optimized p95 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32/32 | 32/32 | 0 | 0 | 0.98 | 9.61 | 1,106 ms | 110 ms |
| 4 | 32/32 | 32/32 | 0 | 0 | 0.73 | 20.20 | 5,644 ms | 238 ms |
| 8 | 32/32 | 32/32 | 0 | 0 | 0.68 | 23.03 | 13,578 ms | 386 ms |
| 16 | 17/32 | 32/32 | 15 | 0 | 0.67 | 23.61 | 13,503 ms | 708 ms |
| 32 | 10/32 | 32/32 | 22 | 0 | 0.68 | 22.82 | 14,511 ms | 1,386 ms |

Neither variant produced a 429, client timeout, or transport error. The
reference's 503s are queue-admission timeouts under the explicitly shortened
two-second queue allowance. All gateway slots were released at the end of
every level. Both variants passed the real-HTTP account/conversation isolation
checks.

At eight concurrent clients, the same 32 requests consume 51.67 seconds of
reference server process CPU versus 1.45 seconds after optimization. The fake
provider sees at most one simultaneous call from the reference path and eight
from the optimized path in that sample: removing the retrieval bottleneck lets
more requests reach their external-I/O phase. The measurements show a local
plateau around 23 completed requests per second in this specific fake-provider
configuration. They do not show that a deployed service with real models,
embeddings, tenant databases, or sandbox executions will reach the same rate.

## Default admission settings with SQLite state

[`http-defaults-2026-09-12.json`](../experiments/performance/http-defaults-2026-09-12.json)
contains the additional optimized-only run. It uses temporary on-disk
`SQLiteAuthStore` and `SQLiteSessionStore` instances, the same corpus and
vectors, eight execution slots, 100 admissions per second, and the default
30-second queue timeout. The source tree is copied before starting the child
process, so edits outside that snapshot cannot change the measured runtime.
Each level contains 128 timed requests after two warmups, for 512 total.

| Concurrent clients | HTTP 200 | Successful req/s | Success p50 | Success p95 | Server CPU per 128 requests |
|---:|---:|---:|---:|---:|---:|
| 8 | 128/128 | 22.36 | 339 ms | 506 ms | 6.50 s |
| 32 | 128/128 | 23.62 | 1,323 ms | 1,746 ms | 6.30 s |
| 64 | 128/128 | 20.20 | 2,539 ms | 4,723 ms | 7.25 s |
| 128 | 128/128 | 20.65 | 5,192 ms | 6,039 ms | 7.23 s |

All 512 requests returned HTTP 200 with an answer. There were no 429s, 503s,
client timeouts, or transport errors; the two-account isolation checks passed
with SQLite state as well. The provider observed at most eight simultaneous
calls, and all eight admission slots were available after each level.

This distinguishes active execution from waiting clients: **eight runs can
execute at once; 128 tested clients can wait and complete in this scenario**.
It does not identify a maximum safe number of clients. Throughput stays near
20-24 completed requests per second while latency rises as more clients wait.
Raising concurrency beyond eight does not create additional execution slots,
and a larger burst is not evidence of a higher sustainable processing rate.
The runs last only about 5-6 seconds per level, excluding preparation and the
separation between levels; a long-duration soak test remains a different test.
