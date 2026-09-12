"""Measure Redis result reuse independently from query embedding and generation.

Fresh retrieval uses the actual FTS5/Faiss corpus snapshot, deterministic query
planning, RRF, and full-text hydration. True query vectors must already exist in
the supplied JSON; this script has no provider client or embedding fallback.
Cached results are checked against fresh retrieval for the same query, which
measures agreement rather than clinical correctness.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

from benchmark_retrieval import (
    FixedCachedEmbeddings, copy_database, corpus_fingerprint, percentile, source_fingerprints,
)
from semantic_cache import RedisResultCache, agreement, canonical_json, packed_vector, scope_key


ROOT = Path(__file__).resolve().parents[1]


class PreparedQueryEmbeddings(FixedCachedEmbeddings):
    def __init__(self, cache: Path, chunks: Sequence[Any], queries: Sequence[Dict[str, Any]],
                 namespace: Optional[str]) -> None:
        super().__init__(cache, chunks, namespace)
        self._prepared: Dict[str, List[float]] = {}
        for query in queries:
            packed_vector(query["vector"], self.dimension)
            text = query["embedding_text"]
            previous = self._prepared.get(text)
            if previous is not None and previous != query["vector"]:
                raise ValueError("Identical embedding texts must use identical prepared query vectors.")
            self._prepared[text] = query["vector"]

    def embed_query(self, text: str) -> List[float]:
        if text not in self._prepared:
            raise ValueError("No true prepared query vector exists for the planned text.")
        return self._prepared[text]


class FreshHybridRetrieval:
    """The cache boundary stops before reranking or evidence/answer generation."""

    def __init__(self, repository: Any, sparse: Any, dense: Any, *, candidate_limit: int, top_k: int) -> None:
        self.repository = repository
        self.sparse = sparse
        self.dense = dense
        self.candidate_limit = candidate_limit
        self.top_k = top_k

    def retrieve(self, query: Dict[str, Any]) -> Dict[str, Any]:
        from agent.rag.retrieval import reciprocal_rank_fusion
        plan = query["plan"]
        lexical = self.sparse.search(plan, self.candidate_limit)
        dense = self.dense.search(plan, self.candidate_limit)
        ranked = reciprocal_rank_fusion({"bm25": lexical, "dense": dense})[:self.top_k]
        found = {chunk.id: chunk for chunk in self.repository.get_chunks([hit.chunk_id for hit in ranked])}
        return {"chunks": [
            {"chunk_id": hit.chunk_id, "document_id": found[hit.chunk_id].document_id,
             "text": found[hit.chunk_id].text, "score": hit.score}
            for hit in ranked if hit.chunk_id in found
        ]}


def load_queries(path: Path) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    from agent.rag.models import RetrievalFilters
    from agent.rag.query import MedicalQueryPlanner
    data = json.loads(path.read_text(encoding="utf-8"))
    raw = data.get("queries", [])
    if not 1 <= len(raw) <= 128:
        raise ValueError("Use 1-128 prepared base queries.")
    model = data.get("model_identity")
    if not isinstance(model, dict) or not model.get("dimension") or not model.get("provider_fingerprint"):
        raise ValueError("Prepared queries must declare dimension and provider/model identity.")
    planner = MedicalQueryPlanner()
    queries = {}
    for entry in raw:
        query = dict(entry)
        if query["id"] in queries:
            raise ValueError("Query IDs must be unique.")
        query["plan"] = planner.plan(query["text"], RetrievalFilters(**query.get("filters", {})))
        if query.get("embedding_text") != " ".join(query["plan"].semantic_queries):
            raise ValueError("Prepared embedding_text must exactly match MedicalQueryPlanner's semantic query.")
        packed_vector(query["vector"], int(model["dimension"]))
        queries[query["id"]] = query
    return data, queries


def workloads(data: Dict[str, Any], queries: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    supplied = data.get("workloads", {})
    anchors = supplied.get("anchors") or [key for key, query in queries.items() if query.get("case_type") == "anchor"]
    if not anchors:
        anchors = list(queries)[:min(14, len(queries))]
    defaults = {
        "cold": list(queries), "mixed": list(queries) + anchors,
        "warm": list(queries), "exact_repeats": anchors * 5,
        "semantic_variants": [key for key, query in queries.items() if query.get("expected_equivalent") is True],
        "hard_nearby": [key for key, query in queries.items() if query.get("expected_equivalent") is False],
    }
    result = []
    for name in ("cold", "mixed", "warm", "exact_repeats", "semantic_variants", "hard_nearby", "filter_scoping", "out_of_domain"):
        traffic = supplied.get(name, defaults.get(name, []))
        if not traffic:
            continue
        if len(traffic) > 256 or any(key not in queries for key in traffic):
            raise ValueError("Each workload must contain at most 256 known query IDs.")
        prefill = [] if name in {"cold", "mixed"} else anchors
        result.append({"name": name, "traffic": traffic, "prefill": prefill})
    return result


def redis_cpu(client: Any) -> float:
    cpu = client.info("cpu")
    return float(cpu["used_cpu_sys"]) + float(cpu["used_cpu_user"])


def _summary(values: Sequence[float]) -> Dict[str, Optional[float]]:
    return {"mean": statistics.mean(values) if values else None,
            "p50": percentile(values, 0.5) if values else None,
            "p95": percentile(values, 0.95) if values else None}


def sample(workload: Dict[str, Any], queries: Dict[str, Dict[str, Any]],
           fresh: Dict[str, Dict[str, Any]], retrieval: FreshHybridRetrieval,
           cache: Optional[RedisResultCache], client: Any, concurrency: int,
           document_titles: Dict[str, str]) -> Dict[str, Any]:
    if cache is not None:
        for query_id in workload["prefill"]:
            query = queries[query_id]
            cache.store(query["scope"], query["embedding_text"], query_id, query["vector"], fresh[query_id])
    entries_before = cache.count() if cache is not None else 0

    def execute(pair: Tuple[int, str]) -> Dict[str, Any]:
        position, query_id = pair
        query = queries[query_id]
        started = time.perf_counter()
        lookup_ms = 0.0
        lookup = None
        if cache is not None:
            phase = time.perf_counter()
            lookup = cache.lookup(query["scope"], query["embedding_text"], query["vector"])
            lookup_ms = (time.perf_counter() - phase) * 1000
        retrieve_ms = 0.0
        store_ms = 0.0
        if lookup is None:
            phase = time.perf_counter()
            payload = retrieval.retrieve(query)
            retrieve_ms = (time.perf_counter() - phase) * 1000
            if cache is not None:
                phase = time.perf_counter()
                cache.store(query["scope"], query["embedding_text"], query_id, query["vector"], payload)
                store_ms = (time.perf_counter() - phase) * 1000
            source = query_id
        else:
            payload = lookup.payload
            source = lookup.query_id
        elapsed_ms = (time.perf_counter() - started) * 1000
        return {"position": position, "query_id": query_id, "cache_hit": lookup is not None,
                "cache_source_query_id": source if lookup is not None else None,
                "cache_similarity": lookup.similarity if lookup is not None else None,
                "latency_ms": elapsed_ms, "lookup_ms": lookup_ms,
                "fresh_retrieval_ms": retrieve_ms, "store_ms": store_ms,
                "payload": payload}

    remote_cpu_before = redis_cpu(client)
    cpu_before = time.process_time()
    start = time.perf_counter()
    tasks = list(enumerate(workload["traffic"]))
    if concurrency == 1:
        rows = [execute(task) for task in tasks]
    else:
        with ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="semantic-cache-benchmark") as pool:
            rows = list(pool.map(execute, tasks))
    elapsed = time.perf_counter() - start
    cpu_elapsed = time.process_time() - cpu_before
    remote_cpu_elapsed = redis_cpu(client) - remote_cpu_before
    entries_after = cache.count() if cache is not None else 0
    for row in rows:
        payload = row.pop("payload")
        query = queries[row["query_id"]]
        row["agreement"] = agreement(payload, fresh[row["query_id"]])
        row["agreement"].pop("cached_chunk_ids")
        for label in ("fresh_documents_missing", "cached_documents_extra"):
            row["agreement"][label + "_count"] = len(row["agreement"].pop(label))
        row["hit_type"] = ("miss" if not row["cache_hit"] else (
            "exact_text" if queries[row["cache_source_query_id"]]["embedding_text"] == query["embedding_text"] else "semantic"))
        row["case_type"] = query.get("case_type")
        row["reference_id"] = query.get("reference_id")
        row["non_equivalent_reference_reused"] = (
            row["cache_hit"] and query.get("expected_equivalent") is False
            and row["cache_source_query_id"] == query.get("reference_id")
        )
        row["scope_mismatch"] = (
            row["cache_hit"] and queries[row["cache_source_query_id"]]["scope"] != query["scope"]
        )
        title_hint = query.get("expected_title_contains")
        if title_hint:
            row["weak_title_hint"] = {
                "expected_contains": title_hint,
                "cached_result_has_title": any(title_hint.lower() in document_titles[chunk["document_id"]].lower()
                                               for chunk in payload["chunks"]),
                "fresh_result_has_title": any(title_hint.lower() in document_titles[chunk["document_id"]].lower()
                                              for chunk in fresh[row["query_id"]]["chunks"]),
            }
    hit_rows = [row for row in rows if row["cache_hit"]]
    miss_rows = [row for row in rows if not row["cache_hit"]]
    overlaps = [row["agreement"]["top_k_overlap"] for row in hit_rows if row["agreement"]["top_k_overlap"] is not None]
    semantic_rows = [row for row in hit_rows if row["hit_type"] == "semantic"]
    semantic_overlaps = [row["agreement"]["top_k_overlap"] for row in semantic_rows if row["agreement"]["top_k_overlap"] is not None]
    return {
        "workload": workload["name"], "concurrency": concurrency, "requests": len(rows),
        "prefill_entries_requested": len(workload["prefill"]) if cache is not None else 0,
        "entries_before": entries_before, "entries_after": entries_after,
        "wall_seconds": elapsed, "client_process_cpu_seconds": cpu_elapsed,
        "redis_process_cpu_seconds": remote_cpu_elapsed,
        "completed_requests_per_second": len(rows) / max(elapsed, 1e-9),
        "hits": len(hit_rows), "misses": len(miss_rows), "hit_rate": len(hit_rows) / max(1, len(rows)),
        "exact_text_hits": len(hit_rows) - len(semantic_rows), "semantic_hits": len(semantic_rows),
        "latency_ms": _summary([row["latency_ms"] for row in rows]),
        "hit_latency_ms": _summary([row["latency_ms"] for row in hit_rows]),
        "miss_latency_ms": _summary([row["latency_ms"] for row in miss_rows]),
        "lookup_ms": _summary([row["lookup_ms"] for row in rows]) if cache is not None else None,
        "miss_retrieval_ms": _summary([row["fresh_retrieval_ms"] for row in miss_rows]),
        "miss_store_ms": _summary([row["store_ms"] for row in miss_rows]) if cache is not None else None,
        "hit_top_k_overlap": _summary(overlaps),
        "semantic_hit_top_k_overlap": _summary(semantic_overlaps),
        "hit_ordered_results_equal": sum(row["agreement"]["ordered_chunk_ids_equal"] for row in hit_rows),
        "hit_empty_result_mismatches": sum(row["agreement"]["empty_result_mismatch"] for row in hit_rows),
        "hit_document_pool_changes": sum(bool(row["agreement"]["fresh_documents_missing_count"] or row["agreement"]["cached_documents_extra_count"]) for row in hit_rows),
        "non_equivalent_reference_reuses": sum(row["non_equivalent_reference_reused"] for row in rows),
        "scope_mismatches": sum(row["scope_mismatch"] for row in rows),
        "requests_detail": rows,
    }


def run(args: argparse.Namespace) -> Dict[str, Any]:
    import redis
    from agent.rag.fts import SQLiteFTS5BM25Retriever
    from agent.rag.repository import SQLiteRAGRepository
    from agent.rag.retrieval import DenseRetriever
    from agent.state.faiss_store import FaissVectorStore
    data, queries = load_queries(args.queries)
    scenarios = workloads(data, queries)
    connection = redis.Redis.from_url(args.redis_url, decode_responses=False, protocol=2,
                                     socket_timeout=5, socket_connect_timeout=5, max_connections=32)
    connection.ping()
    server = connection.info("server")
    memory = connection.info("memory")
    report: Dict[str, Any] = {
        "schema_version": 1,
        "working_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "python": platform.python_version(), "platform": platform.platform(), "logical_cpus": os.cpu_count(),
        "versions": {name: importlib.metadata.version(name) for name in ("redis", "numpy", "faiss-cpu")},
        "redis": {"version": server["redis_version"], "maxmemory_bytes": memory["maxmemory"],
                  "eviction_policy": memory["maxmemory_policy"], "search_engine": "FT.SEARCH FLAT FLOAT32 COSINE KNN 1"},
        "environment": json.loads(args.environment.read_text(encoding="utf-8")) if args.environment else None,
        "fixture_vectors_sha256": hashlib.sha256(args.queries.read_bytes()).hexdigest(),
        "model_identity": data["model_identity"],
        "embedding_measurement_excluded_from_cache_timings": data.get("embedding_measurement"),
        "cache_policy": {"ttl_seconds": args.ttl, "max_entries": args.max_entries,
                         "thresholds": args.thresholds, "comparison": "cosine similarity strictly greater than threshold",
                         "retention": "atomic FIFO with TTL; hits do not refresh TTL or create alias centroids"},
        "scope_fields": ["query_embedding_model_identity", "corpus_payload_and_vector_fingerprint", "filters", "retrieval_settings_and_source_hashes"],
        "boundary": "Preplanned, pre-embedded query -> FTS5 and Faiss candidates -> RRF top20 -> bulk full chunk text hydration",
        "passes": args.passes,
        "limitations": [
            "Query vectors are true prepared embeddings; their provider latency is excluded from all cache-stage timings.",
            "MedicalQueryPlanner runs before timing; parent-document hydration, evidence assembly, and reranking remain outside.",
            "Neither heuristic nor LLM reranking, evidence assembly, final generation, HTTP, auth, Workers, OCR, or CubeSandbox runs in this stage benchmark.",
            "The local deployment's LLM reranker remains outside the cache boundary; its model calls and seconds are not claimed as saved.",
            "Chunk overlap measures agreement with same-query fresh retrieval, not relevance recall or clinical correctness.",
            "Non-equivalent labels describe a query/reference relationship, not proof that a shared cached chunk is medically wrong.",
            "Concurrency 8 may admit several simultaneous misses as separate centroids; there is no single-flight suppression.",
            "The corpus snapshot is immutable; scope invalidation is required when model, corpus, filters, or retrieval settings change.",
            "Redis is dedicated and local; client CPU excludes Redis, which is reported separately via INFO CPU deltas.",
            "Fixed synthetic arrivals and a small curated fixture cannot forecast production hit rates; percentile samples are descriptive.",
            "Warm and semantic-variant workloads prefill anchors only; exact_repeats is the fully warm exact-hit upper bound.",
            "Raw cached chunk/document IDs are reconstructible from cache_source_query_id and that query's saved fresh result IDs.",
        ],
        "source_sha256": source_fingerprints([
            "examples/benchmark_semantic_cache.py", "examples/semantic_cache.py", "agent/rag/query.py",
            "agent/rag/fts.py", "agent/rag/retrieval.py", "agent/rag/repository.py", "agent/state/faiss_store.py",
        ]),
        "cases": [],
    }
    with tempfile.TemporaryDirectory(prefix="agent-semantic-cache-") as temporary, ExitStack() as cleanup:
        snapshot = Path(temporary) / "corpus.sqlite"
        copy_database(args.corpus, snapshot)
        repository = SQLiteRAGRepository(snapshot)
        cleanup.callback(repository.close)
        cleanup.callback(connection.close)
        chunks = repository.active_chunks()
        embeddings = PreparedQueryEmbeddings(args.cache, chunks, list(queries.values()), data["model_identity"].get("namespace"))
        if embeddings.dimension != data["model_identity"]["dimension"]:
            raise ValueError("Query and corpus embedding dimensions differ.")
        if data["model_identity"].get("namespace") != embeddings.namespace:
            raise ValueError("True query vectors must have the corpus cache's model namespace.")
        sparse = SQLiteFTS5BM25Retriever(repository)
        dense = DenseRetriever(repository, embeddings, FaissVectorStore())
        started = time.perf_counter()
        sparse.rebuild()
        dense.rebuild()
        report["index_build_ms"] = (time.perf_counter() - started) * 1000
        retrieval = FreshHybridRetrieval(repository, sparse, dense, candidate_limit=args.candidate_limit, top_k=args.top_k)
        corpus_digest = hashlib.sha256((corpus_fingerprint(repository._connection) + embeddings.fingerprint).encode("ascii")).hexdigest()
        report["corpus"] = {"active_child_chunks": len(chunks), "dimension": embeddings.dimension,
                            "combined_fingerprint": corpus_digest, "vector_fingerprint": embeddings.fingerprint}
        settings = {"candidate_limit_per_channel": args.candidate_limit, "top_k": args.top_k,
                    "fusion": "RRF", "rank_constant": 60, "reranker": "none",
                    "hydration": "full child chunk text", "code": report["source_sha256"]}
        report["retrieval_settings"] = settings
        for query in queries.values():
            query["scope"] = scope_key(data["model_identity"], corpus_digest, query.get("filters", {}), settings)
        retrieval.retrieve(next(iter(queries.values())))
        started = time.perf_counter()
        fresh = {key: retrieval.retrieve(query) for key, query in queries.items()}
        document_titles = {document.id: document.title for document in repository.list_documents()}
        report["same_query_fresh_reference_build_ms"] = (time.perf_counter() - started) * 1000
        report["queries"] = [{**{key: value for key, value in query.items() if key not in {"vector", "plan"}},
                              "fresh_chunk_ids": [chunk["chunk_id"] for chunk in fresh[query_id]["chunks"]],
                              "fresh_document_ids": sorted({chunk["document_id"] for chunk in fresh[query_id]["chunks"]})}
                             for query_id, query in queries.items()]
        modes = [("fresh", None, None), ("exact", "exact", 0.9)] + [
            (f"semantic_{threshold:.2f}", "semantic", threshold) for threshold in args.thresholds
        ]
        for concurrency in args.concurrency:
            for pass_index in range(args.passes):
                for position, workload in enumerate(scenarios):
                    order = modes if (position + pass_index) % 2 == 0 else list(reversed(modes))
                    phase_summary = []
                    for name, mode, threshold in order:
                        cache = None if mode is None else RedisResultCache(
                            connection, dimension=embeddings.dimension, mode=mode, threshold=threshold,
                            ttl_seconds=args.ttl, max_entries=args.max_entries,
                        )
                        try:
                            measured = sample(workload, queries, fresh, retrieval, cache, connection, concurrency, document_titles)
                            measured.update({"variant": name, "threshold": threshold if mode == "semantic" else None,
                                             "pass": pass_index + 1})
                            report["cases"].append(measured)
                            if name in {"fresh", "exact", "semantic_0.90"}:
                                phase_summary.append({"variant": name, "hit_rate": measured["hit_rate"],
                                                      "p95_ms": measured["latency_ms"]["p95"]})
                        finally:
                            if cache is not None:
                                cache.close()
                    print(canonical_json({"pass": pass_index + 1, "workload": workload["name"],
                                          "concurrency": concurrency, "results": phase_summary}), flush=True)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(canonical_json(report) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--redis-url", required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--environment", type=Path)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 8])
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.85, 0.9, 0.95, 0.98])
    parser.add_argument("--ttl", type=int, default=300)
    parser.add_argument("--max-entries", type=int, default=128)
    parser.add_argument("--candidate-limit", type=int, default=30)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if urlparse(args.redis_url).hostname not in {"127.0.0.1", "localhost", "::1"}:
        parser.error("This experiment only accepts a dedicated loopback Redis endpoint.")
    if not args.concurrency or any(value not in {1, 8} for value in args.concurrency):
        parser.error("The bounded experiment supports concurrency 1 and 8.")
    if not args.thresholds or len(args.thresholds) > 8 or any(not 0 < value < 1 for value in args.thresholds):
        parser.error("Provide 1-8 cosine thresholds strictly between zero and one.")
    if not 1 <= args.top_k <= args.candidate_limit <= 100:
        parser.error("Require 1 <= top-k <= candidate-limit <= 100.")
    if not 1 <= args.passes <= 5 or not 1 <= args.ttl <= 86400 or not 1 <= args.max_entries <= 10000:
        parser.error("Use 1-5 passes, a 1-86400 second TTL, and 1-10000 maximum cache entries.")
    sys.path.insert(0, str(ROOT))
    result = run(args)
    args.output.write_text(canonical_json(result) + "\n", encoding="utf-8")
    print(canonical_json({"output": str(args.output), "cases": len(result["cases"]), "queries": len(result["queries"])}))


if __name__ == "__main__":
    main()
