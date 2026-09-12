"""Compare frozen and native retrieval on one offline corpus snapshot.

The source databases are opened read-only. Derived search indexes live in a
temporary copy, and cached document embeddings never fall back to an API.
Query vectors are selected cached document vectors, so this measures execution
and ranking agreement, not semantic retrieval quality or embedding latency.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sqlite3
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import types
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUERIES = [
    "diabetes treatment blood pressure",
    "慢性肾病 高血压 糖尿病",
    "pneumonia fever antibiotic",
    "asthma children inhaler",
]


def load_reference(path: str, module_name: str, revision: str) -> types.ModuleType:
    source = subprocess.check_output(
        ["git", "show", f"{revision}:{path}"], cwd=ROOT,
    ).decode("utf-8")
    module = types.ModuleType(module_name)
    module.__file__ = f"git:{revision}:{path}"
    module.__package__ = module_name.rsplit(".", 1)[0]
    sys.modules[module_name] = module
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module


def copy_database(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise ValueError("The requested source database does not exist.")
    original = sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)
    copied = sqlite3.connect(destination)
    try:
        original.backup(copied)
    finally:
        copied.close()
        original.close()


def corpus_fingerprint(connection: sqlite3.Connection) -> str:
    digest = hashlib.sha256()
    for table in ("rag_documents", "rag_chunks"):
        for key, payload in connection.execute(f"SELECT id, payload FROM {table} ORDER BY id"):
            digest.update(table.encode("ascii"))
            digest.update(key.encode("utf-8"))
            digest.update(payload.encode("utf-8"))
    return digest.hexdigest()


def source_fingerprints(paths: Sequence[str], root: Path = ROOT) -> Dict[str, str]:
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in paths if (root / name).is_file()}


class FixedCachedEmbeddings:
    """Read float64 document vectors and use deterministic cached query vectors."""

    model_id = "benchmark:fixed-cached-query"

    def __init__(self, cache: Path, chunks: Sequence[Any], namespace: Optional[str] = None) -> None:
        connection = sqlite3.connect(cache.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            namespaces = connection.execute(
                "SELECT namespace, model_id, dimension, COUNT(*) FROM rag_embedding_cache "
                "GROUP BY namespace, model_id, dimension"
            ).fetchall()
            if namespace is None:
                if len(namespaces) != 1:
                    raise ValueError("Select --namespace when the embedding cache has multiple identities.")
                namespace = namespaces[0][0]
            selected = [row for row in namespaces if row[0] == namespace]
            if len(selected) != 1:
                raise ValueError("The selected cache namespace must have one model and dimension.")
            self.namespace = namespace
            self.cached_model_id = selected[0][1]
            self.dimension = selected[0][2]
            self._vectors: Dict[str, List[float]] = {}
            for digest, blob in connection.execute(
                "SELECT text_sha256, embedding FROM rag_embedding_cache WHERE namespace=?", (namespace,),
            ):
                if len(blob) != self.dimension * 8:
                    raise ValueError("Embedding cache blobs must be dimension * 8 float64 bytes.")
                vector = list(struct.unpack(f"<{self.dimension}d", blob))
                if not all(math.isfinite(value) for value in vector):
                    raise ValueError("Embedding cache contains non-finite coordinates.")
                self._vectors[digest] = vector
        finally:
            connection.close()
        ordered = sorted(chunks, key=lambda chunk: chunk.id)
        if not ordered:
            raise ValueError("The corpus has no active child chunks.")
        self._query_vectors = []
        corpus_digest = hashlib.sha256()
        for chunk in ordered:
            digest = self._key(chunk.contextual_text)
            vector = self._vectors.get(digest)
            if vector is None:
                raise ValueError("The cache is incomplete; benchmark refuses remote embedding fallback.")
            corpus_digest.update(chunk.id.encode("utf-8"))
            corpus_digest.update(digest.encode("ascii"))
            corpus_digest.update(struct.pack(f"<{self.dimension}d", *vector))
            self._query_vectors.append(vector)
        self.fingerprint = corpus_digest.hexdigest()
        self.query_calls = 0

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        return [self._vectors[self._key(text)] for text in texts]

    def embed_query(self, text: str) -> List[float]:
        self.query_calls += 1
        position = int(self._key(text)[:16], 16) % len(self._query_vectors)
        return self._query_vectors[position]


def percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    left = math.floor(position)
    right = math.ceil(position)
    return ordered[left] + (ordered[right] - ordered[left]) * (position - left)


def measure(operation: Any, connection: Optional[sqlite3.Connection], samples: int) -> Dict[str, Any]:
    operation()
    timings = []
    hits = []
    for _ in range(samples):
        cpu_started = time.process_time()
        started = time.perf_counter()
        hits = operation()
        timings.append({
            "wall_ms": (time.perf_counter() - started) * 1000,
            "cpu_ms": (time.process_time() - cpu_started) * 1000,
        })
    selects = [0]
    if connection is not None:
        def count(statement: str) -> None:
            if statement.lstrip().upper().startswith("SELECT"):
                selects[0] += 1
        connection.set_trace_callback(count)
        try:
            operation()
        finally:
            connection.set_trace_callback(None)
    ids = [hit.chunk_id if hasattr(hit, "chunk_id") else hit[0] for hit in hits]
    scores = [float(hit.score if hasattr(hit, "score") else hit[2]) for hit in hits]
    if not all(math.isfinite(score) for score in scores):
        raise ValueError("A measured result has a non-finite score.")
    walls = [sample["wall_ms"] for sample in timings]
    return {
        "samples": timings,
        "median_wall_ms": statistics.median(walls),
        "p95_wall_ms": percentile(walls, 0.95),
        "median_cpu_ms": statistics.median(sample["cpu_ms"] for sample in timings),
        "select_count_separate_pass": selects[0] if connection is not None else None,
        "top_ids": ids,
        "top_scores": scores,
    }


def comparison(reference: Dict[str, Any], optimized: Dict[str, Any]) -> Dict[str, Any]:
    original = reference["top_ids"]
    current = optimized["top_ids"]
    common = set(original) & set(current)
    scores_a = dict(zip(original, reference["top_scores"]))
    scores_b = dict(zip(current, optimized["top_scores"]))
    return {
        "ordered_ids_equal": original == current,
        "top_k_overlap": len(common) / len(original) if original else None,
        "max_common_score_delta": max((abs(scores_a[key] - scores_b[key]) for key in common), default=0.0),
        "median_speedup": reference["median_wall_ms"] / max(1e-9, optimized["median_wall_ms"]),
    }


def run(args: argparse.Namespace) -> Dict[str, Any]:
    from agent.rag.models import MedicalQuery, RetrievalFilters
    from agent.rag.repository import SQLiteRAGRepository
    from agent.rag.retrieval import DenseRetriever

    reference_store = load_reference(
        "agent/state/store.py", "agent.state._benchmark_reference_store", args.baseline_ref,
    )
    reference_repo = load_reference(
        "agent/rag/repository.py", "agent.rag._benchmark_reference_repository", args.baseline_ref,
    )
    reference_retrieval = load_reference(
        "agent/rag/retrieval.py", "agent.rag._benchmark_reference_retrieval", args.baseline_ref,
    )
    reference_retrieval.NumPyVectorStore = reference_store.NumPyVectorStore
    variants = ["reference"] if args.baseline_only else ["reference", "optimized"]
    report: Dict[str, Any] = {
        "schema_version": 1, "baseline_ref": args.baseline_ref,
        "working_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "python": platform.python_version(), "platform": platform.platform(),
        "logical_cpu_count": os.cpu_count(),
        "optimized_source_sha256": source_fingerprints([
            "agent/rag/fts.py", "agent/rag/retrieval.py", "agent/rag/repository.py",
            "agent/state/faiss_store.py", "agent/state/store.py",
        ]),
        "samples_per_query": args.samples, "top_k": args.top_k,
        "query_vectors": "SHA-256-selected cached document vectors; not live semantic query embeddings",
        "timing": "Warm indexes; SQL counting is a separate pass; process CPU includes native threads",
        "limitations": [
            "No external model, embedding, OCR, reranker, or sandbox calls.",
            "FTS5 changes BM25 scoring; overlap is agreement, not relevance accuracy.",
            "Small sample p95 is descriptive, not a production latency SLO.",
        ],
        "queries": [], "builds": {},
    }
    with tempfile.TemporaryDirectory(prefix="agent-retrieval-benchmark-") as temporary, ExitStack() as cleanup:
        snapshot = Path(temporary) / "source.sqlite"
        copy_database(args.corpus, snapshot)
        prepared = {}
        for variant in variants:
            database = Path(temporary) / f"{variant}.sqlite"
            copy_database(snapshot, database)
            repository_class = reference_repo.SQLiteRAGRepository if variant == "reference" else SQLiteRAGRepository
            repository = repository_class(database)
            cleanup.callback(repository.close)
            chunks = repository.active_chunks()
            embeddings = FixedCachedEmbeddings(args.cache, chunks, args.namespace)
            if variant == "reference":
                sparse = reference_retrieval.BM25Retriever(repository)
                store = reference_store.NumPyVectorStore()
                dense = reference_retrieval.DenseRetriever(repository, embeddings, store)
            else:
                from agent.rag.fts import SQLiteFTS5BM25Retriever
                from agent.state.faiss_store import FaissVectorStore
                sparse = SQLiteFTS5BM25Retriever(repository)
                store = FaissVectorStore()
                dense = DenseRetriever(repository, embeddings, store)
            started = time.perf_counter()
            sparse.rebuild()
            sparse_ms = (time.perf_counter() - started) * 1000
            started = time.perf_counter()
            dense.rebuild()
            dense_ms = (time.perf_counter() - started) * 1000
            prepared[variant] = (repository, embeddings, sparse, dense, store)
            report["builds"][variant] = {"sparse_ms": sparse_ms, "dense_ms": dense_ms}
            identity = {"active_child_chunks": len(chunks), "dimension": embeddings.dimension,
                        "corpus_vector_fingerprint": embeddings.fingerprint,
                        "corpus_payload_fingerprint": corpus_fingerprint(repository._connection),
                        "cached_model_id": embeddings.cached_model_id, "cache_namespace": embeddings.namespace}
            if "corpus" in report and report["corpus"] != identity:
                raise ValueError("Baseline and optimized snapshots do not contain identical vectors and chunks.")
            report["corpus"] = identity
        query_cases = [(text, RetrievalFilters()) for text in DEFAULT_QUERIES]
        query_cases.append((DEFAULT_QUERIES[0], RetrievalFilters(language="en")))
        query_cases.append((DEFAULT_QUERIES[2], RetrievalFilters(language="zz-benchmark-no-match")))
        for position, (text, filters) in enumerate(query_cases):
            query = MedicalQuery(text, text, [text], [text], filters=filters)
            row: Dict[str, Any] = {"query": text, "filters": vars(filters), "variants": {}}
            # Alternate execution order to reduce systematic thermal/cache bias.
            order = variants if position % 2 == 0 else list(reversed(variants))
            for variant in order:
                repository, embeddings, sparse, dense, store = prepared[variant]
                row["variants"][variant] = {
                    "bm25": measure(lambda: sparse.search(query, args.top_k), repository._connection, args.samples),
                    "dense": measure(lambda: dense.search(query, args.top_k), repository._connection, args.samples),
                    "vector_only": measure(lambda: store.search(embeddings.embed_query(text), args.top_k), None, args.samples),
                }
            if len(variants) == 2:
                row["comparison"] = {
                    name: comparison(row["variants"]["reference"][name], row["variants"]["optimized"][name])
                    for name in ("bm25", "dense", "vector_only")
                }
            report["queries"].append(row)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--namespace")
    parser.add_argument("--baseline-ref", default="97fea19")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.samples <= 20 or not 1 <= args.top_k <= 100:
        parser.error("Use 1-20 samples and top-k between 1 and 100.")
    sys.path.insert(0, str(ROOT))
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "corpus": result["corpus"]}))


if __name__ == "__main__":
    main()
