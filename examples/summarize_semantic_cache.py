"""Pool semantic-cache samples without averaging percentiles across passes."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from benchmark_retrieval import percentile


def average(values: Sequence[float]) -> Any:
    return statistics.mean(values) if values else None


def summarize(data: Dict[str, Any]) -> Dict[str, Any]:
    queries = {query["id"]: query for query in data["queries"]}
    groups: Dict[Tuple[str, int, str], List[Dict[str, Any]]] = defaultdict(list)
    for case in data["cases"]:
        groups[(case["workload"], case["concurrency"], case["variant"])].append(case)
    result: Dict[str, Any] = {
        "scope": "Pooled active-call latency; executor waiting and query embedding/provider latency excluded",
        "pooling": "All request samples across passes; throughput is total requests divided by sum of case wall times",
        "query_count": len(queries), "passes": data["passes"], "corpus": data["corpus"],
        "case_count": len(data["cases"]),
        "timed_requests": sum(case["requests"] for case in data["cases"]),
        "methodology_notes": [
            "Cold and mixed start empty, but earlier completed misses can populate later lookups within a pass.",
            "Warm, paraphrases, hard neighbors, filters, and out-of-domain scenarios prefill only the fourteen anchors.",
            "Eight-worker tasks follow a fixed fixture order; each related group and its immediate repeat can be in flight before the first store completes.",
            "The observed zero-hit empty-cache eight-worker bursts do not predict steady-state cache hit rates.",
            "Known non-equivalent reuse counts cover only an explicitly labeled query/reference pair, not all false positives or clinical errors.",
            "Repeated passes repeat the same linguistic examples; they increase timing samples, not the number of independently reviewed query relationships.",
        ],
        "embedding_measurement": data.get("embedding_measurement_excluded_from_cache_timings"),
        "groups": [], "representative_semantic_hits_at_0_90": [],
    }
    for (workload, concurrency, variant), cases in sorted(groups.items()):
        rows = [row for case in cases for row in case["requests_detail"]]
        hits = [row for row in rows if row["cache_hit"]]
        semantic = [row for row in hits if row["hit_type"] == "semantic"]
        misses = [row for row in rows if not row["cache_hit"]]
        elapsed = sum(case["wall_seconds"] for case in cases)
        client_cpu = sum(case["client_process_cpu_seconds"] for case in cases)
        redis_cpu = sum(case["redis_process_cpu_seconds"] for case in cases)

        def set_changed(row: Dict[str, Any]) -> bool:
            return set(queries[row["cache_source_query_id"]]["fresh_chunk_ids"]) != set(queries[row["query_id"]]["fresh_chunk_ids"])

        result["groups"].append({
            "workload": workload, "concurrency": concurrency, "variant": variant,
            "passes": len(cases), "requests": len(rows), "hits": len(hits),
            "exact_text_hits": len(hits) - len(semantic), "semantic_hits": len(semantic),
            "hit_rate": len(hits) / len(rows),
            "latency_mean_ms": average([row["latency_ms"] for row in rows]),
            "latency_p50_ms": percentile([row["latency_ms"] for row in rows], 0.5),
            "latency_p95_ms": percentile([row["latency_ms"] for row in rows], 0.95),
            "completed_requests_per_second": len(rows) / elapsed,
            "client_cpu_ms_per_request": client_cpu * 1000 / len(rows),
            "redis_cpu_ms_per_request": redis_cpu * 1000 / len(rows),
            "lookup_mean_ms": average([row["lookup_ms"] for row in rows]) if variant != "fresh" else None,
            "miss_store_mean_ms": average([row["store_ms"] for row in misses]) if variant != "fresh" else None,
            "miss_retrieve_mean_ms": average([row["fresh_retrieval_ms"] for row in misses]),
            "hit_latency_mean_ms": average([row["latency_ms"] for row in hits]),
            "hit_latency_p95_ms": percentile([row["latency_ms"] for row in hits], 0.95) if hits else None,
            "hit_overlap_mean": average([row["agreement"]["top_k_overlap"] for row in hits if row["agreement"]["top_k_overlap"] is not None]),
            "semantic_overlap_mean": average([row["agreement"]["top_k_overlap"] for row in semantic if row["agreement"]["top_k_overlap"] is not None]),
            "semantic_document_overlap_mean": average([row["agreement"]["document_overlap"] for row in semantic if row["agreement"]["document_overlap"] is not None]),
            "hit_chunk_set_changes": sum(set_changed(row) for row in hits),
            "semantic_chunk_set_changes": sum(set_changed(row) for row in semantic),
            "semantic_ordered_changes": sum(not row["agreement"]["ordered_chunk_ids_equal"] for row in semantic),
            "semantic_document_pool_changes": sum(bool(row["agreement"]["fresh_documents_missing_count"] or row["agreement"]["cached_documents_extra_count"]) for row in semantic),
            "empty_mismatches": sum(row["agreement"]["empty_result_mismatch"] for row in hits),
            "known_non_equivalent_reference_reuses": sum(row["non_equivalent_reference_reused"] for row in hits),
            "scope_mismatches": sum(row["scope_mismatch"] for row in hits),
            "unique_semantic_source_target_pairs": len({(row["query_id"], row["cache_source_query_id"]) for row in semantic}),
        })
        if workload == "mixed" and concurrency == 1 and variant == "semantic_0.90":
            unique = {}
            for row in semantic:
                pair = (row["query_id"], row["cache_source_query_id"])
                unique.setdefault(pair, row)
            examples = sorted(unique.values(), key=lambda row: (not row["non_equivalent_reference_reused"], row["agreement"]["top_k_overlap"] or 0))[:10]
            result["representative_semantic_hits_at_0_90"] = [{
                "query_id": row["query_id"], "query": queries[row["query_id"]]["text"],
                "source_id": row["cache_source_query_id"], "source_query": queries[row["cache_source_query_id"]]["text"],
                "similarity": row["cache_similarity"], "chunk_overlap": row["agreement"]["top_k_overlap"],
                "document_overlap": row["agreement"]["document_overlap"],
                "non_equivalent_reference_reused": row["non_equivalent_reference_reused"],
                "fresh_chunk_ids": queries[row["query_id"]]["fresh_chunk_ids"],
                "cached_chunk_ids": queries[row["cache_source_query_id"]]["fresh_chunk_ids"],
            } for row in examples]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.input.read_bytes()
    result = summarize(json.loads(raw.decode("utf-8")))
    result["raw_results_sha256"] = hashlib.sha256(raw).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "groups": len(result["groups"])}))


if __name__ == "__main__":
    main()
