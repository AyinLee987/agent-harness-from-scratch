"""Record real query vectors once, without changing the document embedding cache.

Retrieval timing can then replay identical inputs offline. A small set of
single-input calls records the separate online embedding cost; batched calls
prepare the remaining fixtures and are not treated as single-query latency.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sqlite3
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import dotenv_values
from agent.memory.embeddings import OpenAICompatibleEmbeddingProvider
from agent.rag.query import MedicalQueryPlanner
from agent.retry import RetryPolicy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, default=ROOT / "experiments/semantic-cache/queries.json")
    parser.add_argument("--output", type=Path, default=ROOT / "data/semantic_cache_queries.json")
    parser.add_argument("--single-samples", type=int, default=12)
    args = parser.parse_args()
    settings = {**dotenv_values(ROOT / ".env"), **os.environ}
    model = settings.get("RAG_EMBEDDING_MODEL") or settings.get("OPENAI_EMBED_MODEL")
    base_url = settings.get("RAG_EMBEDDING_BASE_URL") or settings.get("OPENAI_BASE_URL")
    if not model:
        raise SystemExit("Set the existing RAG embedding model before preparing this experiment.")
    namespace = hashlib.sha256(json.dumps([
        base_url or "https://api.openai.com/v1", model,
    ]).encode("utf-8")).hexdigest()
    cache_path = Path(settings.get("RAG_EMBEDDING_CACHE_DB_PATH") or ROOT / "data/rag_embeddings.sqlite")
    connection = sqlite3.connect(cache_path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        identities = connection.execute(
            "SELECT model_id, dimension FROM rag_embedding_cache WHERE namespace=? "
            "GROUP BY model_id, dimension", (namespace,),
        ).fetchall()
    finally:
        connection.close()
    if len(identities) != 1 or identities[0][0] != "rag:" + model:
        raise SystemExit("The configured provider must match one existing document-vector identity.")
    dimension = identities[0][1]
    fixture_bytes = args.queries.read_bytes()
    fixture = json.loads(fixture_bytes)
    rows = fixture["queries"]
    if not 1 <= len(rows) <= 200 or not 0 <= args.single_samples <= 200:
        raise SystemExit("This experiment is bounded to 200 query fixtures and single-input samples.")
    planner = MedicalQueryPlanner()
    texts: List[str] = []
    for row in rows:
        planned = planner.plan(row["text"])
        row["embedding_text"] = " ".join(planned.semantic_queries) or planned.normalized
        if len(row["embedding_text"]) > 2048:
            raise SystemExit("Query fixture exceeds the experiment input bound.")
        if row["embedding_text"] not in texts:
            texts.append(row["embedding_text"])
    identity = {"model": model, "model_id": "rag:" + model, "dimension": dimension,
                "namespace": namespace, "provider_fingerprint": namespace}
    vectors: Dict[str, List[float]] = {}
    measurements: List[Dict[str, Any]] = []
    if args.output.exists():
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        if previous.get("model_identity") != identity:
            raise SystemExit("Existing query recording has a different provider identity.")
        for row in previous.get("queries", []):
            if "vector" in row:
                vectors[row["embedding_text"]] = row["vector"]
        measurements = previous.get("embedding_measurement", {}).get("requests", [])
    provider = OpenAICompatibleEmbeddingProvider(
        model=model, base_url=base_url,
        api_key=settings.get("RAG_EMBEDDING_API_KEY") or settings.get("OPENAI_API_KEY"),
        provider_name="rag", dimension=dimension, batch_size=20,
        retry_policy=RetryPolicy(timeout_seconds=30, max_attempts=1, total_deadline_seconds=35),
    )

    def save() -> None:
        singles = [item["wall_ms"] for item in measurements if item["kind"] == "single"]
        report = {**fixture, "model_identity": identity,
                  "source_fixture_sha256": hashlib.sha256(fixture_bytes).hexdigest(),
                  "prepared_at": datetime.now(timezone.utc).isoformat(),
                  "embedding_measurement": {
                      "requests": measurements,
                      "single_request_count": len(singles),
                      "single_median_ms": statistics.median(singles) if singles else None,
                      "single_mean_ms": statistics.mean(singles) if singles else None,
                      "notes": "Real configured provider; sequential singles; no retries; batches are preparation only.",
                  },
                  "queries": [{**row, **({"vector": vectors[row["embedding_text"]]}
                              if row["embedding_text"] in vectors else {})} for row in rows]}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(args.output)

    try:
        pending = [text for text in texts if text not in vectors]
        count = min(args.single_samples, len(pending))
        singles = [pending[index * len(pending) // count] for index in range(count)] if count else []
        remaining = [text for text in pending if text not in singles]
        batches = [[text] for text in singles] + [remaining[start:start + 20]
                   for start in range(0, len(remaining), 20)]
        for index, batch in enumerate(batches):
            started = time.perf_counter()
            result = provider.embed_documents(batch)
            elapsed = (time.perf_counter() - started) * 1000
            for text, vector in zip(batch, result):
                if len(vector) != dimension or not all(math.isfinite(value) for value in vector):
                    raise ValueError("Query embedding does not match the document-vector space.")
                vectors[text] = vector
            measurements.append({"kind": "single" if index < count else "batch",
                                 "input_count": len(batch), "wall_ms": elapsed})
            save()
            print(json.dumps({"completed_vectors": len(vectors), "total_vectors": len(texts),
                              "request_inputs": len(batch), "wall_ms": round(elapsed, 2)}), flush=True)
        save()
    finally:
        provider._client.close()


if __name__ == "__main__":
    main()
