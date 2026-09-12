"""Keep experimental Redis result reuse bounded, scoped, and observable.

The production server does not import this module. A semantic hit returns an
original query's payload without adding the new query as another centroid.
This avoids chains of individually close queries drifting through the cache.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def scope_key(model_identity: Dict[str, Any], corpus_fingerprint: str,
              filters: Dict[str, Any], retrieval_settings: Dict[str, Any]) -> str:
    normalized_filters = {key: sorted(set(value)) if isinstance(value, list) else value
                          for key, value in filters.items() if value is not None}
    value = {"model": model_identity, "corpus": corpus_fingerprint,
             "filters": normalized_filters, "retrieval": retrieval_settings}
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def packed_vector(vector: Sequence[float], dimension: int) -> bytes:
    if len(vector) != dimension or not all(math.isfinite(float(value)) for value in vector):
        raise ValueError("Query vector dimension or coordinates are invalid.")
    if not any(float(value) != 0 for value in vector):
        raise ValueError("Cosine cache lookup requires a nonzero query vector.")
    try:
        packed = struct.pack(f"<{dimension}f", *vector)
    except (OverflowError, struct.error) as error:
        raise ValueError("Query coordinates must fit float32.") from error
    if not any(struct.unpack(f"<{dimension}f", packed)):
        raise ValueError("Query vector becomes zero after float32 conversion.")
    return packed


@dataclass
class CacheHit:
    query_id: str
    payload: Dict[str, Any]
    similarity: float


_STORE = """
local clock = redis.call('TIME')
local now = tonumber(clock[1]) + tonumber(clock[2]) / 1000000
local ttl = tonumber(ARGV[1])
local maximum = tonumber(ARGV[2])
redis.call('HSET', KEYS[1], unpack(ARGV, 3))
redis.call('EXPIRE', KEYS[1], ttl)
redis.call('ZADD', KEYS[2], now, KEYS[1])
redis.call('EXPIRE', KEYS[2], ttl)
local expired = redis.call('ZRANGEBYSCORE', KEYS[2], '-inf', now - ttl)
for _, key in ipairs(expired) do
  redis.call('DEL', key)
  redis.call('ZREM', KEYS[2], key)
end
local extra = redis.call('ZCARD', KEYS[2]) - maximum
if extra > 0 then
  local oldest = redis.call('ZRANGE', KEYS[2], 0, extra - 1)
  for _, key in ipairs(oldest) do
    redis.call('DEL', key)
    redis.call('ZREM', KEYS[2], key)
  end
end
return redis.call('ZCARD', KEYS[2])
"""


class RedisResultCache:
    """Use a private prefix, atomic FIFO retention, and Redis-side exact KNN."""

    def __init__(self, client: Any, *, dimension: int, mode: str, threshold: float = 0.9,
                 ttl_seconds: int = 300, max_entries: int = 128,
                 prefix: Optional[str] = None) -> None:
        if mode not in {"exact", "semantic"}:
            raise ValueError("Cache mode must be exact or semantic.")
        if not 1 <= dimension <= 65536 or not 0 < threshold < 1:
            raise ValueError("Cache dimension and threshold are invalid.")
        if not 1 <= ttl_seconds <= 86400 or not 1 <= max_entries <= 10000:
            raise ValueError("Cache TTL and maximum entry count are outside the experiment limits.")
        self.client = client
        self.dimension = dimension
        self.mode = mode
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self.prefix = prefix or "agent-semantic-benchmark:" + uuid.uuid4().hex[:12] + ":"
        if not re.fullmatch(r"agent-semantic-benchmark:[a-zA-Z0-9_-]+:", self.prefix):
            raise ValueError("Cache prefix must be an isolated experiment namespace.")
        self.index_name = self.prefix + "index"
        self.entry_prefix = self.prefix + "entry:"
        self.recent_key = self.prefix + "recent"
        self._index_created = False
        self._store = client.register_script(_STORE)
        if mode == "semantic":
            client.execute_command(
                "FT.CREATE", self.index_name, "ON", "HASH", "PREFIX", 1, self.entry_prefix,
                "SCHEMA", "scope", "TAG", "embedding", "VECTOR", "FLAT", 6,
                "TYPE", "FLOAT32", "DIM", dimension, "DISTANCE_METRIC", "COSINE",
            )
            self._index_created = True

    def _key(self, scope: str, normalized_query: str) -> str:
        if not re.fullmatch(r"[a-f0-9]{64}", scope):
            raise ValueError("Cache scope must be a SHA-256 digest.")
        digest = hashlib.sha256(normalized_query.encode("utf-8")).hexdigest()
        return self.entry_prefix + scope + ":" + digest

    def lookup(self, scope: str, normalized_query: str, vector: Sequence[float]) -> Optional[CacheHit]:
        key = self._key(scope, normalized_query)
        if self.mode == "exact":
            payload, query_id = self.client.hmget(key, "payload", "query_id")
            if payload is None or query_id is None:
                return None
            return CacheHit(query_id.decode("utf-8"), json.loads(payload), 1.0)
        raw = self.client.execute_command(
            "FT.SEARCH", self.index_name,
            f"(@scope:{{{scope}}})=>[KNN 1 @embedding $vector AS distance]",
            "PARAMS", 2, "vector", packed_vector(vector, self.dimension),
            "SORTBY", "distance", "ASC", "RETURN", 3, "distance", "payload", "query_id",
            "LIMIT", 0, 1, "DIALECT", 2,
        )
        if isinstance(raw, dict):
            results = raw.get(b"results", raw.get("results", []))
            if not results:
                return None
            values = results[0].get(b"extra_attributes", results[0].get("extra_attributes", {}))
            values = {key.encode("utf-8") if isinstance(key, str) else key: value
                      for key, value in values.items()}
        else:
            if not raw or not raw[0] or len(raw) < 3 or raw[2] is None:
                return None
            values = dict(zip(raw[2][::2], raw[2][1::2]))
        if any(values.get(key) is None for key in (b"distance", b"payload", b"query_id")):
            return None
        similarity = 1.0 - float(values[b"distance"])
        if not math.isfinite(similarity) or similarity <= self.threshold:
            return None
        return CacheHit(values[b"query_id"].decode("utf-8"), json.loads(values[b"payload"]), similarity)

    def store(self, scope: str, normalized_query: str, query_id: str,
              vector: Sequence[float], payload: Dict[str, Any]) -> None:
        encoded = canonical_json(payload)
        if len(encoded.encode("utf-8")) > 1000000:
            raise ValueError("Cached result exceeds the one-megabyte experiment payload ceiling.")
        fields: List[Any] = ["scope", scope, "query_id", query_id, "payload", encoded]
        if self.mode == "semantic":
            fields.extend(["embedding", packed_vector(vector, self.dimension)])
        self._store(keys=[self._key(scope, normalized_query), self.recent_key],
                    args=[self.ttl_seconds, self.max_entries, *fields])

    def count(self) -> int:
        return int(self.client.zcard(self.recent_key))

    def clear(self) -> None:
        keys = self.client.zrange(self.recent_key, 0, -1)
        if keys:
            self.client.delete(*keys)
        self.client.delete(self.recent_key)

    def close(self) -> None:
        if self._index_created:
            self.client.execute_command("FT.DROPINDEX", self.index_name, "DD")
            self._index_created = False
        self.clear()


def agreement(payload: Dict[str, Any], fresh: Dict[str, Any]) -> Dict[str, Any]:
    cached_ids = [chunk["chunk_id"] for chunk in payload["chunks"]]
    fresh_ids = [chunk["chunk_id"] for chunk in fresh["chunks"]]
    cached_documents = {chunk["document_id"] for chunk in payload["chunks"]}
    fresh_documents = {chunk["document_id"] for chunk in fresh["chunks"]}
    return {
        "ordered_chunk_ids_equal": cached_ids == fresh_ids,
        "top_k_overlap": len(set(cached_ids) & set(fresh_ids)) / len(fresh_ids) if fresh_ids else None,
        "empty_result_mismatch": bool(cached_ids) != bool(fresh_ids),
        "document_overlap": len(cached_documents & fresh_documents) / len(fresh_documents) if fresh_documents else None,
        "fresh_documents_missing": sorted(fresh_documents - cached_documents),
        "cached_documents_extra": sorted(cached_documents - fresh_documents),
        "cached_chunk_ids": cached_ids,
    }
