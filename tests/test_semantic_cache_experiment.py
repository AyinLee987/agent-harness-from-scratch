"""Guard the isolated result-cache experiment without requiring Redis by default."""

from __future__ import annotations

import json
import math
import os
import struct
import time
import uuid
from typing import Any, Callable, Dict, Iterator, List, Tuple

import pytest

from examples.semantic_cache import RedisResultCache, agreement, packed_vector, scope_key


def _scope(**changes: Any) -> str:
    values = {
        "model_identity": {"provider": "test", "model": "embedding-v1", "dimension": 3},
        "corpus_fingerprint": "corpus-v1",
        "filters": {"document_ids": ["document-a"], "jurisdiction": "CN"},
        "retrieval_settings": {"top_k": 2, "reranker": "heuristic-v1"},
    }
    values.update(changes)
    return scope_key(**values)


def _payload(*chunks: Tuple[str, str]) -> Dict[str, Any]:
    return {"chunks": [{"chunk_id": chunk_id, "document_id": document_id}
                       for chunk_id, document_id in chunks]}


class _FakeRedis:
    def __init__(self, response: Any = None) -> None:
        self.response = response
        self.exact_response: List[Any] = [None, None]
        self.commands: List[Tuple[Any, ...]] = []
        self.writes: List[Dict[str, Any]] = []

    def register_script(self, script: str) -> Callable[..., int]:
        def store(**kwargs: Any) -> int:
            self.writes.append(kwargs)
            return len(self.writes)
        return store

    def execute_command(self, *args: Any) -> Any:
        self.commands.append(args)
        return self.response if args[0] == "FT.SEARCH" else True

    def hmget(self, *args: Any) -> List[Any]:
        self.commands.append(("HMGET", *args))
        return self.exact_response


def _search_response(distance: str, protocol: int) -> Any:
    attributes = {b"distance": distance.encode("ascii"), b"payload": b'{"chunks":[]}',
                  b"query_id": b"original-query"}
    if protocol == 3:
        return {b"attributes": [], b"format": b"STRING", b"total_results": 1, b"warning": [],
                b"results": [{b"id": b"owned-entry", b"extra_attributes": attributes, b"values": []}]}
    return [1, b"owned-entry", [value for pair in attributes.items() for value in pair]]


def test_scope_normalizes_filter_order_duplicates_and_absent_values() -> None:
    first = _scope(filters={"document_ids": ["b", "a", "a"], "unused": None})
    second = _scope(filters={"document_ids": ["a", "b"]})
    assert first == second
    assert _scope(model_identity={"dimension": 3, "model": "embedding-v1", "provider": "test"}) == _scope()


@pytest.mark.parametrize("changes", [
    {"model_identity": {"provider": "test", "model": "embedding-v2", "dimension": 3}},
    {"corpus_fingerprint": "corpus-v2"},
    {"filters": {"document_ids": ["document-b"], "jurisdiction": "CN"}},
    {"filters": {"document_ids": ["document-a"], "jurisdiction": "US"}},
    {"retrieval_settings": {"top_k": 3, "reranker": "heuristic-v1"}},
    {"retrieval_settings": {"top_k": 2, "reranker": "heuristic-v2"}},
])
def test_scope_changes_when_retrieval_identity_changes(changes: Dict[str, Any]) -> None:
    assert _scope(**changes) != _scope()


def test_vector_encoding_uses_little_endian_float32() -> None:
    assert packed_vector([1.0, -0.5, 2.0], 3) == struct.pack("<3f", 1.0, -0.5, 2.0)


@pytest.mark.parametrize("vector,dimension", [
    ([], 2), ([1.0], 2), ([1.0, 2.0, 3.0], 2),
    ([0.0, -0.0], 2), ([float("nan"), 1.0], 2),
    ([float("inf"), 1.0], 2), ([float("-inf"), 1.0], 2), ([1e39, 1.0], 2),
])
def test_invalid_vectors_are_rejected(vector: List[float], dimension: int) -> None:
    with pytest.raises(ValueError):
        packed_vector(vector, dimension)


def test_vector_underflow_cannot_turn_nonzero_input_into_zero_cosine_vector() -> None:
    with pytest.raises(ValueError):
        packed_vector([1e-50, 0.0], 2)


@pytest.mark.parametrize("distance,expected_hit", [
    ("0", True), ("0.099999", True), ("0.1", False), ("0.100001", False),
    ("nan", False), ("inf", False), ("-inf", False),
])
@pytest.mark.parametrize("protocol", [2, 3])
def test_semantic_hit_requires_finite_cosine_strictly_above_threshold(
    distance: str, expected_hit: bool, protocol: int,
) -> None:
    client = _FakeRedis(_search_response(distance, protocol))
    cache = RedisResultCache(client, dimension=3, mode="semantic", threshold=0.9)
    hit = cache.lookup(_scope(), "paraphrase", [1.0, 0.0, 0.0])
    assert (hit is not None) == expected_hit
    if hit is not None:
        assert hit.query_id == "original-query"
        assert hit.payload == {"chunks": []}
    assert client.writes == []


@pytest.mark.parametrize("response", [
    None, [], [0], [1, b"entry"], [1, b"entry", None],
    [1, b"entry", [b"distance", b"0"]],
    [1, b"entry", [b"distance", b"0", b"payload", None, b"query_id", b"query"]],
    {b"total_results": 0, b"results": []},
    {b"total_results": 1, b"results": []},
    {b"total_results": 1, b"results": [{b"extra_attributes": {b"distance": b"0"}}]},
])
def test_missing_or_expired_search_fields_are_a_miss(response: Any) -> None:
    cache = RedisResultCache(_FakeRedis(response), dimension=3, mode="semantic")
    assert cache.lookup(_scope(), "query", [1.0, 0.0, 0.0]) is None


def test_semantic_search_filters_scope_inside_knn_query() -> None:
    client = _FakeRedis([0])
    cache = RedisResultCache(client, dimension=3, mode="semantic")
    cache.lookup(_scope(), "query", [1.0, 0.0, 0.0])
    command = client.commands[-1]
    assert command[0] == "FT.SEARCH"
    assert command[2] == f"(@scope:{{{_scope()}}})=>[KNN 1 @embedding $vector AS distance]"


@pytest.mark.parametrize("vector", [[0.0, 0.0, 0.0], [float("nan"), 0.0, 1.0], [1.0]])
def test_semantic_invalid_vectors_never_reach_redis(vector: List[float]) -> None:
    client = _FakeRedis()
    cache = RedisResultCache(client, dimension=3, mode="semantic")
    with pytest.raises(ValueError):
        cache.lookup(_scope(), "query", vector)
    with pytest.raises(ValueError):
        cache.store(_scope(), "query", "source", vector, _payload())
    assert [command[0] for command in client.commands] == ["FT.CREATE"]
    assert client.writes == []


def test_exact_hit_reads_original_payload_without_search_or_write() -> None:
    client = _FakeRedis()
    client.exact_response = [json.dumps(_payload(("chunk-a", "document-a"))).encode(), b"query-a"]
    cache = RedisResultCache(client, dimension=3, mode="exact")
    hit = cache.lookup(_scope(), "identical query", [])
    assert hit is not None
    assert hit.query_id == "query-a"
    assert hit.similarity == 1.0
    assert hit.payload == _payload(("chunk-a", "document-a"))
    assert [command[0] for command in client.commands] == ["HMGET"]
    assert client.writes == []


@pytest.mark.parametrize("response", [[None, None], [b"{}", None], [None, b"query-a"]])
def test_exact_incomplete_entry_is_a_miss(response: List[Any]) -> None:
    client = _FakeRedis()
    client.exact_response = response
    cache = RedisResultCache(client, dimension=3, mode="exact")
    assert cache.lookup(_scope(), "query", []) is None


def test_agreement_separates_ranking_overlap_and_document_changes() -> None:
    cached = _payload(("a", "document-a"), ("b", "document-b"))
    fresh = _payload(("b", "document-b"), ("c", "document-c"))
    result = agreement(cached, fresh)
    assert result == {
        "ordered_chunk_ids_equal": False,
        "top_k_overlap": 0.5,
        "empty_result_mismatch": False,
        "document_overlap": 0.5,
        "fresh_documents_missing": ["document-c"],
        "cached_documents_extra": ["document-a"],
        "cached_chunk_ids": ["a", "b"],
    }


def test_agreement_detects_reordering_even_with_complete_overlap() -> None:
    cached = _payload(("a", "document-a"), ("b", "document-b"))
    fresh = _payload(("b", "document-b"), ("a", "document-a"))
    result = agreement(cached, fresh)
    assert result["ordered_chunk_ids_equal"] is False
    assert result["top_k_overlap"] == result["document_overlap"] == 1.0


@pytest.mark.parametrize("cached,fresh,mismatch,overlap", [
    (_payload(), _payload(), False, None),
    (_payload(("a", "document-a")), _payload(), True, None),
    (_payload(), _payload(("a", "document-a")), True, 0.0),
])
def test_agreement_accounts_for_empty_results(
    cached: Dict[str, Any], fresh: Dict[str, Any], mismatch: bool, overlap: Any,
) -> None:
    result = agreement(cached, fresh)
    assert result["empty_result_mismatch"] is mismatch
    assert result["top_k_overlap"] == overlap
    assert result["document_overlap"] == overlap
    assert result["ordered_chunk_ids_equal"] is (not mismatch)


@pytest.fixture(params=[2, 3], ids=["resp2", "resp3"])
def redis_cache_factory(request: pytest.FixtureRequest) -> Iterator[Callable[..., RedisResultCache]]:
    redis_url = os.environ.get("SEMANTIC_CACHE_TEST_REDIS_URL")
    if not redis_url:
        pytest.skip("Set SEMANTIC_CACHE_TEST_REDIS_URL to an isolated Redis with vector search.")
    redis = pytest.importorskip("redis")
    client = redis.Redis.from_url(redis_url, protocol=request.param, decode_responses=False, socket_timeout=5)
    client.ping()
    caches: List[RedisResultCache] = []

    def create(**kwargs: Any) -> RedisResultCache:
        prefix = "agent-semantic-benchmark:test_" + uuid.uuid4().hex[:12] + ":"
        cache = RedisResultCache(client, dimension=3, prefix=prefix, **kwargs)
        caches.append(cache)
        return cache

    try:
        yield create
    finally:
        for cache in reversed(caches):
            cache.close()
        client.close()


@pytest.mark.parametrize("mode", ["exact", "semantic"])
def test_redis_distinguishes_exact_queries_and_semantic_paraphrases(
    redis_cache_factory: Callable[..., RedisResultCache], mode: str,
) -> None:
    cache = redis_cache_factory(mode=mode)
    payload = _payload(("a", "document-a"))
    cache.store(_scope(), "original question", "original", [1.0, 0.0, 0.0], payload)
    original = cache.lookup(_scope(), "original question", [1.0, 0.0, 0.0])
    assert original is not None and original.payload == payload
    paraphrase = cache.lookup(_scope(), "rephrased question", [1.0, 0.01, 0.0])
    assert (paraphrase is not None) == (mode == "semantic")
    if paraphrase is not None:
        assert paraphrase.query_id == "original"
    assert cache.count() == 1


@pytest.mark.parametrize("changes", [
    {"model_identity": {"provider": "test", "model": "embedding-v2", "dimension": 3}},
    {"corpus_fingerprint": "corpus-v2"},
    {"filters": {"document_ids": ["document-b"], "jurisdiction": "CN"}},
    {"retrieval_settings": {"top_k": 3, "reranker": "heuristic-v1"}},
])
@pytest.mark.parametrize("mode", ["exact", "semantic"])
def test_redis_never_reuses_results_across_scope_changes(
    redis_cache_factory: Callable[..., RedisResultCache], mode: str, changes: Dict[str, Any],
) -> None:
    cache = redis_cache_factory(mode=mode)
    cache.store(_scope(), "same query", "source", [1.0, 0.0, 0.0], _payload())
    assert cache.lookup(_scope(**changes), "same query", [1.0, 0.0, 0.0]) is None


def test_redis_semantic_hits_do_not_insert_aliases_or_drift_from_source(
    redis_cache_factory: Callable[..., RedisResultCache],
) -> None:
    cache = redis_cache_factory(mode="semantic", threshold=0.9)
    cache.store(_scope(), "source question", "source", [1.0, 0.0, 0.0], _payload())
    angle = math.radians(20)
    nearby = [math.cos(angle), math.sin(angle), 0.0]
    drifted = [math.cos(2 * angle), math.sin(2 * angle), 0.0]
    keys_before = list(cache.client.scan_iter(match=cache.entry_prefix + "*"))
    for _ in range(3):
        hit = cache.lookup(_scope(), "nearby question", nearby)
        assert hit is not None and hit.query_id == "source"
    assert sum(a * b for a, b in zip(nearby, drifted)) > cache.threshold
    assert cache.lookup(_scope(), "drifted question", drifted) is None
    assert cache.count() == 1
    assert list(cache.client.scan_iter(match=cache.entry_prefix + "*")) == keys_before
    assert cache.client.hget(keys_before[0], "query_id") == b"source"


@pytest.mark.parametrize("mode", ["exact", "semantic"])
def test_redis_entries_and_retention_state_expire_after_ttl(
    redis_cache_factory: Callable[..., RedisResultCache], mode: str,
) -> None:
    cache = redis_cache_factory(mode=mode, ttl_seconds=1)
    cache.store(_scope(), "question", "source", [1.0, 0.0, 0.0], _payload())
    assert cache.count() == 1
    assert cache.lookup(_scope(), "question", [1.0, 0.0, 0.0]) is not None
    time.sleep(1.1)
    assert cache.lookup(_scope(), "question", [1.0, 0.0, 0.0]) is None
    assert cache.count() == 0
    assert list(cache.client.scan_iter(match=cache.entry_prefix + "*")) == []


@pytest.mark.parametrize("mode", ["exact", "semantic"])
def test_redis_retention_is_bounded_and_hits_do_not_refresh_fifo_order(
    redis_cache_factory: Callable[..., RedisResultCache], mode: str,
) -> None:
    cache = redis_cache_factory(mode=mode, max_entries=2)
    cache.store(_scope(), "first", "first", [1.0, 0.0, 0.0], _payload())
    cache.store(_scope(), "second", "second", [0.0, 1.0, 0.0], _payload())
    assert cache.lookup(_scope(), "first", [1.0, 0.0, 0.0]) is not None
    cache.store(_scope(), "third", "third", [0.0, 0.0, 1.0], _payload())
    assert cache.count() == 2
    assert cache.lookup(_scope(), "first", [1.0, 0.0, 0.0]) is None
    assert cache.lookup(_scope(), "second", [0.0, 1.0, 0.0]) is not None
    assert cache.lookup(_scope(), "third", [0.0, 0.0, 1.0]) is not None
    assert len(list(cache.client.scan_iter(match=cache.entry_prefix + "*"))) == 2


def test_redis_cleanup_only_removes_the_cache_own_namespace(
    redis_cache_factory: Callable[..., RedisResultCache],
) -> None:
    cache = redis_cache_factory(mode="semantic")
    neighbor = redis_cache_factory(mode="exact")
    cache.store(_scope(), "question", "source", [1.0, 0.0, 0.0], _payload())
    neighbor.store(_scope(), "question", "neighbor", [1.0, 0.0, 0.0], _payload())
    cache.close()
    assert list(cache.client.scan_iter(match=cache.prefix + "*")) == []
    assert cache.index_name.encode() not in cache.client.execute_command("FT._LIST")
    hit = neighbor.lookup(_scope(), "question", [1.0, 0.0, 0.0])
    assert hit is not None and hit.query_id == "neighbor"
