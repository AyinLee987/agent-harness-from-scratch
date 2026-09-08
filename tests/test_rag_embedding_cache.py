from __future__ import annotations

import hashlib
import sqlite3
import struct

import pytest

from agent.memory.errors import MemoryConfigurationError
from agent.rag.embedding_cache import CachedEmbeddingProvider


def _vector(text: str) -> list[float]:
    return [float(len(text)), float(sum(text.encode("utf-8")) % 997)]


class RecordingEmbeddingProvider:
    def __init__(
        self,
        model_id: str = "test:embedding-v1",
        *,
        fail_on_call: int | None = None,
    ) -> None:
        self._model_id = model_id
        self.fail_on_call = fail_on_call
        self.document_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimension(self) -> int:
        return 2

    def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        return _vector(text)

    def embed_documents(self, texts) -> list[list[float]]:
        values = list(texts)
        self.document_calls.append(values)
        if self.fail_on_call == len(self.document_calls):
            raise RuntimeError("embedding endpoint unavailable")
        return [_vector(text) for text in values]


class StaticEmbeddingProvider:
    model_id = "test:unknown-dimension"

    def __init__(self, vectors) -> None:
        self.vectors = vectors
        self.document_calls = 0

    @property
    def dimension(self) -> int:
        raise MemoryConfigurationError("dimension unknown")

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 2.0]

    def embed_documents(self, texts):
        self.document_calls += 1
        return self.vectors


def test_warm_restart_reuses_more_than_one_thousand_document_embeddings(tmp_path):
    path = tmp_path / "embeddings.sqlite"
    texts = [f"document chunk {index}" for index in range(1001)]
    cold_provider = RecordingEmbeddingProvider()
    cold = CachedEmbeddingProvider(
        cold_provider, path, namespace="endpoint-a:model-v1", batch_size=20
    )
    expected = cold.embed_documents(texts)
    cold.close()

    assert len(cold_provider.document_calls) == 51
    assert all(len(batch) <= 20 for batch in cold_provider.document_calls)

    warm_provider = RecordingEmbeddingProvider()
    warm = CachedEmbeddingProvider(
        warm_provider, path, namespace="endpoint-a:model-v1", batch_size=20
    )
    try:
        assert warm.embed_documents(texts) == expected
        assert warm_provider.document_calls == []
        assert warm.embed_query("live query") == _vector("live query")
        assert warm_provider.query_calls == ["live query"]
        assert warm.dimension == 2
    finally:
        warm.close()


def test_namespaces_isolate_different_endpoints_and_models(tmp_path):
    path = tmp_path / "embeddings.sqlite"
    provider_a = RecordingEmbeddingProvider("provider:model-a")
    provider_b = RecordingEmbeddingProvider("provider:model-b")
    cache_a = CachedEmbeddingProvider(
        provider_a, path, namespace="endpoint-a:model-a"
    )
    cache_b = CachedEmbeddingProvider(
        provider_b, path, namespace="endpoint-b:model-b"
    )
    try:
        assert cache_a.embed_documents(["same text"]) == [_vector("same text")]
        assert cache_b.embed_documents(["same text"]) == [_vector("same text")]
        assert cache_a.embed_documents(["same text"]) == [_vector("same text")]
        assert cache_b.embed_documents(["same text"]) == [_vector("same text")]
        assert provider_a.document_calls == [["same text"]]
        assert provider_b.document_calls == [["same text"]]
    finally:
        cache_a.close()
        cache_b.close()


def test_reusing_a_namespace_with_another_model_fails_before_embedding(tmp_path):
    path = tmp_path / "embeddings.sqlite"
    original = CachedEmbeddingProvider(
        RecordingEmbeddingProvider("provider:model-a"),
        path,
        namespace="shared-namespace",
    )
    original.embed_documents(["cached text"])
    original.close()

    changed_provider = RecordingEmbeddingProvider("provider:model-b")
    changed = CachedEmbeddingProvider(
        changed_provider, path, namespace="shared-namespace"
    )
    try:
        with pytest.raises(MemoryConfigurationError, match="belongs to model"):
            changed.embed_documents(["cached text"])
        assert changed_provider.document_calls == []
    finally:
        changed.close()


def test_duplicate_texts_are_embedded_once_and_restored_in_input_order():
    provider = RecordingEmbeddingProvider()
    cache = CachedEmbeddingProvider(
        provider, ":memory:", namespace="dedup", batch_size=2
    )
    texts = ["bbb", "a", "bbb", "cc", "a"]
    try:
        result = cache.embed_documents(texts)
        assert result == [_vector(text) for text in texts]
        assert provider.document_calls == [["bbb", "a"], ["cc"]]
        assert result[0] is not result[2]
        assert result[1] is not result[4]
    finally:
        cache.close()


def test_successful_batches_survive_a_later_batch_failure(tmp_path):
    path = tmp_path / "embeddings.sqlite"
    texts = ["zero", "one", "two", "three", "four"]
    failing_provider = RecordingEmbeddingProvider(fail_on_call=2)
    first = CachedEmbeddingProvider(
        failing_provider, path, namespace="partial", batch_size=2
    )
    try:
        with pytest.raises(RuntimeError, match="endpoint unavailable"):
            first.embed_documents(texts)
        assert failing_provider.document_calls == [texts[:2], texts[2:4]]
    finally:
        first.close()

    recovery_provider = RecordingEmbeddingProvider()
    recovered = CachedEmbeddingProvider(
        recovery_provider, path, namespace="partial", batch_size=2
    )
    try:
        assert recovered.embed_documents(texts) == [_vector(text) for text in texts]
        assert recovery_provider.document_calls == [texts[2:4], texts[4:]]
    finally:
        recovered.close()


@pytest.mark.parametrize(
    ("vectors", "message"),
    [
        ([[1.0, 2.0]], "1 vectors for 2 texts"),
        ([[], [1.0, 2.0]], "empty"),
        ([[1.0, "bad"], [1.0, 2.0]], "non-numeric"),
        ([[1.0, float("nan")], [1.0, 2.0]], "non-finite"),
        ([[1.0, 2.0], [1.0, 2.0, 3.0]], "dimension changed"),
    ],
    ids=["wrong-count", "empty", "non-numeric", "non-finite", "dimension"],
)
def test_malformed_provider_batches_are_rejected_without_being_cached(
    tmp_path, vectors, message
):
    path = tmp_path / "embeddings.sqlite"
    broken_provider = StaticEmbeddingProvider(vectors)
    broken = CachedEmbeddingProvider(
        broken_provider, path, namespace="validation", batch_size=2
    )
    try:
        with pytest.raises(MemoryConfigurationError, match=message):
            broken.embed_documents(["first", "second"])
    finally:
        broken.close()

    good_provider = RecordingEmbeddingProvider("test:unknown-dimension")
    recovered = CachedEmbeddingProvider(
        good_provider, path, namespace="validation", batch_size=2
    )
    try:
        assert recovered.embed_documents(["first", "second"]) == [
            _vector("first"),
            _vector("second"),
        ]
        assert good_provider.document_calls == [["first", "second"]]
    finally:
        recovered.close()


@pytest.mark.parametrize(
    "payload",
    [b"truncated", struct.pack("<2d", float("inf"), 1.0)],
    ids=["malformed", "non-finite"],
)
def test_corrupt_cache_entries_are_discarded_and_recomputed(tmp_path, payload):
    path = tmp_path / "embeddings.sqlite"
    namespace = "corruption"
    text = "replace this vector"
    populated = CachedEmbeddingProvider(
        RecordingEmbeddingProvider(), path, namespace=namespace
    )
    populated.embed_documents([text])
    populated.close()

    text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    with sqlite3.connect(path) as connection:
        connection.execute(
            "UPDATE rag_embedding_cache SET embedding=? "
            "WHERE namespace=? AND text_sha256=?",
            (payload, namespace, text_hash),
        )

    provider = RecordingEmbeddingProvider()
    repaired = CachedEmbeddingProvider(provider, path, namespace=namespace)
    try:
        assert repaired.embed_documents([text]) == [_vector(text)]
        assert provider.document_calls == [[text]]
    finally:
        repaired.close()


@pytest.mark.parametrize("batch_size", [0, -1, True, 1.5])
def test_invalid_batch_sizes_are_rejected(batch_size):
    with pytest.raises(ValueError, match="batch_size must be a positive integer"):
        CachedEmbeddingProvider(
            RecordingEmbeddingProvider(),
            ":memory:",
            namespace="validation",
            batch_size=batch_size,
        )


@pytest.mark.parametrize("namespace", ["", "   ", None])
def test_empty_namespaces_are_rejected(namespace):
    with pytest.raises(ValueError, match="namespace must be a non-empty string"):
        CachedEmbeddingProvider(
            RecordingEmbeddingProvider(), ":memory:", namespace=namespace
        )
