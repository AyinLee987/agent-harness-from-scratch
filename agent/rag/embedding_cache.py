"""Persistent document embeddings without changing query-time retrieval.

Corpus rebuilds are derived work, but paying an external embedding endpoint
for every unchanged chunk on every process start is avoidable.  This adapter
caches document vectors by a caller-owned provider namespace and content hash;
query embeddings still go directly to the wrapped provider so live retrieval
semantics stay unchanged.
"""

from __future__ import annotations

import hashlib
import logging
import math
import sqlite3
import struct
import threading
from numbers import Real
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

from agent.memory.embeddings import EmbeddingProvider
from agent.memory.errors import MemoryConfigurationError
from agent.observability import get_logger, log_event


logger = get_logger(__name__)

_READ_BATCH_SIZE = 500


class CachedEmbeddingProvider:
    """Cache document vectors while delegating query vectors to a provider.

    ``namespace`` must identify every setting that changes vector identity,
    such as the endpoint, model, and requested dimension, but must not contain
    credentials.  Rows also record ``model_id`` and dimension so accidentally
    reusing a namespace cannot silently mix incompatible embeddings.
    """

    def __init__(
        self,
        provider: EmbeddingProvider,
        db_path: Union[str, Path],
        *,
        namespace: str,
        batch_size: int = 20,
    ) -> None:
        if not isinstance(namespace, str) or not namespace.strip():
            raise ValueError("namespace must be a non-empty string.")
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size < 1
        ):
            raise ValueError("batch_size must be a positive integer.")
        if str(db_path) == ":memory:":
            resolved_path = ":memory:"
        else:
            path = Path(db_path).expanduser().resolve()
            path.parent.mkdir(parents=True, exist_ok=True)
            resolved_path = str(path)

        self.provider = provider
        self.db_path = resolved_path
        self.namespace = namespace
        self.batch_size = batch_size
        self._dimension: Optional[int] = None
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(
            self.db_path, check_same_thread=False
        )
        self._connection.row_factory = sqlite3.Row
        with self._lock, self._connection:
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS rag_embedding_cache (
                    namespace TEXT NOT NULL,
                    text_sha256 TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    dimension INTEGER NOT NULL,
                    embedding BLOB NOT NULL,
                    PRIMARY KEY(namespace, text_sha256)
                )
                """
            )

    @property
    def model_id(self) -> str:
        return self.provider.model_id

    @property
    def dimension(self) -> int:
        with self._lock:
            expected = self._base_dimension()
            expected = self._merge_dimension(
                expected, self._namespace_dimension(), source="cached namespace"
            )
            if expected is None:
                raise MemoryConfigurationError(
                    "Embedding dimension is unknown until the first embedding call."
                )
            self._dimension = expected
            return expected

    def embed_query(self, text: str) -> List[float]:
        with self._lock:
            expected = self._base_dimension()
            expected = self._merge_dimension(
                expected, self._namespace_dimension(), source="cached namespace"
            )
            raw_vector = self.provider.embed_query(text)
            expected = self._merge_dimension(
                expected, self._provider_dimension(), source="wrapped provider"
            )
            vector, expected = self._validate_vector(
                raw_vector, expected, source="query embedding"
            )
            self._dimension = expected
            return vector

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        values = list(texts)
        if not values:
            return []

        keys: List[str] = []
        unique: Dict[str, str] = {}
        for text in values:
            if not isinstance(text, str):
                raise ValueError("Embedding inputs must be strings.")
            text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            previous = unique.get(text_hash)
            if previous is not None and previous != text:
                raise MemoryConfigurationError(
                    "Distinct embedding inputs produced the same SHA-256 cache key."
                )
            unique.setdefault(text_hash, text)
            keys.append(text_hash)

        with self._lock:
            base_dimension = self._base_dimension()
            expected = self._merge_dimension(
                base_dimension,
                self._namespace_dimension(),
                source="cached namespace",
            )
            cached, discarded = self._load_cached(list(unique), expected)
            if discarded:
                # A malformed row must not establish the expected dimension.
                # Re-read after deletion so an otherwise-empty namespace can
                # learn the correct dimension from the replacement request.
                expected = self._merge_dimension(
                    base_dimension,
                    self._namespace_dimension(),
                    source="cached namespace",
                )

            missing = [text_hash for text_hash in unique if text_hash not in cached]
            for start in range(0, len(missing), self.batch_size):
                batch_keys = missing[start : start + self.batch_size]
                batch_texts = [unique[text_hash] for text_hash in batch_keys]
                raw_vectors = list(self.provider.embed_documents(batch_texts))
                if len(raw_vectors) != len(batch_texts):
                    raise MemoryConfigurationError(
                        "Embedding provider returned "
                        f"{len(raw_vectors)} vectors for {len(batch_texts)} texts."
                    )
                expected = self._merge_dimension(
                    expected,
                    self._provider_dimension(),
                    source="wrapped provider",
                )
                vectors: List[List[float]] = []
                for raw_vector in raw_vectors:
                    vector, expected = self._validate_vector(
                        raw_vector, expected, source="document embedding"
                    )
                    vectors.append(vector)
                self._store_batch(batch_keys, vectors, expected)
                cached.update(zip(batch_keys, vectors))

            if expected is not None:
                self._dimension = expected
            return [list(cached[text_hash]) for text_hash in keys]

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def _base_dimension(self) -> Optional[int]:
        return self._merge_dimension(
            self._dimension,
            self._provider_dimension(),
            source="wrapped provider",
        )

    def _provider_dimension(self) -> Optional[int]:
        try:
            dimension = self.provider.dimension
        except MemoryConfigurationError:
            return None
        if (
            isinstance(dimension, bool)
            or not isinstance(dimension, int)
            or dimension < 1
        ):
            raise MemoryConfigurationError(
                "Embedding provider dimension must be a positive integer."
            )
        return dimension

    def _namespace_dimension(self) -> Optional[int]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT model_id, dimension FROM rag_embedding_cache "
                "WHERE namespace=? GROUP BY model_id, dimension LIMIT 2",
                (self.namespace,),
            ).fetchall()
        if not rows:
            return None
        if len(rows) != 1:
            raise MemoryConfigurationError(
                f"Embedding cache namespace {self.namespace!r} contains mixed models "
                "or dimensions."
            )
        row = rows[0]
        if row["model_id"] != self.model_id:
            raise MemoryConfigurationError(
                f"Embedding cache namespace {self.namespace!r} belongs to model "
                f"{row['model_id']!r}, not {self.model_id!r}."
            )
        dimension = row["dimension"]
        if (
            isinstance(dimension, bool)
            or not isinstance(dimension, int)
            or dimension < 1
        ):
            raise MemoryConfigurationError(
                f"Embedding cache namespace {self.namespace!r} has an invalid dimension."
            )
        return dimension

    def _load_cached(
        self, text_hashes: Sequence[str], expected: Optional[int]
    ) -> Tuple[Dict[str, List[float]], bool]:
        rows: Dict[str, sqlite3.Row] = {}
        for start in range(0, len(text_hashes), _READ_BATCH_SIZE):
            batch = text_hashes[start : start + _READ_BATCH_SIZE]
            placeholders = ",".join("?" for _ in batch)
            with self._lock:
                found = self._connection.execute(
                    "SELECT text_sha256, model_id, dimension, embedding "
                    "FROM rag_embedding_cache WHERE namespace=? "
                    f"AND text_sha256 IN ({placeholders})",
                    (self.namespace, *batch),
                ).fetchall()
            rows.update({row["text_sha256"]: row for row in found})

        cached: Dict[str, List[float]] = {}
        corrupt: List[str] = []
        for text_hash in text_hashes:
            row = rows.get(text_hash)
            if row is None:
                continue
            try:
                if row["model_id"] != self.model_id:
                    raise MemoryConfigurationError("Cached model id does not match.")
                if row["dimension"] != expected:
                    raise MemoryConfigurationError("Cached dimension does not match.")
                cached[text_hash] = self._decode_vector(
                    row["embedding"], row["dimension"]
                )
            except (MemoryConfigurationError, TypeError, ValueError, struct.error):
                corrupt.append(text_hash)

        if corrupt:
            placeholders = ",".join("?" for _ in corrupt)
            with self._lock, self._connection:
                self._connection.execute(
                    "DELETE FROM rag_embedding_cache WHERE namespace=? "
                    f"AND text_sha256 IN ({placeholders})",
                    (self.namespace, *corrupt),
                )
            log_event(
                logger,
                logging.WARNING,
                "rag.embedding_cache.entries_discarded",
                namespace=self.namespace,
                entry_count=len(corrupt),
            )
        return cached, bool(corrupt)

    def _store_batch(
        self,
        text_hashes: Sequence[str],
        vectors: Sequence[List[float]],
        dimension: Optional[int],
    ) -> None:
        if dimension is None:
            raise MemoryConfigurationError(
                "Cannot cache embeddings with an unknown dimension."
            )
        rows = [
            (
                self.namespace,
                text_hash,
                self.model_id,
                dimension,
                self._encode_vector(vector),
            )
            for text_hash, vector in zip(text_hashes, vectors)
        ]
        with self._lock, self._connection:
            self._connection.executemany(
                "INSERT OR REPLACE INTO rag_embedding_cache "
                "(namespace, text_sha256, model_id, dimension, embedding) "
                "VALUES (?, ?, ?, ?, ?)",
                rows,
            )

    @staticmethod
    def _merge_dimension(
        current: Optional[int], candidate: Optional[int], *, source: str
    ) -> Optional[int]:
        if candidate is None:
            return current
        if current is not None and candidate != current:
            raise MemoryConfigurationError(
                f"Embedding dimension changed from {current} to {candidate} "
                f"in {source}."
            )
        return candidate

    @classmethod
    def _validate_vector(
        cls,
        raw_vector: Sequence[float],
        expected: Optional[int],
        *,
        source: str,
    ) -> Tuple[List[float], int]:
        try:
            values = list(raw_vector)
        except TypeError as exc:
            raise MemoryConfigurationError(
                f"The {source} is not a numeric vector."
            ) from exc
        if not values:
            raise MemoryConfigurationError(f"The {source} is empty.")
        vector: List[float] = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, Real):
                raise MemoryConfigurationError(
                    f"The {source} contains a non-numeric value."
                )
            number = float(value)
            if not math.isfinite(number):
                raise MemoryConfigurationError(
                    f"The {source} contains a non-finite value."
                )
            vector.append(number)
        dimension = len(vector)
        if expected is not None and dimension != expected:
            raise MemoryConfigurationError(
                f"Embedding dimension changed from {expected} to {dimension} "
                f"in {source}."
            )
        return vector, dimension

    @staticmethod
    def _encode_vector(vector: Sequence[float]) -> bytes:
        return struct.pack(f"<{len(vector)}d", *vector)

    @staticmethod
    def _decode_vector(payload: bytes, dimension: int) -> List[float]:
        if not isinstance(payload, bytes) or len(payload) != dimension * 8:
            raise MemoryConfigurationError("Cached embedding payload is malformed.")
        vector = list(struct.unpack(f"<{dimension}d", payload))
        if not all(math.isfinite(value) for value in vector):
            raise MemoryConfigurationError(
                "Cached embedding payload contains a non-finite value."
            )
        return vector
