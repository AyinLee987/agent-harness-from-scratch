"""Keep exact vector scoring in native C++ while Python owns record metadata.

The index is an in-memory accelerator, rebuilt from the authoritative RAG
repository and embedding cache at startup. Normalized IndexFlatIP preserves
cosine search without an approximate index's recall tradeoff. The optional
faiss-cpu dependency is loaded only when this backend is selected.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..execution_control import check_execution_control, execution_lock
from .chroma_store import VectorStoreConfigurationError
from .store import BaseVectorStore


@dataclass
class _VectorRecord:
    text: str
    metadata: Dict[str, Any]
    created_at: str
    order: int


class FaissVectorStore(BaseVectorStore):
    """Exact cosine search with native filtering and insertion-stable ties.

    Searches and mutations share a lock because Faiss does not support
    simultaneous reads and writes. Cancellation is checked around each native
    call; a single running C++ search cannot be forcibly interrupted here.
    Deletion compacts the flat index and therefore has linear cost.
    """

    def __init__(self) -> None:
        try:
            import faiss
        except (ImportError, OSError) as exc:
            raise VectorStoreConfigurationError(
                "FaissVectorStore requires a working faiss-cpu installation "
                "(python -m pip install -r requirements-vectors.txt)."
            ) from exc
        self._faiss = faiss
        self._index: Any = None
        self._records: Dict[str, _VectorRecord] = {}
        self._record_ids: List[str] = []
        self._positions: Dict[str, int] = {}
        self._next_order = 0
        self._lock = threading.RLock()

    def add(
        self,
        text: str,
        embedding: List[float],
        metadata: Optional[Dict[str, Any]] = None,
        record_id: Optional[str] = None,
    ) -> str:
        vector = _normalized_vector(embedding)
        record_id = record_id or uuid.uuid4().hex[:12]
        with execution_lock(self._lock):
            self._validate_dimension(vector)
            if self._index is None:
                self._index = self._faiss.IndexFlatIP(vector.shape[1])
            previous = self._records.get(record_id)
            record = _VectorRecord(
                text, dict(metadata or {}), datetime.now(timezone.utc).isoformat(),
                previous.order if previous else self._next_order,
            )
            if previous:
                self._remove_vector(record_id)
            self._index.add(vector)
            self._positions[record_id] = len(self._record_ids)
            self._record_ids.append(record_id)
            self._records[record_id] = record
            if previous is None:
                self._next_order += 1
        return record_id

    def search(
        self, query_embedding: List[float], k: int = 3
    ) -> List[Tuple[str, str, float]]:
        return self._search(query_embedding, None, k)

    def search_filtered(
        self, query_embedding: List[float], record_ids: Sequence[str], k: int = 3
    ) -> List[Tuple[str, str, float]]:
        return self._search(query_embedding, record_ids, k)

    def _search(
        self, query_embedding: List[float], record_ids: Optional[Sequence[str]], k: int
    ) -> List[Tuple[str, str, float]]:
        check_execution_control()
        if k <= 0:
            return []
        with execution_lock(self._lock):
            if not self._records:
                return []
            query = _normalized_vector(query_embedding)
            self._validate_dimension(query)
            params = None
            total = len(self._records)
            if record_ids is not None:
                positions = np.asarray([
                    self._positions[record_id] for record_id in dict.fromkeys(record_ids)
                    if record_id in self._positions
                ], dtype=np.int64)
                total = len(positions)
                if not total:
                    return []
                # IndexFlat has a native subset fast path for IDSelectorArray.
                selector = self._faiss.IDSelectorArray(positions)
                params = self._faiss.SearchParameters(sel=selector)
            count = min(k, total)
            check_execution_control()
            scores, labels = self._index.search(query, min(count + 1, total), params=params)
            check_execution_control()
            scores, labels = scores[0], labels[0]
            if len(scores) > count and scores[count - 1] == scores[count]:
                # Faiss does not guarantee which equal-score items cross top-k.
                # Expand just a tied boundary, then apply the reference order.
                threshold = float(np.nextafter(scores[count - 1], np.float32(-np.inf)))
                _limits, scores, labels = self._index.range_search(query, threshold, params=params)
                check_execution_control()
            ranked = [(self._record_ids[int(label)], float(score))
                      for label, score in zip(labels, scores) if label >= 0]
            ranked.sort(key=lambda hit: (-hit[1], self._records[hit[0]].order))
            check_execution_control()
            return [(record_id, self._records[record_id].text, score)
                    for record_id, score in ranked[:count]]

    def delete(self, record_id: str) -> bool:
        with execution_lock(self._lock):
            if record_id not in self._records:
                return False
            self._remove_vector(record_id)
            del self._records[record_id]
            return True

    def _remove_vector(self, record_id: str) -> None:
        position = self._positions[record_id]
        self._index.remove_ids(np.asarray([position], dtype=np.int64))
        self._record_ids.pop(position)
        del self._positions[record_id]
        for index in range(position, len(self._record_ids)):
            self._positions[self._record_ids[index]] = index

    def clear(self) -> None:
        with execution_lock(self._lock):
            self._index = None
            self._records.clear()
            self._record_ids.clear()
            self._positions.clear()
            self._next_order = 0

    def all(self) -> List[Dict[str, Any]]:
        with execution_lock(self._lock):
            return [{
                "id": record_id, "text": record.text,
                "metadata": dict(record.metadata), "created_at": record.created_at,
            } for record_id, record in self._records.items()]

    def __len__(self) -> int:
        with execution_lock(self._lock):
            return len(self._records)

    def _validate_dimension(self, vector: np.ndarray) -> None:
        if self._index is not None and vector.shape[1] != self._index.d:
            raise ValueError(
                f"Vector dimension {vector.shape[1]} does not match index dimension {self._index.d}."
            )


def _normalized_vector(embedding: Sequence[float]) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        vector = np.asarray(embedding, dtype=np.float32)
    if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
        raise ValueError("Embeddings must be nonempty one-dimensional finite float32 vectors.")
    # Float64 normalization avoids overflow for finite, large float32 inputs.
    vector = vector.astype(np.float64)
    norm = float(np.linalg.norm(vector))
    if norm:
        vector /= norm
    return np.ascontiguousarray(vector, dtype=np.float32).reshape(1, -1)
