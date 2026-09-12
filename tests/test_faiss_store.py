"""The native scorer must preserve exact retrieval and safe index mutations."""

from __future__ import annotations

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec

import numpy as np
import pytest

from agent.execution_control import ExecutionCancelled, ExecutionControl, use_execution_control
from agent.state.chroma_store import VectorStoreConfigurationError
from agent.state.faiss_store import FaissVectorStore
from agent.state.store import NumPyVectorStore


@pytest.fixture
def store():
    if find_spec("faiss") is None:
        pytest.skip("faiss-cpu not installed")
    return FaissVectorStore()


def test_missing_native_dependency_has_an_actionable_setup_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "faiss", None)
    with pytest.raises(VectorStoreConfigurationError, match="requirements-vectors.txt"):
        FaissVectorStore()


def test_native_exact_scores_and_rankings_match_numpy_reference(store):
    generator = np.random.default_rng(571)
    vectors = generator.normal(size=(137, 17)).astype(np.float32)
    reference = NumPyVectorStore()
    for index, vector in enumerate(vectors):
        for backend in (reference, store):
            backend.add(str(index), vector.tolist(), record_id=f"row-{index}")
    allowed = [f"row-{index}" for index in range(0, len(vectors), 3)]
    for query in generator.normal(size=(7, 17)):
        for k in (1, 9, 200):
            expected = reference.search(query.tolist(), k=k)
            actual = store.search(query.tolist(), k=k)
            assert [hit[0] for hit in actual] == [hit[0] for hit in expected]
            assert [hit[2] for hit in actual] == pytest.approx([hit[2] for hit in expected], abs=1e-6)
            expected = reference.search_filtered(query.tolist(), allowed, k=k)
            actual = store.search_filtered(query.tolist(), allowed, k=k)
            assert [hit[0] for hit in actual] == [hit[0] for hit in expected]
            assert [hit[2] for hit in actual] == pytest.approx([hit[2] for hit in expected], abs=1e-6)


def test_ties_at_top_k_boundary_keep_insertion_order_after_upsert_and_delete(store):
    for record_id in ("first", "deleted", "second", "third", "fourth"):
        store.add(record_id, [1.0, 0.0], record_id=record_id)
    store.add("updated first", [2.0, 0.0], record_id="first")
    store.delete("deleted")
    assert [hit[0] for hit in store.search([1.0, 0.0], k=2)] == ["first", "second"]
    assert [hit[0] for hit in store.search_filtered(
        [1.0, 0.0], ["fourth", "third", "second"], k=2,
    )] == ["second", "third"]
    assert store.search([1.0, 0.0], k=1)[0][1] == "updated first"


def test_zero_vectors_have_zero_cosine_and_stable_ties(store):
    store.add("zero", [0.0, 0.0], record_id="zero")
    store.add("orthogonal", [0.0, 2.0], record_id="orthogonal")
    store.add("negative", [-1.0, 0.0], record_id="negative")
    assert store.search([1.0, 0.0], k=2) == [
        ("zero", "zero", 0.0), ("orthogonal", "orthogonal", 0.0),
    ]
    assert store.search([0.0, 0.0], k=1) == [("zero", "zero", 0.0)]


def test_dimension_mismatch_does_not_replace_an_existing_record(store):
    store.add("original", [1.0, 0.0], record_id="one")
    with pytest.raises(ValueError, match="dimension"):
        store.add("wrong", [1.0], record_id="one")
    with pytest.raises(ValueError, match="dimension"):
        store.search([1.0], k=1)
    assert store.search([1.0, 0.0], k=1) == [("one", "original", 1.0)]
    store.clear()
    store.add("new dimension", [1.0], record_id="one")
    assert store.search([1.0], k=1)[0][1] == "new dimension"


@pytest.mark.parametrize("invalid", [[], [[1.0, 2.0]], [float("nan")], [float("inf")], [1e100]])
def test_invalid_vectors_are_rejected_before_index_mutation(store, invalid):
    with pytest.raises(ValueError, match="finite float32"):
        store.add("invalid", invalid)
    assert len(store) == 0


def test_large_finite_float32_vectors_normalize_without_overflow(store):
    store.add("large", [3e38, 3e38], record_id="large")
    assert store.search([3e38, 3e38], k=1)[0][2] == pytest.approx(1.0, abs=1e-6)


def test_filtered_search_uses_native_selection_instead_of_full_search(store, monkeypatch):
    store.add("excluded", [1.0, 0.0], record_id="excluded")
    store.add("allowed", [0.0, 1.0], record_id="allowed")

    def forbidden_full_search(*args, **kwargs):
        raise AssertionError("Filtered search must not materialize every score.")

    monkeypatch.setattr(store, "search", forbidden_full_search)
    assert store.search_filtered([1.0, 0.0], ["allowed"], k=1) == [("allowed", "allowed", 0.0)]


def test_index_compaction_keeps_ids_aligned_after_multiple_mutations(store):
    store.add("x", [1.0, 0.0, 0.0], record_id="x")
    store.add("y", [0.0, 1.0, 0.0], record_id="y")
    store.add("z", [0.0, 0.0, 1.0], record_id="z")
    store.delete("x")
    store.add("updated y", [0.0, 0.0, 1.0], record_id="y")
    store.delete("z")
    assert store.search_filtered([0.0, 0.0, 1.0], ["x", "y", "z"], k=3) == [("y", "updated y", 1.0)]


def test_waiting_for_index_lock_remains_cancellable(store):
    store.add("one", [1.0], record_id="one")
    started = threading.Event()
    cancel = threading.Event()

    def search():
        with use_execution_control(ExecutionControl(time.monotonic() + 5, cancel)):
            started.set()
            return store.search([1.0])

    with ThreadPoolExecutor(max_workers=1) as executor:
        with store._lock:
            future = executor.submit(search)
            assert started.wait(timeout=1)
            cancel.set()
            with pytest.raises(ExecutionCancelled):
                future.result(timeout=1)


def test_parallel_add_search_and_delete_keep_index_consistent(store):
    def update(index):
        record_id = str(index)
        store.add(record_id, [float(index + 1), 1.0], record_id=record_id)
        assert store.search_filtered([1.0, 1.0], [record_id], k=1)[0][0] == record_id
        if index % 2:
            store.delete(record_id)

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(update, range(40)))
    expected = {str(index) for index in range(0, 40, 2)}
    assert {hit[0] for hit in store.search([1.0, 1.0], k=100)} == expected
    assert len(store) == len(expected)
