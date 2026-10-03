"""Acceptance and completion share one durable decision even across executors."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from agent.state.steering import (
    MAX_STEERING_ITEMS,
    MAX_STEERING_TEXT_CHARS,
    InMemorySteeringStore,
    SQLiteSteeringStore,
    Steering,
    SteeringClosedError,
    SteeringNotFoundError,
    SteeringOwnershipError,
    get_steering,
    use_steering,
)


@pytest.fixture(params=["memory", "sqlite"])
def store(request, tmp_path):
    value = (InMemorySteeringStore() if request.param == "memory"
             else SQLiteSteeringStore(str(tmp_path / "steering.sqlite")))
    yield value
    value.close()


def test_queue_preserves_order_and_duplicate_submission_identity(store):
    store.register("request", "owner")
    first = store.enqueue("request", "first", "Keep the original requirement.", "owner")
    second = store.enqueue("request", "second", "Also add a table.", "owner")
    assert store.enqueue("request", "first", first["text"], "owner") == first
    with pytest.raises(ValueError, match="different"):
        store.enqueue("request", "first", "Changed text.", "owner")
    assert [item["sequence"] for item in store.pending("request", 0)] == [1, 2]
    first["text"] = "Mutating a receipt must not mutate durable state."
    assert store.pending("request", 1) == [second]
    assert store.pending("request", 0)[0]["text"] == "Keep the original requirement."


def test_submitted_additions_replay_from_an_older_checkpoint_cursor(store):
    store.register("request")
    store.enqueue("request", "first", "Use metric units.")
    store.enqueue("request", "second", "Keep it short.")
    store.mark_submitted("request", 2)
    store.mark_submitted("request", 1)
    snapshot = store.snapshot("request")
    assert snapshot["instruction_version"] == 2
    assert [item["status"] for item in store.pending("request", 0)] == ["submitted", "submitted"]
    assert [item["sequence"] for item in store.pending("request", 1)] == [2]
    assert store.pending("request", 2) == []


def test_finish_rechecks_queue_and_register_never_reopens_terminal_run(store):
    store.register("request")
    store.enqueue("request", "first", "Reconsider the conclusion.")
    assert not store.try_finish("request", 0)
    store.mark_submitted("request", 1)
    assert store.try_finish("request", 1)
    store.register("request")
    with pytest.raises(SteeringClosedError):
        store.enqueue("request", "second", "Too late.")
    receipt = store.enqueue("request", "first", "Reconsider the conclusion.")
    assert receipt["sequence"] == 1
    assert receipt["status"] == "submitted"
    assert store.snapshot("request")["status"] == "finished"


def test_budget_stop_exposes_accepted_but_unsubmitted_additions(store):
    store.register("request")
    store.enqueue("request", "seen", "Already sent.")
    store.mark_submitted("request", 1)
    store.enqueue("request", "unseen", "No budget to send this.")
    store.close("request", "max_tokens")
    store.mark_submitted("request", 2)
    store.close("request", "different reason")
    snapshot = store.snapshot("request")
    assert snapshot["status"] == "closed"
    assert snapshot["reason"] == "max_tokens"
    assert snapshot["instruction_version"] == 1
    assert [item["status"] for item in snapshot["items"]] == ["submitted", "unprocessed"]
    assert snapshot["items"][1]["reason"] == "max_tokens"
    assert not store.try_finish("request", 2)


def test_queue_checks_owner_even_for_anonymous_and_duplicate_requests(store):
    store.register("request", "owner")
    store.enqueue("request", "first", "Private addition.", "owner")
    for intruder in (None, "other"):
        with pytest.raises(SteeringOwnershipError):
            store.register("request", intruder)
        with pytest.raises(SteeringOwnershipError):
            store.snapshot("request", intruder)
        with pytest.raises(SteeringOwnershipError):
            store.enqueue("request", "first", "Private addition.", intruder)
    with pytest.raises(SteeringNotFoundError):
        store.enqueue("unknown", "first", "Never accepted.")


def test_queue_bounds_text_and_count_without_losing_duplicate_receipts(store):
    store.register("request")
    for text in ("", " ", "x" * (MAX_STEERING_TEXT_CHARS + 1)):
        with pytest.raises(ValueError):
            store.enqueue("request", "invalid", text)
    for index in range(MAX_STEERING_ITEMS):
        store.enqueue("request", str(index), "Addition")
    with pytest.raises(ValueError, match="at most"):
        store.enqueue("request", "overflow", "Addition")
    assert store.enqueue("request", "0", "Addition")["sequence"] == 1


def test_concurrent_duplicate_submissions_have_one_sequence(store):
    store.register("request")
    with ThreadPoolExecutor(max_workers=8) as pool:
        receipts = list(pool.map(
            lambda _: store.enqueue("request", "same", "One logical request."), range(32),
        ))
    assert all(item == receipts[0] for item in receipts)
    assert len(store.pending("request", 0)) == 1


def test_acceptance_and_final_commit_cannot_both_win(store):
    for index in range(20):
        request_run_id = str(index)
        store.register(request_run_id)
        barrier = threading.Barrier(2)

        def accept():
            barrier.wait(timeout=2)
            try:
                store.enqueue(request_run_id, "addition", "Must not disappear.")
                return True
            except SteeringClosedError:
                return False

        def finish():
            barrier.wait(timeout=2)
            return store.try_finish(request_run_id, 0)

        with ThreadPoolExecutor(max_workers=2) as pool:
            accepted = pool.submit(accept)
            finished = pool.submit(finish)
            assert accepted.result(timeout=3) != finished.result(timeout=3)


def test_sqlite_connections_serialize_acceptance_against_final_commit(tmp_path):
    path = str(tmp_path / "steering.sqlite")
    first = SQLiteSteeringStore(path)
    second = SQLiteSteeringStore(path)
    try:
        for index in range(20):
            request_run_id = str(index)
            first.register(request_run_id)
            barrier = threading.Barrier(2)

            def accept():
                barrier.wait(timeout=2)
                try:
                    first.enqueue(request_run_id, "addition", "Must not disappear.")
                    return True
                except SteeringClosedError:
                    return False

            def finish():
                barrier.wait(timeout=2)
                return second.try_finish(request_run_id, 0)

            with ThreadPoolExecutor(max_workers=2) as pool:
                accepted = pool.submit(accept)
                finished = pool.submit(finish)
                assert accepted.result(timeout=3) != finished.result(timeout=3)
    finally:
        first.close()
        second.close()


def test_sqlite_reopen_preserves_queue_owner_versions_and_closed_outcomes(tmp_path):
    path = str(tmp_path / "nested" / "steering.sqlite")
    store = SQLiteSteeringStore(path)
    store.register("request", "owner")
    store.enqueue("request", "first", "Seen addition.", "owner")
    store.mark_submitted("request", 1)
    store.enqueue("request", "second", "Still queued.", "owner")
    store.close()
    reopened = SQLiteSteeringStore(path)
    try:
        assert reopened.snapshot("request", "owner")["instruction_version"] == 1
        assert [item["status"] for item in reopened.pending("request", 0)] == ["submitted", "queued"]
        assert not reopened.try_finish("request", 1)
        reopened.close("request", "max_steps")
    finally:
        reopened.close()
    last = SQLiteSteeringStore(path)
    try:
        assert last.snapshot("request", "owner")["items"][1]["status"] == "unprocessed"
        with pytest.raises(SteeringClosedError):
            last.enqueue("request", "third", "Ended.", "owner")
    finally:
        last.close()


def test_steering_binding_restores_parent_without_owning_a_second_cursor(store):
    binding = Steering(store, "request")
    assert get_steering() is None
    with use_steering(binding):
        assert get_steering() is binding
        with use_steering(None):
            assert get_steering() is None
        assert get_steering() is binding
    assert get_steering() is None
