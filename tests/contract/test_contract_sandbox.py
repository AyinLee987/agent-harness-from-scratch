"""What every ``SandboxStore`` backend must guarantee.

Capacity is global across users and sessions, and is reserved before the
remote provider is contacted, so concurrent reservations must never oversell
it. Every mutation is fenced by the record's ``lease_id``: a holder of an
older lease cannot change a sandbox that has since been re-reserved. Only
``remove`` (confirmed remote deletion) frees capacity; stopping does not.
"""

from __future__ import annotations

import time

import pytest

from agent.errors import RecoverableToolError
from agent.sandbox.store import SandboxRecord, SandboxState
from contract_support import race

LEASE = 600.0


def test_a_new_reservation_is_creating_and_scoped_to_its_session(open_sandbox):
    store = open_sandbox()
    before = time.time()
    record = store.reserve("alice", capacity=5, duration=LEASE)
    assert record.state is SandboxState.CREATING
    assert before + LEASE <= record.expires_at <= time.time() + LEASE
    assert store.get("alice") == record
    assert store.get("alice", session_id="other") is None
    assert store.get("bob") is None


def test_a_busy_sandbox_cannot_be_reserved_again(open_sandbox):
    store = open_sandbox()
    record = store.reserve("alice", capacity=5, duration=LEASE)
    with pytest.raises(RecoverableToolError):
        store.reserve("alice", capacity=5, duration=LEASE)
    store.attach(record, {"host": "h1"})
    with pytest.raises(RecoverableToolError):
        store.reserve("alice", capacity=5, duration=LEASE)


def test_capacity_counts_every_user_and_session(open_sandbox):
    store = open_sandbox()
    first = store.reserve("alice", capacity=2, duration=LEASE)
    store.reserve("alice", capacity=2, duration=LEASE, session_id="second")
    with pytest.raises(RecoverableToolError):
        store.reserve("bob", capacity=2, duration=LEASE)
    assert store.remove(first) is True
    assert store.reserve("bob", capacity=2, duration=LEASE).state is SandboxState.CREATING


def test_an_idle_sandbox_is_reused_under_a_new_lease(open_sandbox):
    store = open_sandbox()
    record = store.reserve("alice", capacity=1, duration=LEASE)
    assert store.attach(record, {"host": "h1"}) is True
    assert store.get("alice").state is SandboxState.RUNNING
    assert store.idle(record, duration=LEASE) is True
    # Reusing an idle sandbox needs no new capacity, even when full.
    reused = store.reserve("alice", capacity=1, duration=LEASE)
    assert reused.sandbox_id == record.sandbox_id
    assert reused.lease_id != record.lease_id
    assert (reused.state, reused.remote) == (SandboxState.RUNNING, {"host": "h1"})


def test_an_old_lease_cannot_change_a_re_reserved_sandbox(open_sandbox):
    store = open_sandbox()
    stale = store.reserve("alice", capacity=5, duration=LEASE)
    store.idle(stale, duration=LEASE)
    current = store.reserve("alice", capacity=5, duration=LEASE)
    assert store.attach(stale, {"host": "stale"}) is False
    assert store.idle(stale, duration=LEASE) is False
    assert store.stop(stale) is False
    assert store.remove(stale) is False
    assert store.get("alice") == current


def test_stopping_holds_capacity_until_removal(open_sandbox):
    store = open_sandbox()
    record = store.reserve("alice", capacity=1, duration=LEASE)
    assert store.stop(record) is True
    assert store.get("alice").state is SandboxState.STOPPING
    assert store.idle(record, duration=LEASE) is False
    assert store.attach(record, {"host": "late"}) is True  # records what exists remotely
    assert store.get("alice").state is SandboxState.STOPPING
    with pytest.raises(RecoverableToolError):
        store.reserve("alice", capacity=1, duration=LEASE)
    with pytest.raises(RecoverableToolError):
        store.reserve("bob", capacity=1, duration=LEASE)
    assert store.remove(record) is True
    assert store.get("alice") is None


def test_expired_lists_stopping_and_lapsed_leases(open_sandbox):
    store = open_sandbox()
    store.reserve("active", capacity=5, duration=LEASE)
    store.reserve("lapsed", capacity=5, duration=0.0)
    store.stop(store.reserve("stopping", capacity=5, duration=LEASE))
    time.sleep(0.01)
    assert {item.user_id for item in store.expired()} == {"lapsed", "stopping"}


def test_returned_records_are_isolated_from_the_store(open_sandbox):
    store = open_sandbox()
    record = store.reserve("alice", capacity=5, duration=LEASE)
    store.attach(record, {"host": "h1"})
    fetched = store.get("alice")
    fetched.remote["host"] = "tampered"
    assert store.get("alice").remote == {"host": "h1"}


def test_unknown_records_are_not_changed(open_sandbox):
    store = open_sandbox()
    ghost = SandboxRecord("sb", "nobody", "lease", SandboxState.RUNNING, time.time() + LEASE)
    assert store.attach(ghost, {}) is False
    assert store.stop(ghost) is False
    assert store.remove(ghost) is False


def test_concurrent_reservations_never_oversell_capacity(open_sandbox):
    handles = [open_sandbox() for _ in range(12)]
    results = race(12, lambda i: handles[i].reserve(f"user-{i}", capacity=4, duration=LEASE))
    granted = [r for r in results if isinstance(r, SandboxRecord)]
    assert len(granted) == 4
    assert all(isinstance(r, RecoverableToolError) for r in results if not isinstance(r, SandboxRecord))


def test_concurrent_reservations_of_one_session_grant_one_lease(open_sandbox):
    handles = [open_sandbox() for _ in range(8)]
    results = race(8, lambda i: handles[i].reserve("alice", capacity=10, duration=LEASE))
    granted = [r for r in results if isinstance(r, SandboxRecord)]
    assert len(granted) == 1
    assert handles[0].get("alice").lease_id == granted[0].lease_id
