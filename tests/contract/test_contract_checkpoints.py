"""What every ``CheckpointStore`` backend must guarantee.

``claim`` hands out exclusive execution of a suspended run and bumps
``revision``; ``release_claim`` and ``complete_claim`` succeed only for the
current owner at the current revision. That revision is a fencing token: an
executor that was superseded must not be able to finish or release a run
another executor now holds, even from a different server process.
"""

from __future__ import annotations

import pytest

from agent.state.checkpoints import RunCheckpoint, RunStatus
from contract_support import race


def _checkpoint(run_id: str = "r1", *, created_at: float = 100.0, user_id=None,
                status: RunStatus = RunStatus.SUSPENDED) -> RunCheckpoint:
    return RunCheckpoint(run_id=run_id, task="task", checkpoint={"step": 1},
                         created_at=created_at, user_id=user_id, status=status)


# -- saving unclaimed runs ----------------------------------------------------

def test_saved_checkpoint_loads_back_unclaimed(open_checkpoints):
    store = open_checkpoints()
    item = _checkpoint(user_id="alice")
    store.save(item)
    loaded = store.load("r1")
    assert (loaded.task, loaded.checkpoint, loaded.user_id) == ("task", {"step": 1}, "alice")
    assert (loaded.claim_owner, loaded.revision, loaded.status) == (None, 0, RunStatus.SUSPENDED)
    assert loaded.updated_at == item.updated_at  # save reports the stored timestamp
    assert store.load("missing") is None


def test_resaving_keeps_identity_fields(open_checkpoints):
    store = open_checkpoints()
    store.save(_checkpoint(user_id="alice", created_at=100.0))
    replacement = _checkpoint(user_id=None, created_at=999.0)
    replacement.checkpoint = {"step": 2}
    store.save(replacement)
    loaded = store.load("r1")
    assert (loaded.checkpoint, loaded.user_id, loaded.created_at) == ({"step": 2}, "alice", 100.0)
    with pytest.raises(ValueError):
        store.save(_checkpoint(user_id="mallory"))


def test_delete_removes_only_unclaimed_runs(open_checkpoints):
    store = open_checkpoints()
    store.save(_checkpoint("free"))
    store.create_running(_checkpoint("busy"), "worker")
    assert store.delete("free") is True
    assert store.delete("free") is False
    assert store.delete("busy") is False
    assert store.load("busy") is not None


# -- creating and claiming ----------------------------------------------------

def test_create_running_inserts_a_record_already_claimed(open_checkpoints):
    store = open_checkpoints()
    created = store.create_running(_checkpoint(), "worker")
    assert (created.status, created.claim_owner, created.revision) == (RunStatus.RUNNING, "worker", 1)
    with pytest.raises(ValueError):
        store.create_running(_checkpoint(), "other")
    with pytest.raises(ValueError):
        store.create_running(_checkpoint("r2"), "")


def test_concurrent_create_running_inserts_once(open_checkpoints):
    handles = [open_checkpoints() for _ in range(8)]
    results = race(8, lambda i: handles[i].create_running(_checkpoint(), f"worker-{i}"))
    winners = [r for r in results if isinstance(r, RunCheckpoint)]
    assert len(winners) == 1
    assert all(isinstance(r, ValueError) for r in results if not isinstance(r, RunCheckpoint))
    assert handles[0].load("r1").claim_owner == winners[0].claim_owner


def test_a_claimed_run_cannot_be_overwritten_or_reclaimed(open_checkpoints):
    store = open_checkpoints()
    store.save(_checkpoint())
    assert store.claim("r1", "worker") is not None
    with pytest.raises(RuntimeError):
        store.save(_checkpoint())
    assert store.claim("r1", "other") is None


def test_only_suspended_unclaimed_runs_can_be_claimed(open_checkpoints):
    store = open_checkpoints()
    store.save(_checkpoint("interrupted", status=RunStatus.INTERRUPTED))
    store.create_running(_checkpoint("running"), "worker")
    assert store.claim("interrupted", "w") is None
    assert store.claim("running", "w") is None
    assert store.claim("missing", "w") is None
    with pytest.raises(ValueError):
        store.claim("running", "")


def test_claim_bumps_the_revision(open_checkpoints):
    store = open_checkpoints()
    store.save(_checkpoint())
    first = store.claim("r1", "a")
    assert (first.claim_owner, first.revision) == ("a", 1)
    assert store.release_claim("r1", "a", first.revision) is True
    second = store.claim("r1", "b")
    assert (second.claim_owner, second.revision) == ("b", 2)


def test_concurrent_claims_grant_exactly_one_executor(open_checkpoints):
    open_checkpoints().save(_checkpoint())
    handles = [open_checkpoints() for _ in range(10)]
    results = race(10, lambda i: handles[i].claim("r1", f"worker-{i}"))
    assert not [r for r in results if isinstance(r, BaseException)]
    winners = [r for r in results if r is not None]
    assert len(winners) == 1
    assert handles[0].load("r1").claim_owner == winners[0].claim_owner


# -- releasing and completing -------------------------------------------------

def test_release_and_complete_require_owner_and_current_revision(open_checkpoints):
    store = open_checkpoints()
    store.save(_checkpoint())
    claimed = store.claim("r1", "a")
    for owner, revision in (("b", claimed.revision), ("a", claimed.revision + 1), ("", claimed.revision)):
        assert store.release_claim("r1", owner, revision) is False
        assert store.complete_claim("r1", owner, revision) is False
    assert store.load("r1").claim_owner == "a"
    assert store.complete_claim("r1", "a", claimed.revision) is True
    assert store.load("r1") is None


def test_a_superseded_executor_cannot_finish_the_run(open_checkpoints):
    old_worker, new_worker = open_checkpoints(), open_checkpoints()
    old_worker.save(_checkpoint())
    stale = old_worker.claim("r1", "worker")
    assert old_worker.release_claim("r1", "worker", stale.revision) is True
    current = new_worker.claim("r1", "worker")  # same owner id, new fencing token
    assert old_worker.complete_claim("r1", "worker", stale.revision) is False
    assert old_worker.release_claim("r1", "worker", stale.revision) is False
    assert new_worker.complete_claim("r1", "worker", current.revision) is True


def test_release_with_replacement_updates_state_but_not_identity(open_checkpoints):
    store = open_checkpoints()
    created = store.create_running(_checkpoint(user_id="alice", created_at=100.0), "worker")
    replacement = _checkpoint(user_id=None, created_at=999.0, status=RunStatus.SUSPENDED)
    replacement.checkpoint = {"step": 7}
    assert store.release_claim("r1", "worker", created.revision, replacement) is True
    loaded = store.load("r1")
    assert (loaded.status, loaded.checkpoint, loaded.claim_owner) == (RunStatus.SUSPENDED, {"step": 7}, None)
    assert (loaded.user_id, loaded.created_at, loaded.revision) == ("alice", 100.0, created.revision)
    assert store.claim("r1", "next") is not None  # suspended again, so claimable


@pytest.mark.parametrize("bad", ["other_run_id", "other_user"])
def test_invalid_replacement_leaves_the_claim_in_place(open_checkpoints, bad):
    store = open_checkpoints()
    created = store.create_running(_checkpoint(user_id="alice"), "worker")
    replacement = _checkpoint("r2") if bad == "other_run_id" else _checkpoint(user_id="mallory")
    with pytest.raises(ValueError):
        store.release_claim("r1", "worker", created.revision, replacement)
    loaded = store.load("r1")
    assert (loaded.claim_owner, loaded.status, loaded.user_id) == ("worker", RunStatus.RUNNING, "alice")


# -- discovery and ownership --------------------------------------------------

def test_list_suspended_returns_unclaimed_suspended_runs_oldest_first(open_checkpoints):
    store = open_checkpoints()
    store.save(_checkpoint("newer", created_at=200.0))
    store.save(_checkpoint("older", created_at=100.0))
    store.save(_checkpoint("claimed", created_at=150.0))
    store.claim("claimed", "worker")
    store.save(_checkpoint("interrupted", created_at=50.0, status=RunStatus.INTERRUPTED))
    store.create_running(_checkpoint("running", created_at=10.0), "worker")
    assert [item.run_id for item in store.list_suspended()] == ["older", "newer"]


def test_list_for_user_pages_newest_first_and_scopes_by_owner(open_checkpoints):
    store = open_checkpoints()
    for run_id, created_at in (("a", 1.0), ("b", 2.0), ("c", 2.0), ("d", 3.0)):
        store.save(_checkpoint(run_id, created_at=created_at, user_id="alice"))
    store.save(_checkpoint("bob-run", created_at=5.0, user_id="bob"))
    store.save(_checkpoint("orphan", created_at=4.0))
    first = store.list_for_user("alice", limit=2)
    assert [item.run_id for item in first] == ["d", "c"]
    cursor = (first[-1].created_at, first[-1].run_id)
    assert [item.run_id for item in store.list_for_user("alice", limit=2, before=cursor)] == ["b", "a"]
    assert [item.run_id for item in store.list_for_user(None)] == ["orphan"]


@pytest.mark.parametrize("limit", [0, 102, True, 1.5])
def test_list_for_user_rejects_invalid_limits(open_checkpoints, limit):
    with pytest.raises(ValueError):
        open_checkpoints().list_for_user("alice", limit=limit)


def test_assign_user_binds_an_unowned_run_once(open_checkpoints):
    store = open_checkpoints()
    store.save(_checkpoint())
    assert store.assign_user("r1", "alice") is True
    assert store.assign_user("r1", "bob") is False
    assert store.assign_user("missing", "alice") is False
    assert store.load("r1").user_id == "alice"
    with pytest.raises(ValueError):
        store.assign_user("r1", "")


def test_concurrent_assignment_binds_exactly_one_user(open_checkpoints):
    open_checkpoints().save(_checkpoint())
    handles = [open_checkpoints() for _ in range(8)]
    results = race(8, lambda i: handles[i].assign_user("r1", f"user-{i}"))
    assert results.count(True) == 1 and results.count(False) == 7
    assert handles[0].load("r1").user_id == f"user-{results.index(True)}"
