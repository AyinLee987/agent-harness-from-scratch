"""Unfinished runs remain discoverable without crossing users or executor claims."""

from __future__ import annotations

import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from agent import RunStatus as PublicRunStatus
from agent.state import RunStatus as StateRunStatus
from agent.state.checkpoints import (
    InMemoryCheckpointStore,
    RunCheckpoint,
    RunStatus,
    SQLiteCheckpointStore,
)


@pytest.fixture(params=["memory", "sqlite"])
def stores(request, tmp_path):
    if request.param == "memory":
        first = second = InMemoryCheckpointStore()
    else:
        path = str(tmp_path / "checkpoints.sqlite")
        first = SQLiteCheckpointStore(path)
        second = SQLiteCheckpointStore(path)
    try:
        yield first, second
    finally:
        if request.param == "sqlite":
            first.close()
            second.close()


def test_checkpoint_record_defaults_and_public_status_exports():
    legacy = RunCheckpoint.from_record({
        "run_id": "legacy", "task": "task", "checkpoint": {"cursor": 1},
        "created_at": 0, "updated_at": 0,
    })
    assert legacy.status is RunStatus.SUSPENDED
    assert legacy.user_id is None
    assert legacy.max_steps is None
    assert not legacy.user_message_recorded
    assert legacy.created_at == legacy.updated_at == 0
    assert PublicRunStatus is StateRunStatus is RunStatus

    legacy.user_id = "alice"
    legacy.status = RunStatus.INTERRUPTED
    legacy.max_steps = 12
    legacy.user_message_recorded = True
    record = json.loads(json.dumps(legacy.to_record()))
    assert record["status"] == "interrupted"
    assert RunCheckpoint.from_record(record) == legacy


def test_create_running_separates_user_and_executor_ownership(stores):
    first, second = stores
    draft = RunCheckpoint(
        "run", "task", {"cursor": 0}, user_id="alice", max_steps=8,
        claim_owner="ignored", revision=99,
    )
    created = first.create_running(draft, "executor")
    assert created.status is RunStatus.RUNNING
    assert created.user_id == "alice"
    assert created.claim_owner == "executor"
    assert created.revision == 1
    assert created.max_steps == 8
    assert second.claim("run", "new-executor") is None
    assert not second.delete("run")
    assert second.list_suspended() == []
    assert [item.run_id for item in second.list_for_user("alice")] == ["run"]

    draft.checkpoint["cursor"] = created.checkpoint["cursor"] = 999
    assert second.load("run").checkpoint == {"cursor": 0}
    with pytest.raises(ValueError, match="already exists"):
        second.create_running(RunCheckpoint("run", "other", {}), "other")
    assert first.load("run").claim_owner == "executor"
    with pytest.raises(ValueError, match="owner_id"):
        first.create_running(RunCheckpoint("new", "task", {}), "")
    assert second.load("new") is None


def test_recorded_user_message_marker_survives_claim_and_snapshot_updates(stores):
    first, second = stores
    first.save(RunCheckpoint(
        "run", "task", {"cursor": 1}, user_id="alice", user_message_recorded=True,
    ))
    claimed = second.claim("run", "executor")
    assert claimed.user_message_recorded
    assert claimed.to_record()["user_message_recorded"] is True
    claimed.checkpoint = {"cursor": 2}
    assert first.release_claim("run", "executor", claimed.revision, checkpoint=claimed)
    assert second.load("run").user_message_recorded
    assert second.list_for_user("alice")[0].user_message_recorded
    assert RunCheckpoint.from_record(second.load("run").to_record()).user_message_recorded


def test_releasing_initial_claim_without_snapshot_does_not_make_it_resumable(stores):
    first, second = stores
    created = first.create_running(RunCheckpoint("run", "task", {}), "executor")
    assert second.release_claim("run", "executor", created.revision)
    assert first.load("run").status is RunStatus.RUNNING
    assert first.claim("run", "another") is None
    assert first.list_suspended() == []
    assert second.list_for_user(None)[0].run_id == "run"


def test_running_suspend_resume_and_interrupt_use_fenced_transitions(stores):
    first, second = stores
    initial = first.create_running(
        RunCheckpoint("run", "task", {}, user_id="alice", max_steps=10), "initial",
    )
    suspended = RunCheckpoint(
        "run", "task", {"cursor": 2}, pending_job_ids=["job"],
        status=RunStatus.SUSPENDED, max_steps=10,
    )
    assert not second.release_claim("run", "other", 1, suspended)
    assert not second.release_claim("run", "initial", 2, suspended)
    assert second.release_claim("run", "initial", 1, suspended)
    saved = first.load("run")
    assert saved.user_id == "alice"
    assert saved.created_at == initial.created_at
    assert saved.checkpoint == {"cursor": 2}
    assert saved.pending_job_ids == ["job"]
    assert saved.max_steps == 10
    assert saved.claim_owner is None

    resumed = first.claim("run", "resume")
    assert resumed.revision == 2
    assert not second.complete_claim("run", "initial", 1)
    assert not second.release_claim("run", "initial", 1, suspended)
    interrupted = RunCheckpoint("run", "task", {}, status=RunStatus.INTERRUPTED)
    assert second.release_claim("run", "resume", resumed.revision, interrupted)
    assert first.load("run").status is RunStatus.INTERRUPTED
    assert first.load("run").user_id == "alice"
    assert first.claim("run", "third") is None
    assert first.list_suspended() == []
    assert first.list_for_user("alice")[0].status is RunStatus.INTERRUPTED
    assert not first.complete_claim("run", "resume", resumed.revision)
    assert first.delete("run")


def test_discovery_filters_users_before_limit_and_includes_all_unfinished_states(stores):
    first, second = stores
    first.save(RunCheckpoint("suspended", "task", {}, user_id="alice", created_at=1))
    first.create_running(
        RunCheckpoint("running", "task", {}, user_id="alice", created_at=2), "executor",
    )
    first.save(RunCheckpoint(
        "interrupted", "task", {}, user_id="alice", created_at=3,
        status=RunStatus.INTERRUPTED,
    ))
    first.save(RunCheckpoint("claimed", "task", {}, user_id="alice", created_at=4))
    first.claim("claimed", "resume")
    first.save(RunCheckpoint("bob", "private task", {}, user_id="bob", created_at=99))
    first.save(RunCheckpoint("legacy", "task", {}, created_at=100))

    assert [item.run_id for item in second.list_for_user("alice", limit=2)] == [
        "claimed", "interrupted",
    ]
    assert [item.run_id for item in second.list_for_user("alice")] == [
        "claimed", "interrupted", "running", "suspended",
    ]
    assert [item.run_id for item in second.list_for_user("bob")] == ["bob"]
    assert [item.run_id for item in second.list_for_user(None)] == ["legacy"]
    assert second.list_for_user("unknown") == []
    assert {item.run_id for item in second.list_suspended()} == {"suspended", "bob", "legacy"}
    items = second.list_for_user("alice")
    items[0].checkpoint["mutated"] = True
    assert "mutated" not in first.load("claimed").checkpoint


def test_discovery_keyset_pagination_handles_timestamp_ties_without_duplicates(stores):
    first, second = stores
    for run_id in ["a", "d", "c", "b", "e"]:
        first.save(RunCheckpoint(run_id, "task", {}, user_id="alice", created_at=10))
    first.save(RunCheckpoint("older", "task", {}, user_id="alice", created_at=9))
    first.save(RunCheckpoint("newer", "task", {}, user_id="alice", created_at=11))
    found = []
    before = None
    while page := second.list_for_user("alice", limit=2, before=before):
        found.extend(item.run_id for item in page)
        before = page[-1].created_at, page[-1].run_id
    assert found == ["newer", "e", "d", "c", "b", "a", "older"]
    assert second.list_for_user("alice", before=(10, "c"))[0].run_id == "b"


@pytest.mark.parametrize("limit", [0, -1, 102, 1.5, "20", True, None])
def test_discovery_rejects_invalid_limits(stores, limit):
    first, _ = stores
    with pytest.raises(ValueError, match="limit"):
        first.list_for_user("alice", limit=limit)


def test_discovery_default_limit_and_lookahead_bound(stores):
    first, _ = stores
    for index in range(103):
        first.save(RunCheckpoint(str(index), "task", {}, user_id="alice"))
    assert len(first.list_for_user("alice")) == 20
    assert len(first.list_for_user("alice", limit=1)) == 1
    assert len(first.list_for_user("alice", limit=101)) == 101


def test_saves_preserve_user_ownership_and_original_pagination_position(stores):
    first, second = stores
    first.save(RunCheckpoint("run", "task", {}, user_id="alice", created_at=3))
    second.save(RunCheckpoint("run", "updated task", {"cursor": 2}, created_at=99))
    saved = first.load("run")
    assert saved.user_id == "alice"
    assert saved.created_at == 3
    assert saved.checkpoint == {"cursor": 2}
    replacement = RunCheckpoint("run", "stolen task", {}, user_id="bob")
    with pytest.raises(ValueError, match="user_id"):
        second.save(replacement)
    assert first.load("run") == saved
    assert second.list_for_user("bob") == []


def test_release_rejects_ownership_changes_without_losing_claim(stores):
    first, second = stores
    first.save(RunCheckpoint("run", "task", {}, user_id="alice"))
    claimed = first.claim("run", "executor")
    replacement = RunCheckpoint("run", "task", {}, user_id="bob")
    with pytest.raises(ValueError, match="user_id"):
        second.release_claim("run", "executor", claimed.revision, replacement)
    assert first.load("run") == claimed
    replacement.user_id = None
    assert second.release_claim("run", "executor", claimed.revision, replacement)
    assert first.load("run").user_id == "alice"


def test_assigning_legacy_ownership_preserves_snapshot_status_and_executor(stores):
    first, second = stores
    created = first.create_running(
        RunCheckpoint("legacy", "task", {"cursor": 1}, pending_job_ids=["job"], max_steps=5),
        "executor",
    )
    assert second.assign_user("legacy", "alice")
    assigned = first.load("legacy")
    before = created.to_record()
    before["user_id"] = "alice"
    assert assigned.to_record() == before
    assert not first.assign_user("legacy", "alice")
    assert not first.assign_user("legacy", "bob")
    assert not first.assign_user("missing", "alice")
    with pytest.raises(ValueError, match="user_id"):
        first.assign_user("legacy", "")
    assert first.list_for_user(None) == []
    assert first.list_for_user("alice")[0].claim_owner == "executor"


def test_legacy_ownership_requires_explicit_assignment(stores):
    first, second = stores
    first.save(RunCheckpoint("legacy", "task", {}))
    with pytest.raises(ValueError, match="assign_user"):
        second.save(RunCheckpoint("legacy", "task", {}, user_id="alice"))
    claimed = first.claim("legacy", "executor")
    with pytest.raises(ValueError, match="assign_user"):
        second.release_claim(
            "legacy", "executor", claimed.revision,
            RunCheckpoint("legacy", "task", {}, user_id="alice"),
        )
    assert second.assign_user("legacy", "alice")
    assert second.release_claim("legacy", "executor", claimed.revision, checkpoint=claimed)
    assert first.load("legacy").user_id == "alice"


def test_concurrent_creation_and_resume_choose_one_executor(stores):
    first, second = stores
    barrier = threading.Barrier(8)

    def create(index):
        barrier.wait(timeout=5)
        try:
            return (first if index % 2 else second).create_running(
                RunCheckpoint("run", "task", {}, user_id="alice"), f"executor-{index}",
            )
        except ValueError:
            return None

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(create, range(8)))
    created = [item for item in results if item is not None]
    assert len(created) == 1
    assert second.release_claim(
        "run", created[0].claim_owner, 1,
        RunCheckpoint("run", "task", {"cursor": 1}),
    )

    def claim(index):
        barrier.wait(timeout=5)
        return (first if index % 2 else second).claim("run", f"resume-{index}")

    with ThreadPoolExecutor(max_workers=8) as executor:
        resumed = list(executor.map(claim, range(8)))
    winners = [item for item in resumed if item is not None]
    assert len(winners) == 1
    assert winners[0].revision == 2
    assert winners[0].user_id == "alice"
    assert not first.complete_claim("run", created[0].claim_owner, 1)
    assert second.complete_claim("run", winners[0].claim_owner, 2)
    assert first.list_for_user("alice") == []


def test_sqlite_restart_preserves_ownership_and_blocks_unreconciled_running_claim(tmp_path):
    path = str(tmp_path / "durable.sqlite")
    first = SQLiteCheckpointStore(path)
    created = first.create_running(
        RunCheckpoint(
            "running", "task", {}, user_id="alice", max_steps=12, user_message_recorded=True,
        ), "executor",
    )
    first.save(RunCheckpoint(
        "interrupted", "task", {}, user_id="alice", status=RunStatus.INTERRUPTED,
    ))
    first.close()
    second = SQLiteCheckpointStore(path)
    try:
        assert second.load("running") == created
        assert {item.run_id for item in second.list_for_user("alice")} == {"running", "interrupted"}
        assert second.list_for_user("bob") == []
        assert second.claim("running", "restart") is None
        assert second.claim("interrupted", "restart") is None
        assert not second.delete("running")
        assert second.list_suspended() == []
    finally:
        second.close()


def test_sqlite_migrates_legacy_columns_without_releasing_claims(tmp_path):
    path = str(tmp_path / "legacy.sqlite")
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE run_checkpoints (run_id TEXT PRIMARY KEY, conversation_id TEXT, "
            "created_at REAL NOT NULL, updated_at REAL NOT NULL, checkpoint_json TEXT NOT NULL, "
            "claim_owner TEXT, revision INTEGER NOT NULL DEFAULT 0)"
        )
        for run_id, owner in [("free", None), ("claimed", "old-executor")]:
            connection.execute(
                "INSERT INTO run_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?)",
                (run_id, None, 1, 2, json.dumps({
                    "run_id": run_id, "task": "task", "checkpoint": {"cursor": 3},
                }), owner, 4),
            )
    store = SQLiteCheckpointStore(path)
    try:
        assert {item.run_id for item in store.list_for_user(None)} == {"free", "claimed"}
        assert store.load("claimed").status is RunStatus.SUSPENDED
        assert store.load("claimed").claim_owner == "old-executor"
        assert store.load("claimed").revision == 4
        assert store.load("claimed").max_steps is None
        assert store.claim("claimed", "new-executor") is None
        assert store.assign_user("claimed", "alice")
        assert store.list_for_user("alice")[0].checkpoint == {"cursor": 3}
        assert [item.run_id for item in store.list_suspended()] == ["free"]
        assert store.claim("free", "new-executor").revision == 5
        with sqlite3.connect(path) as connection:
            assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
            columns = {row[1] for row in connection.execute("PRAGMA table_info(run_checkpoints)")}
            assert {"user_id", "status"} <= columns
            indexes = {row[1] for row in connection.execute("PRAGMA index_list(run_checkpoints)")}
            assert "idx_checkpoints_user_created_run" in indexes
    finally:
        store.close()
