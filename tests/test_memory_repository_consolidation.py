"""Memory decisions keep evidence and current facts consistent across writers."""

from __future__ import annotations

import copy
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import pytest

from agent.memory.models import (
    MemoryAction,
    MemoryCandidate,
    MemoryEvidenceKind,
    MemoryKind,
    MemoryProposal,
    MemoryProposalStatus,
    MemoryRecord,
    MemoryStatus,
    RetentionPolicy,
    Sensitivity,
    utc_now,
)
from agent.memory.repository import InMemoryMemoryRepository, SQLiteMemoryRepository


def _candidate(value="Shanghai", **kwargs):
    return MemoryCandidate(
        content=f"I live in {value}", kind=MemoryKind.USER_FACT,
        fact_key="home_city", fact_value=value,
        source_type="user_message", explicit_user_request=True,
        evidence_kind=MemoryEvidenceKind.USER_STATED, **kwargs,
    )


def _proposal(candidate=None, old=None, action=MemoryAction.ADD):
    item = candidate or _candidate()
    return MemoryProposal(
        id=item.id, candidate=item, action=action, reason="Supported by a user statement.",
        related_record_ids=[old.id] if old else [],
        expected_versions={old.id: old.version} if old else {},
    )


@pytest.fixture(params=["memory", "sqlite"])
def repository(request, tmp_path):
    repository = (InMemoryMemoryRepository() if request.param == "memory" else
                  SQLiteMemoryRepository(str(tmp_path / "memory.sqlite")))
    yield repository
    if isinstance(repository, SQLiteMemoryRepository):
        repository.close()


def _add(repository, candidate=None):
    proposal = _proposal(candidate)
    repository.save_proposal(proposal)
    record = MemoryRecord.from_candidate(proposal.candidate)
    assert repository.commit_proposal(proposal.id, record)
    return repository.get(record.id), proposal


def test_scoped_hash_preserves_the_legacy_global_identity():
    candidate = _candidate()
    legacy = "default\0anonymous\0user_fact\0i live in shanghai"
    assert candidate.content_hash() == hashlib.sha256(legacy.encode()).hexdigest()
    scoped = copy.deepcopy(candidate)
    scoped.scope = "project:a"
    assert scoped.content_hash() != candidate.content_hash()
    assert MemoryRecord.from_candidate(scoped).scope == "project:a"


def test_historical_and_uncertain_evidence_do_not_share_a_current_content_hash():
    current = _candidate()
    explicit_current = _candidate(metadata={"temporal_scope": "current"})
    historical = _candidate(metadata={"temporal_scope": "historical"})
    uncertain = _candidate(metadata={"temporal_scope": "uncertain"})
    assert current.content_hash() == explicit_current.content_hash()
    assert len({current.content_hash(), historical.content_hash(), uncertain.content_hash()}) == 3
    assert MemoryRecord.from_candidate(historical).content_hash == historical.content_hash()


def test_proposals_keep_original_evidence_and_return_detached_copies(repository):
    proposal = _proposal()
    original = copy.deepcopy(proposal)
    saved = repository.save_proposal(proposal)
    proposal.candidate.content = "Overwritten original"
    saved.candidate.metadata["modified"] = True
    assert repository.save_proposal(proposal) == original
    assert repository.get_proposal(proposal.id) == original
    listed = repository.list_proposals(status=MemoryProposalStatus.PENDING)
    assert listed == [original]
    listed[0].candidate.content = "Modified list result"
    assert repository.get_proposal(proposal.id) == original
    assert repository.list_proposals(namespace="other") == []


def test_extracted_evidence_is_planned_once_without_rewriting_its_candidate(repository):
    proposal = _proposal()
    proposal.status = MemoryProposalStatus.EXTRACTED
    original = copy.deepcopy(proposal.candidate)
    repository.save_proposal(proposal)
    assert not repository.commit_proposal(
        proposal.id, MemoryRecord.from_candidate(proposal.candidate),
    )
    proposal.candidate.content = "Changed after the evidence was saved"
    related = ["old-record"]
    versions = {"old-record": 3}
    planned = repository.plan_proposal(
        proposal.id, action=MemoryAction.CONFLICT, reason="New evidence disagrees.",
        related_record_ids=related, expected_versions=versions,
    )
    assert planned.status == MemoryProposalStatus.PENDING
    assert planned.candidate == original
    assert planned.action == MemoryAction.CONFLICT
    assert planned.reason == "New evidence disagrees."
    related.append("unrelated")
    versions["old-record"] = 100
    planned.candidate.metadata["mutated"] = True
    stored = repository.get_proposal(proposal.id)
    assert stored.candidate == original
    assert stored.related_record_ids == ["old-record"]
    assert stored.expected_versions == {"old-record": 3}
    assert repository.plan_proposal(
        proposal.id, action=MemoryAction.ADD, reason="A stale competing plan.",
        related_record_ids=[], expected_versions={},
    ) is None
    assert repository.get_proposal(proposal.id) == stored


def test_confirmation_metadata_cannot_bypass_the_extracted_planning_boundary(repository):
    proposal = _proposal(_candidate(metadata={"confirmed": True}))
    proposal.status = MemoryProposalStatus.EXTRACTED
    repository.save_proposal(proposal)
    record = MemoryRecord.from_candidate(proposal.candidate)
    assert not repository.commit_proposal(proposal.id, record)
    assert repository.get(record.id) is None
    assert repository.get_proposal(proposal.id).status == MemoryProposalStatus.EXTRACTED


def test_update_changes_current_record_and_proposal_together(repository):
    old, source = _add(repository)
    proposal = _proposal(_candidate("Hangzhou"), old, MemoryAction.UPDATE)
    original_candidate = copy.deepcopy(proposal.candidate)
    repository.save_proposal(proposal)
    replacement = MemoryRecord.from_candidate(proposal.candidate)
    assert repository.commit_proposal(
        proposal.id, replacement, superseded_versions={old.id: old.version},
    )
    stored = repository.get(replacement.id)
    assert stored.version == 2
    assert stored.supersedes_id == old.id
    assert stored.evidence_ids == [proposal.id]
    assert repository.get(old.id).status == MemoryStatus.SUPERSEDED
    assert repository.get(old.id).evidence_ids == [source.id]
    resolved = repository.get_proposal(proposal.id)
    assert resolved.status == MemoryProposalStatus.APPLIED
    assert resolved.record_id == replacement.id
    assert resolved.candidate == original_candidate
    assert resolved.resolved_at is not None


def test_stale_proposal_cannot_supersede_a_newer_evidence_version(repository):
    old, _ = _add(repository)
    proposal = _proposal(_candidate("Hangzhou"), old, MemoryAction.UPDATE)
    repository.save_proposal(proposal)
    newer = copy.deepcopy(old)
    newer.version += 1
    newer.metadata["verified"] = True
    repository.update(newer)
    replacement = MemoryRecord.from_candidate(proposal.candidate)
    assert not repository.commit_proposal(
        proposal.id, replacement, superseded_versions={old.id: old.version},
    )
    assert repository.get(replacement.id) is None
    assert repository.get(old.id) == newer
    assert repository.get_proposal(proposal.id).status == MemoryProposalStatus.PENDING
    assert repository.commit_proposal(proposal.id, None, rejected=True)
    assert repository.get_proposal(proposal.id).status == MemoryProposalStatus.REJECTED


def test_duplicate_preserves_access_and_embedding_updates_after_its_snapshot(repository):
    old, original = _add(repository)
    proposal = _proposal(_candidate(), old, MemoryAction.DUPLICATE)
    repository.save_proposal(proposal)
    duplicate = copy.deepcopy(old)
    duplicate.evidence_ids.append(proposal.id)
    touched_at = utc_now() + timedelta(seconds=1)
    touched = repository.touch_if_active(old.id, accessed_at=touched_at)
    assert touched.updated_at == old.updated_at
    assert touched.observed_at == old.observed_at
    assert touched.version == old.version
    repository.update_embedding_if_active(old.id, model_id="new-embedding", dimension=6)
    assert repository.commit_proposal(proposal.id, duplicate, duplicate_version=old.version)
    stored = repository.get(old.id)
    assert stored.version == old.version + 1
    assert stored.last_accessed_at == touched_at
    assert stored.embedding_model == "new-embedding"
    assert stored.embedding_dimension == 6
    assert stored.evidence_ids == [original.id, proposal.id]
    assert not repository.commit_proposal(proposal.id, duplicate, duplicate_version=old.version)


@pytest.mark.parametrize("field,value", [
    ("namespace", "other"), ("subject_id", "other"),
    ("scope", "project:other"), ("kind", MemoryKind.USER_PREFERENCE),
])
def test_duplicate_cannot_move_a_record_to_another_scope(repository, field, value):
    old, _ = _add(repository)
    proposal = _proposal(_candidate(), old, MemoryAction.DUPLICATE)
    repository.save_proposal(proposal)
    changed = copy.deepcopy(old)
    setattr(changed, field, value)
    assert not repository.commit_proposal(proposal.id, changed, duplicate_version=old.version)
    assert repository.get(old.id) == old


def test_terminal_records_cannot_be_revived_by_a_proposal_or_index_rebuild(repository):
    old, _ = _add(repository)
    proposal = _proposal(_candidate("Hangzhou"), old, MemoryAction.UPDATE)
    repository.save_proposal(proposal)
    old.status = MemoryStatus.TOMBSTONED
    repository.update(old)
    assert repository.touch_if_active(old.id, accessed_at=utc_now()) is None
    assert repository.update_embedding_if_active(old.id, model_id="new", dimension=1) is None
    replacement = MemoryRecord.from_candidate(proposal.candidate)
    assert not repository.commit_proposal(
        proposal.id, replacement, superseded_versions={old.id: old.version},
    )
    assert repository.get(old.id).status == MemoryStatus.TOMBSTONED
    assert repository.get(replacement.id) is None


def test_same_fact_can_have_different_current_values_in_different_scopes(repository):
    first, _ = _add(repository, _candidate(scope="project:a"))
    second, _ = _add(repository, _candidate("Hangzhou", scope="project:b"))
    assert first.status == second.status == MemoryStatus.ACTIVE
    assert len(repository.list_records(status=MemoryStatus.ACTIVE)) == 2


def test_expired_fact_does_not_block_a_new_value_before_expiry_cleanup(repository):
    old, _ = _add(repository, _candidate(
        expires_at=utc_now() - timedelta(days=1), retention_policy=RetentionPolicy.TTL,
    ))
    replacement, _ = _add(repository, _candidate("Hangzhou"))
    assert replacement.status == MemoryStatus.ACTIVE
    assert replacement.fact_value == "Hangzhou"
    # Cleanup still owns the EXPIRED transition; the uniqueness guard only
    # excludes evidence that the manager already treats as unavailable.
    assert repository.get(old.id) == old


def test_expired_exact_content_can_be_saved_as_a_new_current_observation(repository):
    old, _ = _add(repository, _candidate(
        expires_at=utc_now() - timedelta(days=1), retention_policy=RetentionPolicy.TTL,
    ))
    new, _ = _add(repository, _candidate())
    assert old.content_hash == new.content_hash
    assert old.id != new.id
    assert new.expires_at is None


def test_pinned_fact_still_blocks_a_new_value_after_its_expiry_timestamp(repository):
    old, _ = _add(repository, _candidate(
        expires_at=utc_now() - timedelta(days=1), pinned=True,
    ))
    proposal = _proposal(_candidate("Hangzhou"))
    repository.save_proposal(proposal)
    replacement = MemoryRecord.from_candidate(proposal.candidate)
    assert not repository.commit_proposal(proposal.id, replacement)
    assert repository.get(old.id) == old
    assert repository.get(replacement.id) is None


def test_purging_a_record_removes_its_evidence_but_keeps_other_memories_and_candidates(repository):
    old, original = _add(repository)
    other, other_evidence = _add(repository, _candidate(scope="project:other"))
    pending = _proposal(_candidate("Hangzhou"), old, MemoryAction.CONFLICT)
    repository.save_proposal(pending)
    old.status = MemoryStatus.TOMBSTONED
    repository.update(old)
    assert repository.delete_physical(old.id)
    assert repository.get(old.id) is None
    assert repository.get_proposal(original.id) is None
    assert repository.get(other.id) == other
    assert repository.get_proposal(other_evidence.id) is not None
    assert repository.get_proposal(pending.id) == pending
    assert not repository.commit_proposal(
        pending.id, MemoryRecord.from_candidate(pending.candidate),
        superseded_versions={old.id: old.version},
    )


def test_purging_one_record_preserves_evidence_still_used_by_an_active_record(repository):
    old, source = _add(repository)
    other, _ = _add(repository, _candidate(scope="project:other"))
    other.evidence_ids.append(source.id)
    repository.update(other)
    old.status = MemoryStatus.TOMBSTONED
    repository.update(old)
    assert repository.delete_physical(old.id)
    assert repository.get_proposal(source.id) is not None
    assert repository.get(other.id).evidence_ids == other.evidence_ids


@pytest.mark.parametrize("status", [MemoryProposalStatus.EXTRACTED, MemoryProposalStatus.PENDING])
def test_sqlite_proposals_survive_restart_with_enums_dates_and_evidence(tmp_path, status):
    path = str(tmp_path / "memory.sqlite")
    first = SQLiteMemoryRepository(path)
    proposal = _proposal(_candidate(
        observed_at=utc_now() - timedelta(days=5),
        expires_at=utc_now() + timedelta(days=1), review_at=utc_now(),
        sensitivity=Sensitivity.PERSONAL, retention_policy=RetentionPolicy.TTL,
        metadata={"source_quote": "我住上海", "nested": {"values": [1, 2]}},
    ))
    proposal.status = status
    first.save_proposal(proposal)
    first.close()
    reopened = SQLiteMemoryRepository(path)
    try:
        assert reopened.get_proposal(proposal.id) == proposal
        assert reopened.list_proposals(status=status) == [proposal]
        if status == MemoryProposalStatus.EXTRACTED:
            planned = reopened.plan_proposal(
                proposal.id, action=MemoryAction.ADD, reason="Resumed after restart.",
                related_record_ids=[], expected_versions={},
            )
            assert planned.candidate == proposal.candidate
            assert planned.status == MemoryProposalStatus.PENDING
    finally:
        reopened.close()


def test_legacy_record_json_uses_original_creation_time_for_observed_at(tmp_path):
    repository = SQLiteMemoryRepository(str(tmp_path / "memory.sqlite"))
    try:
        record = MemoryRecord.from_candidate(_candidate())
        record.created_at = utc_now() - timedelta(days=30)
        repository.insert(record)
        payload = json.loads(repository._conn.execute(
            "SELECT record_json FROM memory_records WHERE id=?", (record.id,),
        ).fetchone()[0])
        for field in ("fact_key", "fact_value", "scope", "observed_at", "evidence_kind", "evidence_ids"):
            payload.pop(field)
        repository._conn.execute(
            "UPDATE memory_records SET record_json=? WHERE id=?", (json.dumps(payload), record.id),
        )
        repository._conn.commit()
        loaded = repository.get(record.id)
        assert loaded.observed_at == record.created_at
        assert loaded.scope == "global"
        assert loaded.evidence_kind == MemoryEvidenceKind.UNVERIFIED
        assert loaded.evidence_ids == []
    finally:
        repository.close()


def test_sqlite_failed_insert_rolls_back_superseded_status_and_proposal(tmp_path):
    repository = SQLiteMemoryRepository(str(tmp_path / "memory.sqlite"))
    try:
        old, _ = _add(repository)
        proposal = _proposal(_candidate("Hangzhou"), old, MemoryAction.UPDATE)
        repository.save_proposal(proposal)
        replacement = MemoryRecord.from_candidate(proposal.candidate)
        repository._conn.execute(
            "CREATE TRIGGER reject_new_memory BEFORE INSERT ON memory_records "
            "BEGIN SELECT RAISE(ABORT, 'simulated insert failure'); END"
        )
        repository._conn.commit()
        assert not repository.commit_proposal(
            proposal.id, replacement, superseded_versions={old.id: old.version},
        )
        assert repository.get(old.id) == old
        assert repository.get(replacement.id) is None
        assert repository.get_proposal(proposal.id).status == MemoryProposalStatus.PENDING
    finally:
        repository.close()


@pytest.mark.parametrize("same_proposal", [False, True])
def test_sqlite_two_connections_publish_only_one_current_fact(tmp_path, same_proposal):
    path = str(tmp_path / "memory.sqlite")
    repositories = [SQLiteMemoryRepository(path), SQLiteMemoryRepository(path)]
    try:
        first = _proposal(_candidate())
        second = first if same_proposal else _proposal(_candidate("Hangzhou"))
        repositories[0].save_proposal(first)
        repositories[1].save_proposal(second)
        proposals = [first, second]
        gate = threading.Barrier(2)

        def publish(index):
            gate.wait(timeout=5)
            return repositories[index].commit_proposal(
                proposals[index].id, MemoryRecord.from_candidate(proposals[index].candidate),
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(publish, [0, 1]))
        assert sorted(results) == [False, True]
        assert len(repositories[0].list_records(status=MemoryStatus.ACTIVE)) == 1
        applied = repositories[0].list_proposals(status=MemoryProposalStatus.APPLIED)
        assert len(applied) == 1
    finally:
        for repository in repositories:
            repository.close()


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_concurrent_planners_cannot_replace_an_already_planned_decision(tmp_path, backend):
    if backend == "memory":
        repository = InMemoryMemoryRepository()
        repositories = [repository, repository]
    else:
        path = str(tmp_path / "memory.sqlite")
        repositories = [SQLiteMemoryRepository(path), SQLiteMemoryRepository(path)]
    try:
        proposal = _proposal()
        proposal.status = MemoryProposalStatus.EXTRACTED
        repositories[0].save_proposal(proposal)
        gate = threading.Barrier(2)

        def plan(index):
            gate.wait(timeout=5)
            return repositories[index].plan_proposal(
                proposal.id, action=MemoryAction.ADD, reason=f"Planner {index}",
                related_record_ids=[], expected_versions={},
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(plan, [0, 1]))
        winners = [result for result in results if result is not None]
        assert len(winners) == 1
        saved = repositories[0].get_proposal(proposal.id)
        assert saved == winners[0]
        assert saved.candidate == proposal.candidate
        assert saved.status == MemoryProposalStatus.PENDING
    finally:
        if backend == "sqlite":
            for repository in repositories:
                repository.close()
