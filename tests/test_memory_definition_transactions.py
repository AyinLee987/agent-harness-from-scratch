"""Fact meanings and current records must commit together across project scopes."""

from __future__ import annotations

import copy
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Optional

import pytest

from agent.memory.definitions import MemoryFactDefinition
from agent.memory.models import (
    MemoryAction, MemoryCandidate, MemoryKind, MemoryProposal,
    MemoryProposalStatus, MemoryRecord, MemoryStatus,
)
from agent.memory.repository import InMemoryMemoryRepository, SQLiteMemoryRepository


HOME = "The user's current city of residence."
BIRTH = "The user's city of birth."


def definition(description: str = HOME, **changes) -> MemoryFactDefinition:
    return replace(MemoryFactDefinition("users", "alice", MemoryKind.USER_FACT, "location.city", description), **changes)


def candidate(description: Optional[str] = HOME, **changes) -> MemoryCandidate:
    values = {
        "content": "I live in Paris", "kind": MemoryKind.USER_FACT,
        "namespace": "users", "subject_id": "alice", "scope": "Project Alpha",
        "fact_key": "location.city", "fact_value": "Paris",
        "metadata": {"fact_description": description} if description is not None else {},
    }
    values.update(changes)
    return MemoryCandidate(**values)


def stage(repository, item: MemoryCandidate, old=None, action=MemoryAction.ADD):
    proposal = MemoryProposal(
        id=item.id, candidate=item, action=action, reason="Approved evidence.",
        related_record_ids=[old.id] if old else [],
        expected_versions={old.id: old.version} if old else {},
    )
    repository.save_proposal(proposal)
    return proposal, MemoryRecord.from_candidate(item)


def get_definition(repository, item: Optional[MemoryFactDefinition] = None):
    item = item or definition()
    return repository.get_fact_definition(
        namespace=item.namespace, subject_id=item.subject_id, kind=item.kind, fact_key=item.fact_key,
    )


@pytest.fixture(params=["memory", "sqlite"])
def repository(request, tmp_path):
    instance = (InMemoryMemoryRepository() if request.param == "memory"
                else SQLiteMemoryRepository(str(tmp_path / "memory.sqlite")))
    yield instance
    if isinstance(instance, SQLiteMemoryRepository):
        instance.close()


def test_definition_is_visible_only_with_successfully_committed_evidence(repository):
    proposal, record = stage(repository, candidate())
    assert get_definition(repository) is None
    assert repository.commit_proposal(proposal.id, record)
    assert get_definition(repository) == definition()
    assert repository.get(record.id).metadata["fact_description"] == HOME
    assert repository.get_proposal(proposal.id).status == MemoryProposalStatus.APPLIED


@pytest.mark.parametrize("description,successful", [(HOME, True), (BIRTH, False)])
def test_different_projects_share_one_immutable_fact_meaning(repository, description, successful):
    first, original = stage(repository, candidate())
    assert repository.commit_proposal(first.id, original)
    second, other = stage(repository, candidate(description, scope="Project Beta"))
    assert repository.commit_proposal(second.id, other) is successful
    assert get_definition(repository) == definition()
    assert len(repository.list_records(status=MemoryStatus.ACTIVE)) == (2 if successful else 1)
    if not successful:
        conflict = repository.get_proposal(second.id)
        assert conflict.status == MemoryProposalStatus.PENDING
        assert conflict.action == MemoryAction.CONFLICT
        assert conflict.candidate.metadata["fact_description"] == BIRTH


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_concurrent_cross_scope_commits_publish_only_one_fact_meaning(tmp_path, backend):
    shared = InMemoryMemoryRepository()
    repositories = ([shared, shared] if backend == "memory" else [
        SQLiteMemoryRepository(str(tmp_path / "memory.sqlite")),
        SQLiteMemoryRepository(str(tmp_path / "memory.sqlite")),
    ])
    try:
        staged = [stage(repositories[0], candidate()),
                  stage(repositories[1], candidate(BIRTH, scope="Project Beta"))]
        gate = threading.Barrier(2)

        def commit(index):
            gate.wait(timeout=5)
            proposal, record = staged[index]
            return repositories[index].commit_proposal(proposal.id, record)

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(commit, [0, 1]))
        assert sorted(results) == [False, True]
        active = repositories[0].list_records(status=MemoryStatus.ACTIVE)
        assert len(active) == 1
        assert get_definition(repositories[0]).description == active[0].metadata["fact_description"]
        rejected = staged[results.index(False)][0]
        assert repositories[0].get_proposal(rejected.id).action == MemoryAction.CONFLICT
    finally:
        if backend == "sqlite":
            for item in repositories:
                item.close()


@pytest.mark.parametrize("action", [MemoryAction.UPDATE, MemoryAction.DUPLICATE])
def test_updates_and_duplicates_cannot_change_the_fact_definition(repository, action):
    first, original = stage(repository, candidate())
    assert repository.commit_proposal(first.id, original)
    old = repository.get(original.id)
    proposal, replacement = stage(repository, candidate(BIRTH, fact_value="London"), old, action)
    if action == MemoryAction.DUPLICATE:
        replacement = copy.deepcopy(old)
        replacement.metadata["fact_description"] = BIRTH
        options = {"duplicate_version": old.version}
    else:
        options = {"superseded_versions": {old.id: old.version}}
    assert not repository.commit_proposal(proposal.id, replacement, **options)
    assert repository.get(old.id) == old
    assert get_definition(repository) == definition()
    assert repository.get_proposal(proposal.id).status == MemoryProposalStatus.PENDING


@pytest.mark.parametrize("mutation", ["remove_description", "change_description", "change_key", "invent_description"])
def test_record_payload_cannot_bypass_its_approved_definition(repository, mutation):
    proposal, record = stage(repository, candidate(None if mutation == "invent_description" else HOME))
    if mutation == "remove_description":
        record.metadata.clear()
    elif mutation == "change_key":
        record.fact_key = "invented.city"
    else:
        record.metadata["fact_description"] = BIRTH
    assert not repository.commit_proposal(proposal.id, record)
    assert repository.get(record.id) is None
    assert get_definition(repository) is None


@pytest.mark.parametrize("terminal", ["rejected", "ignored", "unplanned", "stale"])
def test_unapplied_evidence_never_reserves_a_definition(repository, terminal):
    if terminal == "stale":
        old = MemoryRecord.from_candidate(candidate(None))
        repository.insert(old)
        proposal, record = stage(repository, candidate(), old, MemoryAction.UPDATE)
        old.version += 1
        repository.update(old)
        assert not repository.commit_proposal(proposal.id, record, superseded_versions={old.id: old.version - 1})
    else:
        item = candidate()
        proposal = MemoryProposal(
            id=item.id, candidate=item,
            action=MemoryAction.IGNORE if terminal == "ignored" else MemoryAction.ADD,
            reason="Proposed evidence.",
            status=MemoryProposalStatus.EXTRACTED if terminal == "unplanned" else MemoryProposalStatus.PENDING,
        )
        repository.save_proposal(proposal)
        result = repository.commit_proposal(
            proposal.id, MemoryRecord.from_candidate(item) if terminal == "unplanned" else None,
            rejected=terminal == "rejected",
        )
        assert result is (terminal != "unplanned")
    assert get_definition(repository) is None


def test_sqlite_record_insert_failure_rolls_back_new_definition_and_replacement(tmp_path):
    repository = SQLiteMemoryRepository(str(tmp_path / "memory.sqlite"))
    try:
        old = MemoryRecord.from_candidate(candidate(None))
        repository.insert(old)
        proposal, record = stage(repository, candidate(), old, MemoryAction.UPDATE)
        repository._conn.execute(
            "CREATE TRIGGER fail_new_fact BEFORE INSERT ON memory_records "
            "BEGIN SELECT RAISE(ABORT, 'injected insertion failure'); END"
        )
        repository._conn.commit()
        assert not repository.commit_proposal(proposal.id, record, superseded_versions={old.id: old.version})
        assert repository.get(old.id) == old
        assert repository.get(record.id) is None
        assert get_definition(repository) is None
        assert repository.get_proposal(proposal.id).status == MemoryProposalStatus.PENDING
    finally:
        repository.close()


def test_definition_namespace_user_and_kind_are_isolated(repository):
    definitions = [definition(), definition(BIRTH, namespace="other"),
                   definition(BIRTH, subject_id="bob"), definition(BIRTH, kind=MemoryKind.USER_PREFERENCE)]
    for item in definitions:
        assert repository.ensure_fact_definition(item) == item
    assert [get_definition(repository, item) for item in definitions] == definitions
    assert repository.list_fact_definitions(namespace="users", subject_id="alice", kinds={MemoryKind.USER_FACT}) == [definition()]
    assert repository.list_fact_definitions(namespace="users", subject_id="alice", kinds=set()) == []
    assert len(repository.list_fact_definitions(namespace="users", subject_id="alice")) == 2


def test_import_cannot_override_active_fact_meaning_in_another_project(repository):
    repository.insert(MemoryRecord.from_candidate(candidate(BIRTH, scope="Project Beta")))
    with pytest.raises(ValueError, match="active memory"):
        repository.ensure_fact_definition(definition())
    assert get_definition(repository) is None
    assert repository.ensure_fact_definition(definition(BIRTH)) == definition(BIRTH)
    with pytest.raises(ValueError, match="different authoritative meaning"):
        repository.ensure_fact_definition(definition())


def test_sqlite_reopen_preserves_the_authoritative_definition(tmp_path):
    path = str(tmp_path / "memory.sqlite")
    repository = SQLiteMemoryRepository(path)
    proposal, record = stage(repository, candidate())
    assert repository.commit_proposal(proposal.id, record)
    repository.close()
    reopened = SQLiteMemoryRepository(path)
    try:
        assert get_definition(reopened) == definition()
        assert reopened.get(record.id).metadata["fact_description"] == HOME
    finally:
        reopened.close()


def test_legacy_keys_and_descriptionless_records_remain_supported(repository):
    legacy_definition = definition(fact_key="home_city")
    assert repository.ensure_fact_definition(legacy_definition) == legacy_definition
    proposal, record = stage(repository, candidate(None, fact_key="old.city.key"))
    assert repository.commit_proposal(proposal.id, record)
    duplicate, _ = stage(repository, candidate(None, fact_key="old.city.key"), record, MemoryAction.DUPLICATE)
    assert repository.commit_proposal(duplicate.id, copy.deepcopy(record), duplicate_version=record.version)
    assert get_definition(repository, definition(fact_key="old.city.key")) is None


def test_legacy_duplicate_preserves_an_existing_definition_without_inventing_one(repository):
    first, record = stage(repository, candidate())
    assert repository.commit_proposal(first.id, record)
    duplicate, _ = stage(repository, candidate(None), record, MemoryAction.DUPLICATE)
    assert repository.commit_proposal(duplicate.id, copy.deepcopy(record), duplicate_version=record.version)
    assert get_definition(repository) == definition()


def test_descriptionless_evidence_with_a_different_key_cannot_reinforce_a_defined_record(repository):
    first, record = stage(repository, candidate())
    assert repository.commit_proposal(first.id, record)
    duplicate, _ = stage(repository, candidate(None, fact_key="birth.city"), record, MemoryAction.DUPLICATE)
    assert not repository.commit_proposal(duplicate.id, copy.deepcopy(record), duplicate_version=record.version)
    assert repository.get(record.id).version == record.version


def test_legacy_duplicate_cannot_remove_the_original_definition(repository):
    first, record = stage(repository, candidate())
    assert repository.commit_proposal(first.id, record)
    duplicate, _ = stage(repository, candidate(None), record, MemoryAction.DUPLICATE)
    changed = copy.deepcopy(record)
    changed.metadata.clear()
    assert not repository.commit_proposal(duplicate.id, changed, duplicate_version=record.version)
    assert repository.get(record.id).metadata["fact_description"] == HOME


@pytest.mark.parametrize("field,value", [("content", "I live in London"), ("fact_value", "London")])
@pytest.mark.parametrize("action", [MemoryAction.ADD, MemoryAction.UPDATE])
def test_defined_record_content_and_value_must_match_the_approved_evidence(repository, field, value, action):
    old = None
    if action == MemoryAction.UPDATE:
        first, old = stage(repository, candidate())
        assert repository.commit_proposal(first.id, old)
    proposal, record = stage(repository, candidate(), old, action)
    setattr(record, field, value)
    options = {"superseded_versions": {old.id: old.version}} if old is not None else {}
    assert not repository.commit_proposal(proposal.id, record, **options)
    assert repository.get(record.id) is None
    if old is not None:
        assert repository.get(old.id).status == MemoryStatus.ACTIVE
    else:
        assert get_definition(repository) is None


def test_defined_duplicate_may_keep_existing_wording_while_adding_equivalent_evidence(repository):
    first, record = stage(repository, candidate())
    assert repository.commit_proposal(first.id, record)
    repeated = candidate(content="My city of residence is Paris")
    duplicate, _ = stage(repository, repeated, record, MemoryAction.DUPLICATE)
    assert repository.commit_proposal(duplicate.id, copy.deepcopy(record), duplicate_version=record.version)
    assert repository.get(record.id).content == record.content
    assert repository.get(record.id).metadata["fact_description"] == HOME


@pytest.mark.parametrize("changes", [
    {"fact_key": ""}, {"fact_key": "Invalid.Key"}, {"description": ""},
    {"description": "x" * 301}, {"namespace": ""}, {"subject_id": "\0"},
    {"kind": MemoryKind.EPISODE},
])
def test_invalid_definitions_are_rejected_before_persistence(changes):
    with pytest.raises(ValueError):
        definition(**changes)
