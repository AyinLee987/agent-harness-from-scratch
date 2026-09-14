"""Retiring unused scores must preserve legacy evidence and memory decisions."""

from __future__ import annotations

import json
from dataclasses import asdict, fields
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from agent.llm import LLMResponse
from agent.memory import (
    MemoryAction,
    MemoryCandidate,
    MemoryEvidenceKind,
    MemoryKind,
    MemoryManager,
    MemoryProposal,
    MemoryProposalStatus,
    MemoryRecord,
    MemoryStatus,
    RunCompletedEvent,
    SQLiteMemoryRepository,
)
from agent.memory.extraction import LLMMemoryExtractor
from agent.memory.models import utc_now
from agent.memory.policy import ExplicitRequestMemoryExtractor


class Embeddings:
    model_id = "test:score-cleanup"
    dimension = 2

    def embed_query(self, text: str) -> List[float]:
        return [1.0, 0.0]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [[1.0, 0.0] for _ in texts]


class ExtractionLLM:
    def __init__(self, payload: Any) -> None:
        self.payload = payload

    def chat(self, messages: List[Dict[str, Any]], tools: Optional[list] = None) -> LLMResponse:
        content = self.payload if isinstance(self.payload, str) else json.dumps(self.payload)
        return LLMResponse(content=content)


def _candidate(value: str = "Paris", *, days: int = 0, **changes: Any) -> MemoryCandidate:
    values = {
        "content": f"I live in {value}.",
        "kind": MemoryKind.USER_FACT,
        "fact_key": "location.current_city",
        "fact_value": value,
        "source_type": "user_message",
        "explicit_user_request": True,
        "evidence_kind": MemoryEvidenceKind.USER_STATED,
        "observed_at": utc_now() + timedelta(days=days),
    }
    values.update(changes)
    return MemoryCandidate(**values)


def _metadata() -> Dict[str, Any]:
    return {
        "confidence": "a user-defined metadata label",
        "importance": {"meaning": "not a memory score"},
        "nested": [{"confidence": 0.2, "importance": 0.9}],
    }


def _assert_no_scores(value: Dict[str, Any]) -> None:
    assert "confidence" not in value
    assert "importance" not in value


def _raw_payload(repository: SQLiteMemoryRepository, kind: str, item_id: str) -> Dict[str, Any]:
    table, column = {
        "record": ("memory_records", "record_json"),
        "proposal": ("memory_proposals", "proposal_json"),
    }[kind]
    row = repository._conn.execute(
        f"SELECT {column} FROM {table} WHERE id=?", (item_id,),
    ).fetchone()
    assert row is not None
    return json.loads(row[0])


def _put_legacy_scores(
    repository: SQLiteMemoryRepository, kind: str, item_id: str, *, importance: float = 0.7,
    extra_field: Optional[str] = None,
) -> None:
    table, column = {
        "record": ("memory_records", "record_json"),
        "proposal": ("memory_proposals", "proposal_json"),
    }[kind]
    payload = _raw_payload(repository, kind, item_id)
    target = payload if kind == "record" else payload["candidate"]
    target.update(confidence=1.0, importance=importance)
    if extra_field is not None:
        target[extra_field] = "unexpected schema field"
    repository._conn.execute(
        f"UPDATE {table} SET {column}=? WHERE id=?", (json.dumps(payload), item_id),
    )
    repository._conn.commit()


@pytest.mark.parametrize("record", [False, True])
def test_public_memory_dataclasses_have_no_retired_scores(record: bool) -> None:
    candidate = _candidate()
    value = MemoryRecord.from_candidate(candidate) if record else candidate
    assert {"confidence", "importance"}.isdisjoint(field.name for field in fields(value))
    _assert_no_scores(asdict(value))
    assert not hasattr(value, "confidence")
    assert not hasattr(value, "importance")
    assert value.evidence_kind == MemoryEvidenceKind.USER_STATED


@pytest.mark.parametrize("mode", ["structured", "fallback", "explicit", "inferred"])
def test_all_extraction_paths_stop_inventing_fixed_scores(mode: str) -> None:
    item = {
        "content": "I live in Paris", "kind": "user_fact",
        "fact_key": "location.current_city", "fact_value": "Paris",
        "scope": "global", "source_quote": "I live in Paris",
        "evidence_kind": "inferred" if mode == "inferred" else "user_stated",
        "temporal_scope": "current",
    }
    event = RunCompletedEvent(
        run_id="score-cleanup", task="Remember I live in Paris", answer="Understood.",
        success=True, stop_reason="answered",
    )
    if mode == "explicit":
        candidates = ExplicitRequestMemoryExtractor().extract(event)
    else:
        if mode == "inferred":
            event.task = "I live in Paris"
        payload = "invalid JSON" if mode == "fallback" else {"candidates": [item]}
        candidates = LLMMemoryExtractor(
            ExtractionLLM(payload), explicit_only=mode != "inferred",
        ).extract(event)
    assert len(candidates) == 1
    _assert_no_scores(asdict(candidates[0]))
    if mode == "inferred":
        assert candidates[0].evidence_kind == MemoryEvidenceKind.INFERRED
    if mode == "fallback":
        assert candidates[0].metadata["extraction_fallback"] is True


def test_new_sqlite_records_and_proposals_omit_scores_but_keep_metadata(tmp_path: Path) -> None:
    repository = SQLiteMemoryRepository(str(tmp_path / "memory.sqlite"))
    try:
        candidate = _candidate(metadata=_metadata())
        record = MemoryManager(Embeddings(), repository=repository).store_candidate(candidate)
        assert record is not None
        raw_record = _raw_payload(repository, "record", record.id)
        raw_proposal = _raw_payload(repository, "proposal", candidate.id)
        _assert_no_scores(raw_record)
        _assert_no_scores(raw_proposal["candidate"])
        assert raw_record["metadata"] == raw_proposal["candidate"]["metadata"] == _metadata()
        assert raw_proposal["status"] == "applied"
        assert record.evidence_ids == [candidate.id]
    finally:
        repository.close()


@pytest.mark.parametrize("status", list(MemoryStatus))
def test_legacy_record_scores_are_ignored_in_every_lifecycle_state_after_reopen(
    tmp_path: Path, status: MemoryStatus,
) -> None:
    path = str(tmp_path / "memory.sqlite")
    repository = SQLiteMemoryRepository(path)
    record = MemoryRecord.from_candidate(_candidate(metadata=_metadata()))
    record.status = status
    try:
        repository.insert(record)
        _put_legacy_scores(repository, "record", record.id)
    finally:
        repository.close()
    reopened = SQLiteMemoryRepository(path)
    try:
        assert reopened.get(record.id) == record
        assert reopened.list_records(status=status) == [record]
        _assert_no_scores(asdict(reopened.get(record.id)))
        assert reopened.get(record.id).metadata == _metadata()
        # Backward-compatible reads do not rewrite a backup as a side effect.
        assert _raw_payload(reopened, "record", record.id)["confidence"] == 1.0
    finally:
        reopened.close()


@pytest.mark.parametrize("status", list(MemoryProposalStatus))
def test_legacy_candidate_scores_are_ignored_in_every_proposal_state_after_reopen(
    tmp_path: Path, status: MemoryProposalStatus,
) -> None:
    path = str(tmp_path / "memory.sqlite")
    repository = SQLiteMemoryRepository(path)
    candidate = _candidate(metadata=_metadata())
    proposal = MemoryProposal(
        id=candidate.id, candidate=candidate, action=MemoryAction.ADD,
        reason="Original evidence remains available.", status=status,
    )
    try:
        repository.save_proposal(proposal)
        _put_legacy_scores(repository, "proposal", proposal.id)
    finally:
        repository.close()
    reopened = SQLiteMemoryRepository(path)
    try:
        loaded = reopened.get_proposal(proposal.id)
        assert loaded == proposal
        assert reopened.list_proposals(status=status) == [proposal]
        _assert_no_scores(asdict(loaded.candidate))
        assert loaded.candidate.metadata == _metadata()
        assert _raw_payload(reopened, "proposal", proposal.id)["candidate"]["importance"] == 0.7
    finally:
        reopened.close()


@pytest.mark.parametrize("kind", ["record", "proposal"])
def test_legacy_score_compatibility_does_not_silently_ignore_other_schema_fields(
    tmp_path: Path, kind: str,
) -> None:
    repository = SQLiteMemoryRepository(str(tmp_path / "memory.sqlite"))
    try:
        candidate = _candidate()
        record = MemoryManager(Embeddings(), repository=repository).store_candidate(candidate)
        assert record is not None
        item_id = record.id if kind == "record" else candidate.id
        _put_legacy_scores(repository, kind, item_id, extra_field="unrecognized_memory_field")
        with pytest.raises(TypeError, match="unrecognized_memory_field"):
            if kind == "record":
                repository.get(item_id)
            else:
                repository.get_proposal(item_id)
    finally:
        repository.close()


@pytest.mark.parametrize("operation", [
    "duplicate", "update", "keep_existing", "use_candidate",
    "resume_add", "resume_duplicate", "resume_update",
])
def test_legacy_evidence_can_still_be_merged_resolved_and_resumed_without_scores(
    tmp_path: Path, operation: str,
) -> None:
    path = str(tmp_path / "memory.sqlite")
    repository = SQLiteMemoryRepository(path)
    manager = MemoryManager(Embeddings(), repository=repository)
    old = None
    try:
        if operation != "resume_add":
            old = manager.store_candidate(_candidate("London", days=-2, metadata=_metadata()))
            assert old is not None
            _put_legacy_scores(repository, "record", old.id)
            _put_legacy_scores(repository, "proposal", old.evidence_ids[0])
        value = "London" if operation.endswith("duplicate") else "Paris"
        candidate = _candidate(value, metadata=_metadata())
        if operation in {"keep_existing", "use_candidate"}:
            candidate.observed_at = utc_now() - timedelta(days=3)
            assert manager.store_candidate(candidate) is None
            assert repository.get_proposal(candidate.id).status == MemoryProposalStatus.PENDING
            _put_legacy_scores(repository, "proposal", candidate.id)
        elif operation.startswith("resume_"):
            repository.save_proposal(MemoryProposal(
                id=candidate.id, candidate=candidate, action=MemoryAction.CONFLICT,
                reason="Approved before the old process stopped.",
                status=MemoryProposalStatus.EXTRACTED,
            ))
            _put_legacy_scores(repository, "proposal", candidate.id)
    finally:
        repository.close()
    reopened = SQLiteMemoryRepository(path)
    try:
        restarted = MemoryManager(Embeddings(), repository=reopened)
        if operation in {"keep_existing", "use_candidate"}:
            result = restarted.resolve_conflict(candidate.id, operation)
        elif operation.startswith("resume_"):
            resumed = restarted.resume_consolidation()
            assert len(resumed) == 1
            result = resumed[0]
        else:
            result = restarted.store_candidate(candidate)
        resolved = reopened.get_proposal(candidate.id)
        expected_status = (MemoryProposalStatus.REJECTED if operation == "keep_existing"
                           else MemoryProposalStatus.APPLIED)
        assert resolved.status == expected_status
        assert resolved.candidate.metadata == _metadata()
        _assert_no_scores(_raw_payload(reopened, "proposal", candidate.id)["candidate"])
        if operation == "keep_existing":
            assert result is None
            assert reopened.get(old.id).status == MemoryStatus.ACTIVE
        else:
            assert result is not None
            assert result.fact_value == value
            assert result.metadata == _metadata()
            assert candidate.id in result.evidence_ids
            _assert_no_scores(_raw_payload(reopened, "record", result.id))
            if operation.endswith("duplicate"):
                assert result.id == old.id
                assert result.version == old.version + 1
            elif old is not None:
                assert result.supersedes_id == old.id
                assert reopened.get(old.id).status == MemoryStatus.SUPERSEDED
            assert len(reopened.list_records(status=MemoryStatus.ACTIVE)) == 1
    finally:
        reopened.close()


def test_summary_prioritizes_pinned_then_newest_without_legacy_importance(tmp_path: Path) -> None:
    path = str(tmp_path / "memory.sqlite")
    repository = SQLiteMemoryRepository(path)
    records = [
        MemoryRecord.from_candidate(_candidate("Old", days=-5, fact_key="profile.old")),
        MemoryRecord.from_candidate(_candidate("New", days=-1, fact_key="profile.new")),
        MemoryRecord.from_candidate(_candidate("Pinned", days=-10, fact_key="profile.pinned", pinned=True)),
    ]
    try:
        for record, importance in zip(records, [1.0, 0.0, 0.0]):
            repository.insert(record)
            _put_legacy_scores(repository, "record", record.id, importance=importance)
    finally:
        repository.close()
    reopened = SQLiteMemoryRepository(path)
    try:
        manager = MemoryManager(Embeddings(), repository=reopened)
        summary = manager.memory_summary()
        assert summary.index(records[2].id) < summary.index(records[1].id) < summary.index(records[0].id)
        assert records[2].id in manager.memory_summary(limit=1)
        assert records[0].id not in manager.memory_summary(limit=2)
        assert "confidence" not in summary and "importance" not in summary
    finally:
        reopened.close()
