"""Authoritative memory repositories; vector indexes are derived data."""

from __future__ import annotations

import copy
import json
import sqlite3
import threading
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Set, Tuple

from ..execution_control import check_execution_control, execution_lock
from .definitions import (
    MemoryDefinitionStore, MemoryFactDefinition, validate_definition_identity, validate_definition_scope,
)
from .models import (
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


class MemoryRepository(MemoryDefinitionStore, Protocol):
    def insert(self, record: MemoryRecord) -> None:
        ...

    def get(self, record_id: str) -> Optional[MemoryRecord]:
        ...

    def update(self, record: MemoryRecord) -> None:
        ...

    def touch_if_active(
        self, record_id: str, *, accessed_at: datetime
    ) -> Optional[MemoryRecord]:
        ...

    def update_embedding_if_active(
        self, record_id: str, *, model_id: str, dimension: int
    ) -> Optional[MemoryRecord]:
        ...

    def list_records(
        self,
        *,
        namespace: Optional[str] = None,
        subject_id: Optional[str] = None,
        status: Optional[MemoryStatus] = None,
    ) -> List[MemoryRecord]:
        ...

    def find_active_by_hash(self, content_hash: str) -> Optional[MemoryRecord]:
        ...

    def delete_physical(self, record_id: str) -> bool:
        ...

    def save_proposal(self, proposal: MemoryProposal) -> MemoryProposal:
        ...

    def get_proposal(self, proposal_id: str) -> Optional[MemoryProposal]:
        ...

    def plan_proposal(
        self,
        proposal_id: str,
        *,
        action: MemoryAction,
        reason: str,
        related_record_ids: List[str],
        expected_versions: Dict[str, int],
    ) -> Optional[MemoryProposal]:
        ...

    def list_proposals(
        self,
        *,
        namespace: Optional[str] = None,
        subject_id: Optional[str] = None,
        status: Optional[MemoryProposalStatus] = None,
    ) -> List[MemoryProposal]:
        ...

    def commit_proposal(
        self,
        proposal_id: str,
        record: Optional[MemoryRecord],
        *,
        superseded_versions: Optional[Dict[str, int]] = None,
        duplicate_version: Optional[int] = None,
        rejected: bool = False,
    ) -> bool:
        ...


class InMemoryMemoryRepository:
    def __init__(self) -> None:
        self._records: Dict[str, MemoryRecord] = {}
        self._proposals: Dict[str, MemoryProposal] = {}
        self._definitions: Dict[tuple, MemoryFactDefinition] = {}
        self._lock = threading.RLock()

    def get_fact_definition(
        self, *, namespace: str, subject_id: str, kind: MemoryKind, fact_key: str,
    ) -> Optional[MemoryFactDefinition]:
        validate_definition_identity(namespace, subject_id, kind, fact_key)
        with execution_lock(self._lock):
            return self._definitions.get((namespace, subject_id, kind, fact_key))

    def list_fact_definitions(
        self, *, namespace: str, subject_id: str,
        kinds: Optional[Set[MemoryKind]] = None,
    ) -> List[MemoryFactDefinition]:
        validate_definition_scope(namespace, subject_id, kinds)
        with execution_lock(self._lock):
            definitions = []
            for item in self._definitions.values():
                check_execution_control()
                if (item.namespace == namespace and item.subject_id == subject_id
                        and (kinds is None or item.kind in kinds)):
                    definitions.append(item)
            return sorted(definitions, key=lambda item: (item.kind.value, item.fact_key))

    def ensure_fact_definition(self, definition: MemoryFactDefinition) -> MemoryFactDefinition:
        _validate_definition(definition)
        identity = _definition_identity(definition)
        with execution_lock(self._lock):
            existing = self._definitions.get(identity)
            _check_definition_meaning(definition, existing, self._records)
            self._definitions.setdefault(identity, definition)
            return self._definitions[identity]

    def insert(self, record: MemoryRecord) -> None:
        with self._lock:
            if record.id in self._records:
                raise ValueError(f"Duplicate memory id {record.id!r}.")
            self._records[record.id] = copy.deepcopy(record)

    def get(self, record_id: str) -> Optional[MemoryRecord]:
        with self._lock:
            record = self._records.get(record_id)
            return copy.deepcopy(record) if record is not None else None

    def update(self, record: MemoryRecord) -> None:
        with self._lock:
            if record.id not in self._records:
                raise KeyError(record.id)
            self._records[record.id] = copy.deepcopy(record)

    def touch_if_active(
        self, record_id: str, *, accessed_at: datetime
    ) -> Optional[MemoryRecord]:
        """Stamp the access time, but only while the record is still ACTIVE.

        Returns the updated record, or ``None`` if it is gone or no longer
        active -- in which case the caller must drop it from the results.

        Two problems with the ``get()`` / mutate / ``update()`` this
        replaces. It was a read-modify-write of the *whole* record, so a
        tombstone landing between the read and the write was overwritten by
        the stale snapshot and the deleted memory came back ACTIVE. And it
        rewrote every field to change one, so a ten-hit recall cost ten
        full-row writes. See BUGS.md #13.
        """

        with execution_lock(self._lock):
            record = self._records.get(record_id)
            if record is None or record.status != MemoryStatus.ACTIVE:
                return None
            record.last_accessed_at = accessed_at
            return copy.deepcopy(record)

    def update_embedding_if_active(
        self, record_id: str, *, model_id: str, dimension: int
    ) -> Optional[MemoryRecord]:
        with self._lock:
            record = self._records.get(record_id)
            if record is None or record.status != MemoryStatus.ACTIVE:
                return None
            record.embedding_model = model_id
            record.embedding_dimension = dimension
            return copy.deepcopy(record)

    def list_records(
        self,
        *,
        namespace: Optional[str] = None,
        subject_id: Optional[str] = None,
        status: Optional[MemoryStatus] = None,
    ) -> List[MemoryRecord]:
        with self._lock:
            records = list(self._records.values())
            if namespace is not None:
                records = [item for item in records if item.namespace == namespace]
            if subject_id is not None:
                records = [item for item in records if item.subject_id == subject_id]
            if status is not None:
                records = [item for item in records if item.status == status]
            records.sort(key=lambda item: item.created_at, reverse=True)
            return copy.deepcopy(records)

    def find_active_by_hash(self, content_hash: str) -> Optional[MemoryRecord]:
        with self._lock:
            for record in self._records.values():
                if record.content_hash == content_hash and record.status == MemoryStatus.ACTIVE:
                    return copy.deepcopy(record)
        return None

    def delete_physical(self, record_id: str) -> bool:
        with self._lock:
            record = self._records.get(record_id)
            if record is None:
                return False
            proposal_ids = _proposal_ids_to_purge(
                record, list(self._proposals.values()), list(self._records.values()),
            )
            del self._records[record_id]
            for proposal_id in proposal_ids:
                del self._proposals[proposal_id]
            return True

    def save_proposal(self, proposal: MemoryProposal) -> MemoryProposal:
        with self._lock:
            if proposal.id not in self._proposals:
                self._proposals[proposal.id] = copy.deepcopy(proposal)
            return copy.deepcopy(self._proposals[proposal.id])

    def get_proposal(self, proposal_id: str) -> Optional[MemoryProposal]:
        with self._lock:
            return copy.deepcopy(self._proposals.get(proposal_id))

    def plan_proposal(
        self,
        proposal_id: str,
        *,
        action: MemoryAction,
        reason: str,
        related_record_ids: List[str],
        expected_versions: Dict[str, int],
    ) -> Optional[MemoryProposal]:
        with self._lock:
            proposal = self._proposals.get(proposal_id)
            if proposal is None or proposal.status != MemoryProposalStatus.EXTRACTED:
                return None
            planned = copy.deepcopy(proposal)
            planned.action = action
            planned.reason = reason
            planned.related_record_ids = list(related_record_ids)
            planned.expected_versions = dict(expected_versions)
            planned.status = MemoryProposalStatus.PENDING
            self._proposals[proposal_id] = planned
            return copy.deepcopy(planned)

    def list_proposals(
        self,
        *,
        namespace: Optional[str] = None,
        subject_id: Optional[str] = None,
        status: Optional[MemoryProposalStatus] = None,
    ) -> List[MemoryProposal]:
        with self._lock:
            proposals = [
                item for item in self._proposals.values()
                if (namespace is None or item.candidate.namespace == namespace)
                and (subject_id is None or item.candidate.subject_id == subject_id)
                and (status is None or item.status == status)
            ]
            proposals.sort(key=lambda item: (item.created_at, item.id), reverse=True)
            return copy.deepcopy(proposals)

    def commit_proposal(
        self,
        proposal_id: str,
        record: Optional[MemoryRecord],
        *,
        superseded_versions: Optional[Dict[str, int]] = None,
        duplicate_version: Optional[int] = None,
        rejected: bool = False,
    ) -> bool:
        with self._lock:
            proposal = self._proposals.get(proposal_id)
            if proposal is None:
                return False
            prepared = _prepare_proposal_commit(
                proposal, record, self._records,
                superseded_versions=superseded_versions,
                duplicate_version=duplicate_version,
                rejected=rejected,
            )
            if prepared is None:
                return False
            resolved, records = prepared
            try:
                definition = _prepare_definition_commit(
                    proposal, record, self._records, duplicate_version=duplicate_version,
                )
                if definition is not None:
                    _check_definition_meaning(
                        definition, self._definitions.get(_definition_identity(definition)), self._records,
                    )
            except ValueError:
                self._proposals[proposal_id] = _definition_conflict(proposal)
                return False
            if definition is not None:
                self._definitions.setdefault(_definition_identity(definition), definition)
            for item in records:
                self._records[item.id] = item
            self._proposals[proposal_id] = resolved
            return True


class SQLiteMemoryRepository:
    """SQLite source of truth using a version-tolerant JSON record payload.

    Recall checks cancellation while waiting for the shared Python lock.
    In-flight native I/O retains SQLite's finite busy timeout; its worker
    remains occupied until the operation returns and checks run control.
    """

    def __init__(self, db_path: str) -> None:
        if db_path == ":memory:":
            self.db_path = db_path
        else:
            path = Path(db_path).expanduser().resolve()
            path.parent.mkdir(parents=True, exist_ok=True)
            self.db_path = str(path)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_records (
                    id TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL,
                    subject_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    status TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    record_json TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memory_scope "
                "ON memory_records(namespace, subject_id, status)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memory_hash "
                "ON memory_records(content_hash, status)"
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_proposals (
                    id TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL,
                    subject_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    proposal_json TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memory_proposal_scope "
                "ON memory_proposals(namespace, subject_id, status)"
            )
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS memory_fact_definitions ("
                "namespace TEXT NOT NULL, subject_id TEXT NOT NULL, kind TEXT NOT NULL, "
                "fact_key TEXT NOT NULL, definition_json TEXT NOT NULL, "
                "PRIMARY KEY(namespace, subject_id, kind, fact_key))"
            )
            self._conn.commit()

    def get_fact_definition(
        self, *, namespace: str, subject_id: str, kind: MemoryKind, fact_key: str,
    ) -> Optional[MemoryFactDefinition]:
        validate_definition_identity(namespace, subject_id, kind, fact_key)
        with execution_lock(self._lock):
            row = self._conn.execute(
                "SELECT definition_json FROM memory_fact_definitions "
                "WHERE namespace=? AND subject_id=? AND kind=? AND fact_key=?",
                (namespace, subject_id, kind.value, fact_key),
            ).fetchone()
            return _decode_definition(row[0]) if row else None

    def list_fact_definitions(
        self, *, namespace: str, subject_id: str,
        kinds: Optional[Set[MemoryKind]] = None,
    ) -> List[MemoryFactDefinition]:
        validate_definition_scope(namespace, subject_id, kinds)
        parameters = [namespace, subject_id]
        query = "SELECT definition_json FROM memory_fact_definitions WHERE namespace=? AND subject_id=?"
        if kinds is not None:
            if not kinds:
                return []
            query += " AND kind IN (" + ",".join("?" for _ in kinds) + ")"
            parameters.extend(kind.value for kind in sorted(kinds, key=lambda item: item.value))
        query += " ORDER BY kind, fact_key"
        with execution_lock(self._lock):
            definitions = []
            for row in self._conn.execute(query, parameters):
                check_execution_control()
                definitions.append(_decode_definition(row[0]))
            return definitions

    def ensure_fact_definition(self, definition: MemoryFactDefinition) -> MemoryFactDefinition:
        _validate_definition(definition)
        with execution_lock(self._lock):
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                existing = self.get_fact_definition(
                    namespace=definition.namespace, subject_id=definition.subject_id,
                    kind=definition.kind, fact_key=definition.fact_key,
                )
                current = {
                    item.id: item for item in (
                        self._decode(row[0]) for row in self._conn.execute(
                            "SELECT record_json FROM memory_records "
                            "WHERE namespace=? AND subject_id=? AND kind=? AND status=?",
                            (definition.namespace, definition.subject_id, definition.kind.value, MemoryStatus.ACTIVE.value),
                        )
                    )
                }
                _check_definition_meaning(definition, existing, current)
                self._insert_definition(definition)
                self._conn.commit()
                return existing or definition
            except BaseException:
                self._conn.rollback()
                raise

    def _insert_definition(self, definition: MemoryFactDefinition) -> None:
        self._conn.execute(
            "INSERT INTO memory_fact_definitions VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(namespace, subject_id, kind, fact_key) DO NOTHING",
            (definition.namespace, definition.subject_id, definition.kind.value,
             definition.fact_key, json.dumps(asdict(definition), ensure_ascii=False)),
        )

    def insert(self, record: MemoryRecord) -> None:
        values = self._values(record)
        with self._lock:
            self._conn.execute(
                "INSERT INTO memory_records VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                values,
            )
            self._conn.commit()

    def get(self, record_id: str) -> Optional[MemoryRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT record_json FROM memory_records WHERE id = ?", (record_id,)
            ).fetchone()
        return self._decode(row["record_json"]) if row else None

    def update(self, record: MemoryRecord) -> None:
        values = self._values(record)
        with self._lock:
            cursor = self._conn.execute(
                """
                UPDATE memory_records SET
                    namespace=?, subject_id=?, kind=?, status=?, content_hash=?,
                    created_at=?, updated_at=?, record_json=?
                WHERE id=?
                """,
                values[1:] + values[:1],
            )
            if cursor.rowcount == 0:
                raise KeyError(record.id)
            self._conn.commit()

    def touch_if_active(
        self, record_id: str, *, accessed_at: datetime
    ) -> Optional[MemoryRecord]:
        """Stamp the access time only while the record is still ACTIVE.

        The ``status=?`` predicate is what makes this safe: a tombstone
        that commits first leaves this UPDATE matching zero rows, so the
        stale row is never written back. See
        :meth:`InMemoryMemoryRepository.touch_if_active` and BUGS.md #13.
        """

        stamp = accessed_at.isoformat()
        with execution_lock(self._lock):
            check_execution_control()
            try:
                cursor = self._conn.execute(
                    "UPDATE memory_records "
                    "SET record_json=json_set(record_json, '$.last_accessed_at', ?) "
                    "WHERE id=? AND status=?",
                    (stamp, record_id, MemoryStatus.ACTIVE.value),
                )
                row = None
                if cursor.rowcount:
                    row = self._conn.execute(
                        "SELECT record_json FROM memory_records WHERE id=?", (record_id,)
                    ).fetchone()
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise
            check_execution_control()
            return self._decode(row["record_json"]) if row else None

    def update_embedding_if_active(
        self, record_id: str, *, model_id: str, dimension: int
    ) -> Optional[MemoryRecord]:
        with self._lock:
            try:
                cursor = self._conn.execute(
                    "UPDATE memory_records SET record_json=json_set(record_json, "
                    "'$.embedding_model', ?, '$.embedding_dimension', ?) "
                    "WHERE id=? AND status=?",
                    (model_id, dimension, record_id, MemoryStatus.ACTIVE.value),
                )
                row = None
                if cursor.rowcount:
                    row = self._conn.execute(
                        "SELECT record_json FROM memory_records WHERE id=?", (record_id,)
                    ).fetchone()
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise
            return self._decode(row["record_json"]) if row else None

    def list_records(
        self,
        *,
        namespace: Optional[str] = None,
        subject_id: Optional[str] = None,
        status: Optional[MemoryStatus] = None,
    ) -> List[MemoryRecord]:
        clauses: List[str] = []
        params: List[str] = []
        if namespace is not None:
            clauses.append("namespace = ?")
            params.append(namespace)
        if subject_id is not None:
            clauses.append("subject_id = ?")
            params.append(subject_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status.value)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                f"SELECT record_json FROM memory_records{where} ORDER BY created_at DESC",
                params,
            ).fetchall()
        return [self._decode(row["record_json"]) for row in rows]

    def find_active_by_hash(self, content_hash: str) -> Optional[MemoryRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT record_json FROM memory_records "
                "WHERE content_hash = ? AND status = ? LIMIT 1",
                (content_hash, MemoryStatus.ACTIVE.value),
            ).fetchone()
        return self._decode(row["record_json"]) if row else None

    def delete_physical(self, record_id: str) -> bool:
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                row = self._conn.execute(
                    "SELECT record_json FROM memory_records WHERE id=?", (record_id,)
                ).fetchone()
                if row is None:
                    self._conn.rollback()
                    return False
                record = self._decode(row["record_json"])
                proposals = [
                    _decode_proposal(row["proposal_json"])
                    for row in self._conn.execute("SELECT proposal_json FROM memory_proposals")
                ]
                current = [
                    self._decode(row["record_json"])
                    for row in self._conn.execute(
                        "SELECT record_json FROM memory_records WHERE status=?",
                        (MemoryStatus.ACTIVE.value,),
                    )
                ]
                proposal_ids = _proposal_ids_to_purge(record, proposals, current)
                self._conn.execute("DELETE FROM memory_records WHERE id=?", (record_id,))
                self._conn.executemany(
                    "DELETE FROM memory_proposals WHERE id=?",
                    [(proposal_id,) for proposal_id in proposal_ids],
                )
                self._conn.commit()
                return True
            except BaseException:
                self._conn.rollback()
                raise

    def save_proposal(self, proposal: MemoryProposal) -> MemoryProposal:
        payload = json.dumps(_proposal_to_dict(proposal), ensure_ascii=False)
        with self._lock:
            try:
                self._conn.execute(
                    "INSERT OR IGNORE INTO memory_proposals "
                    "(id, namespace, subject_id, status, created_at, proposal_json) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        proposal.id, proposal.candidate.namespace, proposal.candidate.subject_id,
                        proposal.status.value, proposal.created_at.isoformat(), payload,
                    ),
                )
                row = self._conn.execute(
                    "SELECT proposal_json FROM memory_proposals WHERE id=?", (proposal.id,)
                ).fetchone()
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise
        return _decode_proposal(row["proposal_json"])

    def get_proposal(self, proposal_id: str) -> Optional[MemoryProposal]:
        with self._lock:
            row = self._conn.execute(
                "SELECT proposal_json FROM memory_proposals WHERE id=?", (proposal_id,)
            ).fetchone()
        return _decode_proposal(row["proposal_json"]) if row else None

    def plan_proposal(
        self,
        proposal_id: str,
        *,
        action: MemoryAction,
        reason: str,
        related_record_ids: List[str],
        expected_versions: Dict[str, int],
    ) -> Optional[MemoryProposal]:
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                row = self._conn.execute(
                    "SELECT proposal_json FROM memory_proposals WHERE id=?", (proposal_id,)
                ).fetchone()
                if row is None:
                    self._conn.rollback()
                    return None
                planned = _decode_proposal(row["proposal_json"])
                if planned.status != MemoryProposalStatus.EXTRACTED:
                    self._conn.rollback()
                    return None
                planned.action = action
                planned.reason = reason
                planned.related_record_ids = list(related_record_ids)
                planned.expected_versions = dict(expected_versions)
                planned.status = MemoryProposalStatus.PENDING
                self._conn.execute(
                    "UPDATE memory_proposals SET status=?, proposal_json=? WHERE id=?",
                    (planned.status.value, json.dumps(_proposal_to_dict(planned), ensure_ascii=False),
                     proposal_id),
                )
                self._conn.commit()
                return planned
            except BaseException:
                self._conn.rollback()
                raise

    def list_proposals(
        self,
        *,
        namespace: Optional[str] = None,
        subject_id: Optional[str] = None,
        status: Optional[MemoryProposalStatus] = None,
    ) -> List[MemoryProposal]:
        clauses: List[str] = []
        params: List[str] = []
        for column, value in (
            ("namespace", namespace), ("subject_id", subject_id),
            ("status", status.value if status is not None else None),
        ):
            if value is not None:
                clauses.append(f"{column}=?")
                params.append(value)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        with self._lock:
            rows = self._conn.execute(
                "SELECT proposal_json FROM memory_proposals" + where
                + " ORDER BY created_at DESC, id DESC", params,
            ).fetchall()
        return [_decode_proposal(row["proposal_json"]) for row in rows]

    def commit_proposal(
        self,
        proposal_id: str,
        record: Optional[MemoryRecord],
        *,
        superseded_versions: Optional[Dict[str, int]] = None,
        duplicate_version: Optional[int] = None,
        rejected: bool = False,
    ) -> bool:
        """Commit a proposal and its current records under one database write lock."""

        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                row = self._conn.execute(
                    "SELECT proposal_json FROM memory_proposals WHERE id=?", (proposal_id,)
                ).fetchone()
                if row is None:
                    self._conn.rollback()
                    return False
                proposal = _decode_proposal(row["proposal_json"])
                rows = self._conn.execute(
                    "SELECT record_json FROM memory_records WHERE namespace=? AND subject_id=?",
                    (proposal.candidate.namespace, proposal.candidate.subject_id),
                ).fetchall()
                current = {item.id: item for item in (self._decode(row["record_json"]) for row in rows)}
                prepared = _prepare_proposal_commit(
                    proposal, record, current,
                    superseded_versions=superseded_versions,
                    duplicate_version=duplicate_version,
                    rejected=rejected,
                )
                if prepared is None:
                    self._conn.rollback()
                    return False
                resolved, records = prepared
                try:
                    definition = _prepare_definition_commit(
                        proposal, record, current, duplicate_version=duplicate_version,
                    )
                    if definition is not None:
                        existing_definition = self.get_fact_definition(
                            namespace=definition.namespace, subject_id=definition.subject_id,
                            kind=definition.kind, fact_key=definition.fact_key,
                        )
                        _check_definition_meaning(definition, existing_definition, current)
                except ValueError:
                    conflict = _definition_conflict(proposal)
                    self._conn.execute(
                        "UPDATE memory_proposals SET proposal_json=? WHERE id=?",
                        (json.dumps(_proposal_to_dict(conflict), ensure_ascii=False), proposal_id),
                    )
                    self._conn.commit()
                    return False
                if definition is not None:
                    self._insert_definition(definition)
                for item in records:
                    values = self._values(item)
                    if item.id in current:
                        self._conn.execute(
                            "UPDATE memory_records SET "
                            "namespace=?, subject_id=?, kind=?, status=?, content_hash=?, "
                            "created_at=?, updated_at=?, record_json=? WHERE id=?",
                            values[1:] + values[:1],
                        )
                    else:
                        self._conn.execute(
                            "INSERT INTO memory_records VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            values,
                        )
                self._conn.execute(
                    "UPDATE memory_proposals SET status=?, proposal_json=? WHERE id=?",
                    (resolved.status.value, json.dumps(_proposal_to_dict(resolved), ensure_ascii=False),
                     proposal_id),
                )
                self._conn.commit()
                return True
            except sqlite3.IntegrityError:
                self._conn.rollback()
                return False
            except BaseException:
                self._conn.rollback()
                raise

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _values(record: MemoryRecord) -> tuple:
        return (
            record.id,
            record.namespace,
            record.subject_id,
            record.kind.value,
            record.status.value,
            record.content_hash,
            record.created_at.isoformat(),
            record.updated_at.isoformat(),
            json.dumps(_record_to_dict(record), ensure_ascii=False),
        )

    @staticmethod
    def _decode(payload: str) -> MemoryRecord:
        data = json.loads(payload)
        # Old databases and restored backups still contain the retired scores.
        data.pop("confidence", None)
        data.pop("importance", None)
        data.setdefault("observed_at", data.get("created_at"))
        for name in (
            "created_at",
            "updated_at",
            "last_accessed_at",
            "expires_at",
            "review_at",
            "deleted_at",
            "observed_at",
        ):
            if data.get(name):
                data[name] = datetime.fromisoformat(data[name])
        data["kind"] = MemoryKind(data["kind"])
        data["status"] = MemoryStatus(data["status"])
        data["retention_policy"] = RetentionPolicy(data["retention_policy"])
        data["sensitivity"] = Sensitivity(data["sensitivity"])
        data["evidence_kind"] = MemoryEvidenceKind(data.get("evidence_kind", "unverified"))
        return MemoryRecord(**data)


def _record_to_dict(record: MemoryRecord) -> dict:
    data = asdict(record)
    for name in ("kind", "status", "retention_policy", "sensitivity", "evidence_kind"):
        data[name] = getattr(record, name).value
    for name in (
        "created_at",
        "updated_at",
        "last_accessed_at",
        "expires_at",
        "review_at",
        "deleted_at",
        "observed_at",
    ):
        value = getattr(record, name)
        data[name] = value.isoformat() if value is not None else None
    return data


def _proposal_to_dict(proposal: MemoryProposal) -> dict:
    data = asdict(proposal)
    data["action"] = proposal.action.value
    data["status"] = proposal.status.value
    data["created_at"] = proposal.created_at.isoformat()
    data["resolved_at"] = proposal.resolved_at.isoformat() if proposal.resolved_at else None
    candidate = data["candidate"]
    for name in ("kind", "retention_policy", "sensitivity", "evidence_kind"):
        candidate[name] = getattr(proposal.candidate, name).value
    for name in ("expires_at", "review_at", "observed_at"):
        value = getattr(proposal.candidate, name)
        candidate[name] = value.isoformat() if value is not None else None
    return data


def _decode_proposal(payload: str) -> MemoryProposal:
    data = json.loads(payload)
    candidate = data["candidate"]
    # Ignore only retired candidate fields, not arbitrary metadata or schema changes.
    candidate.pop("confidence", None)
    candidate.pop("importance", None)
    candidate.setdefault("observed_at", data.get("created_at"))
    for name in ("expires_at", "review_at", "observed_at"):
        if candidate.get(name):
            candidate[name] = datetime.fromisoformat(candidate[name])
    candidate["kind"] = MemoryKind(candidate["kind"])
    candidate["retention_policy"] = RetentionPolicy(candidate["retention_policy"])
    candidate["sensitivity"] = Sensitivity(candidate["sensitivity"])
    candidate["evidence_kind"] = MemoryEvidenceKind(candidate.get("evidence_kind", "unverified"))
    data["candidate"] = MemoryCandidate(**candidate)
    data["action"] = MemoryAction(data["action"])
    data["status"] = MemoryProposalStatus(data["status"])
    for name in ("created_at", "resolved_at"):
        if data.get(name):
            data[name] = datetime.fromisoformat(data[name])
    return MemoryProposal(**data)


def _decode_definition(payload: str) -> MemoryFactDefinition:
    value = json.loads(payload)
    return MemoryFactDefinition(
        namespace=value["namespace"], subject_id=value["subject_id"],
        kind=MemoryKind(value["kind"]), fact_key=value["fact_key"], description=value["description"],
    )


def _validate_definition(definition: MemoryFactDefinition) -> None:
    if not isinstance(definition, MemoryFactDefinition):
        raise ValueError("Expected a MemoryFactDefinition.")
    definition.__post_init__()


def _definition_identity(item) -> tuple:
    return item.namespace, item.subject_id, item.kind, item.fact_key


def _check_definition_meaning(
    definition: MemoryFactDefinition, existing: Optional[MemoryFactDefinition],
    current: Dict[str, MemoryRecord],
) -> None:
    if existing is not None and existing.description != definition.description:
        raise ValueError("The fact key already has a different authoritative meaning.")
    identity = _definition_identity(definition)
    for record in current.values():
        if (record.status == MemoryStatus.ACTIVE and _definition_identity(record) == identity
                and record.metadata.get("fact_description")
                and record.metadata["fact_description"] != definition.description):
            raise ValueError("An active memory already assigns a different meaning to this fact key.")


def _prepare_definition_commit(
    proposal: MemoryProposal, record: Optional[MemoryRecord], current: Dict[str, MemoryRecord],
    *, duplicate_version: Optional[int],
) -> Optional[MemoryFactDefinition]:
    if record is None:
        return None
    proposed_description = proposal.candidate.metadata.get("fact_description")
    description = record.metadata.get("fact_description")
    old = current.get(record.id) if duplicate_version is not None else None
    if (old is not None and old.metadata.get("fact_description")
            and old.metadata["fact_description"] != description):
        raise ValueError("Duplicate evidence cannot remove or alter the original fact definition.")
    if not proposed_description and not description:
        return None
    if (duplicate_version is None
            and (record.content != proposal.candidate.content or record.fact_value != proposal.candidate.fact_value)):
        raise ValueError("The committed fact differs from its approved evidence.")
    if proposed_description:
        if (proposal.candidate.fact_key != record.fact_key or proposed_description != description):
            raise ValueError("The committed definition differs from its approved evidence.")
    else:
        if (old is None or old.fact_key != record.fact_key
                or (proposal.candidate.fact_key and proposal.candidate.fact_key != record.fact_key)
                or old.metadata.get("fact_description") != description):
            raise ValueError("A record cannot invent a definition absent from its approved evidence.")
    return MemoryFactDefinition(
        namespace=record.namespace, subject_id=record.subject_id, kind=record.kind,
        fact_key=record.fact_key, description=description,
    )


def _definition_conflict(proposal: MemoryProposal) -> MemoryProposal:
    conflict = copy.deepcopy(proposal)
    conflict.action = MemoryAction.CONFLICT
    conflict.reason = "The fact key has a different authoritative definition; dismiss and resubmit for a fresh key."
    return conflict


def _scope(item) -> tuple:
    return item.namespace, item.subject_id, item.kind, item.scope


def _proposal_ids_to_purge(
    record: MemoryRecord,
    proposals: List[MemoryProposal],
    records: List[MemoryRecord],
) -> List[str]:
    shared_evidence = {
        evidence_id for item in records
        if item.id != record.id and item.status == MemoryStatus.ACTIVE
        for evidence_id in item.evidence_ids
    }
    evidence_ids = set(record.evidence_ids)
    return [
        proposal.id for proposal in proposals
        if proposal.id not in shared_evidence
        and (
            proposal.record_id == record.id
            or (proposal.status == MemoryProposalStatus.APPLIED and proposal.id in evidence_ids)
        )
    ]


def _prepare_proposal_commit(
    proposal: MemoryProposal,
    record: Optional[MemoryRecord],
    current: Dict[str, MemoryRecord],
    *,
    superseded_versions: Optional[Dict[str, int]],
    duplicate_version: Optional[int],
    rejected: bool,
) -> Optional[Tuple[MemoryProposal, List[MemoryRecord]]]:
    """Validate without mutating state so both stores share all-or-nothing semantics."""

    if proposal.status != MemoryProposalStatus.PENDING:
        return None
    resolved = copy.deepcopy(proposal)
    resolved.resolved_at = utc_now()
    if rejected:
        if record is not None or superseded_versions or duplicate_version is not None:
            return None
        resolved.status = MemoryProposalStatus.REJECTED
        return resolved, []

    superseded = superseded_versions or {}
    related = set(proposal.related_record_ids) | set(proposal.expected_versions)
    for record_id in related:
        old = current.get(record_id)
        if (
            old is None
            or old.status != MemoryStatus.ACTIVE
            or _scope(old) != _scope(proposal.candidate)
            or old.version != proposal.expected_versions.get(record_id)
        ):
            return None
    if any(proposal.expected_versions.get(key) != version for key, version in superseded.items()):
        return None
    if superseded and (record is None or duplicate_version is not None):
        return None
    resolved.status = MemoryProposalStatus.APPLIED
    if record is None:
        if duplicate_version is not None:
            return None
        return resolved, []
    if record.status != MemoryStatus.ACTIVE or _scope(record) != _scope(proposal.candidate):
        return None

    updated = copy.deepcopy(record)
    if duplicate_version is not None:
        old = current.get(record.id)
        if (
            old is None
            or old.status != MemoryStatus.ACTIVE
            or old.version != duplicate_version
            or proposal.expected_versions.get(record.id) != duplicate_version
            or _scope(old) != _scope(record)
            or (old.content, old.content_hash, old.fact_key, old.fact_value)
            != (record.content, record.content_hash, record.fact_key, record.fact_value)
        ):
            return None
        updated.version = old.version + 1
        updated.created_at = old.created_at
        updated.last_accessed_at = old.last_accessed_at
        updated.embedding_model = old.embedding_model
        updated.embedding_dimension = old.embedding_dimension
        updated.evidence_ids = list(dict.fromkeys(old.evidence_ids + updated.evidence_ids + [proposal.id]))
        updated.updated_at = resolved.resolved_at
        resolved.record_id = updated.id
        return resolved, [updated]

    if record.id in current:
        return None
    for old in current.values():
        if old.status != MemoryStatus.ACTIVE or _scope(old) != _scope(record) or old.id in superseded:
            continue
        if not old.pinned and old.expires_at is not None and old.expires_at <= resolved.resolved_at:
            continue
        # The transaction catches facts inserted after the model's snapshot,
        # including two first observations for a previously unseen fact key.
        if (
            (record.fact_key and old.fact_key == record.fact_key)
            or (record.content_hash and old.content_hash == record.content_hash)
        ):
            return None
    updates: List[MemoryRecord] = []
    for record_id in superseded:
        old = copy.deepcopy(current[record_id])
        old.status = MemoryStatus.SUPERSEDED
        old.updated_at = resolved.resolved_at
        updates.append(old)
    if superseded:
        updated.version = max(current[record_id].version for record_id in superseded) + 1
        if updated.supersedes_id is None:
            updated.supersedes_id = next(iter(superseded))
    updated.evidence_ids = list(dict.fromkeys(updated.evidence_ids + [proposal.id]))
    updates.append(updated)
    resolved.record_id = updated.id
    return resolved, updates
