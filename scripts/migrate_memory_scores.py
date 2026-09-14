"""Remove obsolete memory scores without rebuilding facts or their evidence.

Stop every database writer before applying this offline migration. Dry runs
are read-only; applying requires a new, explicit SQLite backup destination.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple


_TIMEOUT_SECONDS = 5.0
_BACKUP_TIMEOUT_SECONDS = 30.0
_TARGETS = {
    "memory_records": ("record_json", {
        "id", "namespace", "subject_id", "kind", "status", "content_hash",
        "created_at", "updated_at", "record_json",
    }),
    "memory_proposals": ("proposal_json", {
        "id", "namespace", "subject_id", "status", "created_at", "proposal_json",
    }),
}


def _quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _connect(database: Path, mode: str) -> sqlite3.Connection:
    return sqlite3.connect(
        database.as_uri() + "?mode=" + mode,
        uri=True, timeout=_TIMEOUT_SECONDS, isolation_level=None,
    )


def _validate_schema(connection: sqlite3.Connection) -> None:
    for table, (_, required) in _TARGETS.items():
        entry = connection.execute(
            "SELECT type FROM sqlite_master WHERE name=?", (table,),
        ).fetchone()
        columns = connection.execute("PRAGMA table_info(" + _quote(table) + ")").fetchall()
        if entry != ("table",) or not required.issubset({row[1] for row in columns}):
            raise ValueError("Database does not have the expected memory schema")
        if [row[1] for row in columns if row[5]] != ["id"]:
            raise ValueError("Memory tables must have a single id primary key")


def _unique_object(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Stored JSON contains duplicate object properties")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError("Stored JSON contains a non-finite number")


def _clean_payload(payload: Any, table: str) -> Optional[str]:
    if not isinstance(payload, str):
        raise ValueError("Memory payload must be JSON text")
    value = json.loads(payload, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    if not isinstance(value, dict):
        raise ValueError("Memory payload must be a JSON object")
    target = value if table == "memory_records" else value.get("candidate")
    if not isinstance(target, dict):
        raise ValueError("Proposal candidate must be a JSON object")
    changed = "confidence" in target or "importance" in target
    target.pop("confidence", None)
    target.pop("importance", None)
    return json.dumps(value, ensure_ascii=False, allow_nan=False) if changed else None


def _snapshot(connection: sqlite3.Connection) -> Dict[str, Any]:
    schema = connection.execute(
        "SELECT type, name, tbl_name, sql FROM sqlite_master ORDER BY type, name"
    ).fetchall()
    tables: Dict[str, Any] = {}
    for kind, name, _, _ in schema:
        if kind == "table":
            cursor = connection.execute("SELECT * FROM " + _quote(name))
            tables[name] = (tuple(item[0] for item in cursor.description), Counter(cursor.fetchall()))
    return {
        "schema": schema,
        "user_version": connection.execute("PRAGMA user_version").fetchone(),
        "application_id": connection.execute("PRAGMA application_id").fetchone(),
        "tables": tables,
    }


def _plan(snapshot: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any], List[Tuple[str, str, str]]]:
    expected = dict(snapshot, tables=dict(snapshot["tables"]))
    counts: Dict[str, Any] = {}
    updates: List[Tuple[str, str, str]] = []
    for table, (payload_column, _) in _TARGETS.items():
        columns, rows = snapshot["tables"][table]
        id_index, payload_index = columns.index("id"), columns.index(payload_column)
        expected_rows: Counter = Counter()
        changed = 0
        for row, count in rows.items():
            if not isinstance(row[id_index], str) or count != 1:
                raise ValueError("Memory rows must have unique text identifiers")
            cleaned = _clean_payload(row[payload_index], table)
            expected_row = list(row)
            if cleaned is not None:
                expected_row[payload_index] = cleaned
                updates.append((table, row[id_index], cleaned))
                changed += 1
            expected_rows[tuple(expected_row)] += count
        expected["tables"][table] = (columns, expected_rows)
        label = "records" if table == "memory_records" else "proposals"
        counts[label + "_scanned"] = sum(rows.values())
        counts[label + "_changed"] = changed
    return expected, counts, updates


def _backup(database: Path, backup: Path, before: Dict[str, Any]) -> None:
    # BEGIN IMMEDIATE is held by the caller, so another reader sees exactly
    # its pre-write snapshot. Backing up the write connection itself can hang.
    descriptor = os.open(backup, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(descriptor)
    deadline = time.monotonic() + _BACKUP_TIMEOUT_SECONDS

    def progress(status: int, remaining: int, total: int) -> None:
        if time.monotonic() > deadline:
            raise TimeoutError("Backup exceeded its time limit")

    with closing(_connect(database, "ro")) as source, closing(_connect(backup, "rw")) as destination:
        source.backup(destination, pages=256, progress=progress, sleep=0.05)
        if _snapshot(destination) != before:
            raise RuntimeError("Backup does not match the migration snapshot")


def migrate(
    database: Path, *, apply: bool = False, backup: Optional[Path] = None,
) -> Dict[str, Any]:
    """Validate and count changes, or atomically apply them after backing up."""
    database = Path(database)
    if not database.is_absolute() or not database.is_file():
        raise ValueError("Database must name an existing absolute file path")
    database = database.resolve(strict=True)
    if apply:
        if backup is None or not Path(backup).is_absolute():
            raise ValueError("Applying requires an absolute backup path")
        backup = Path(backup).resolve()
        if backup.exists() or not backup.parent.is_dir():
            raise ValueError("Backup must be a new file in an existing directory")
    elif backup is not None:
        raise ValueError("Backup is only valid with apply")

    connection = _connect(database, "rw" if apply else "ro")
    try:
        connection.execute("BEGIN IMMEDIATE" if apply else "BEGIN")
        _validate_schema(connection)
        before = _snapshot(connection)
        expected, counts, updates = _plan(before)
        if apply:
            assert backup is not None
            _backup(database, backup, before)
            for table, record_id, payload in updates:
                payload_column = _TARGETS[table][0]
                cursor = connection.execute(
                    "UPDATE " + _quote(table) + " SET " + _quote(payload_column) + "=? WHERE id=?",
                    (payload, record_id),
                )
                if cursor.rowcount != 1:
                    raise RuntimeError("Migration did not update exactly one expected row")
            if _snapshot(connection) != expected:
                raise RuntimeError("Migration changed data outside the planned score removal")
            connection.commit()
        else:
            connection.rollback()
        return dict(counts, mode="applied" if apply else "dry_run", backup=str(backup) if backup else None)
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True, help="Existing absolute database path")
    parser.add_argument("--apply", action="store_true", help="Apply after stopping all database writers")
    parser.add_argument("--backup", type=Path, help="New absolute backup path; required with --apply")
    args = parser.parse_args(argv)
    try:
        result = migrate(args.database, apply=args.apply, backup=args.backup)
    except Exception as error:
        # SQLite errors may contain trigger text or stored values. Never echo them.
        print("Migration failed (" + type(error).__name__ + "). No migration changes were committed.", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
