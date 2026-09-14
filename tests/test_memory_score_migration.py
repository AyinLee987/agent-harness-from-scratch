"""Offline score cleanup must preserve facts, evidence, and a usable backup."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3

import pytest

from scripts import migrate_memory_scores
from scripts.migrate_memory_scores import main, migrate


def _create_database(path: Path, *, journal: str = "delete") -> None:
    with sqlite3.connect(path) as connection:
        connection.execute("PRAGMA journal_mode=" + journal)
        connection.execute("PRAGMA user_version=17")
        connection.execute("PRAGMA application_id=19")
        connection.executescript("""
            CREATE TABLE memory_records (
                id TEXT PRIMARY KEY, namespace TEXT, subject_id TEXT, kind TEXT,
                status TEXT, content_hash TEXT, created_at TEXT, updated_at TEXT,
                record_json TEXT NOT NULL
            );
            CREATE TABLE memory_proposals (
                id TEXT PRIMARY KEY, namespace TEXT, subject_id TEXT, status TEXT,
                created_at TEXT, proposal_json TEXT NOT NULL
            );
            CREATE TABLE memory_fact_definitions (fact_key TEXT, definition_json TEXT);
            INSERT INTO memory_fact_definitions VALUES ('profile.test', '{"importance":0.7}');
            CREATE TABLE unrelated (id INTEGER PRIMARY KEY AUTOINCREMENT, payload BLOB);
            INSERT INTO unrelated (payload) VALUES (X'0001FF');
        """)
        for index, status in enumerate(("active", "superseded", "expired", "tombstoned", "quarantined")):
            record = {
                "id": "r" + str(index), "content": "Private 上海 " + str(index),
                "confidence": 1.0, "importance": 0.7, "status": status,
                "version": index + 1, "evidence_ids": ["p" + str(index)],
                "metadata": {"confidence": "keep", "importance": [0.7, True, None]},
            }
            connection.execute(
                "INSERT INTO memory_records VALUES (?, 'ns', 'user', 'user_fact', ?, 'hash', 'created', 'updated', ?)",
                (record["id"], status, json.dumps(record)),
            )
        for index, status in enumerate(("extracted", "pending", "applied", "rejected")):
            proposal = {
                "id": "p" + str(index), "status": status, "confidence": "keep outer value",
                "candidate": {"content": "Private proposal", "confidence": 1, "importance": 0.7,
                              "metadata": {"importance": "keep nested value"}},
                "expected_versions": {"r0": 1}, "related_record_ids": ["r0"],
            }
            connection.execute(
                "INSERT INTO memory_proposals VALUES (?, 'ns', 'user', ?, 'created', ?)",
                (proposal["id"], status, json.dumps(proposal)),
            )


def _dump(path: Path) -> str:
    with sqlite3.connect(path) as connection:
        return "\n".join(connection.iterdump())


@pytest.mark.parametrize("journal", ["delete", "wal"])
def test_migration_removes_only_deprecated_properties_and_backs_up_exact_snapshot(tmp_path: Path, journal: str) -> None:
    database, backup = tmp_path / "memory.sqlite", tmp_path / "before.sqlite"
    _create_database(database, journal=journal)
    before = _dump(database)
    result = migrate(database, apply=True, backup=backup)
    assert result == {
        "records_scanned": 5, "records_changed": 5, "proposals_scanned": 4,
        "proposals_changed": 4, "mode": "applied", "backup": str(backup),
    }
    assert _dump(backup) == before
    with sqlite3.connect(database) as connection, sqlite3.connect(backup) as original:
        for table, column in (("memory_records", "record_json"), ("memory_proposals", "proposal_json")):
            previous = original.execute("SELECT * FROM " + table + " ORDER BY id").fetchall()
            current = connection.execute("SELECT * FROM " + table + " ORDER BY id").fetchall()
            for old, new in zip(previous, current):
                assert old[:-1] == new[:-1]
                expected = json.loads(old[-1])
                target = expected if table == "memory_records" else expected["candidate"]
                target.pop("confidence")
                target.pop("importance")
                assert json.loads(new[-1]) == expected
        assert connection.execute("SELECT * FROM memory_fact_definitions").fetchall() == original.execute("SELECT * FROM memory_fact_definitions").fetchall()
        assert connection.execute("SELECT * FROM unrelated").fetchall() == original.execute("SELECT * FROM unrelated").fetchall()
        assert connection.execute("PRAGMA user_version").fetchone() == (17,)
        assert connection.execute("PRAGMA application_id").fetchone() == (19,)


def test_dry_run_is_read_only_and_reports_only_aggregate_counts(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    database = tmp_path / "memory.sqlite"
    _create_database(database)
    before = database.read_bytes()
    assert main(["--database", str(database)]) == 0
    output = capsys.readouterr().out
    assert "Private" not in output and "user" not in output
    assert json.loads(output)["records_changed"] == 5
    assert database.read_bytes() == before
    assert list(tmp_path.iterdir()) == [database]


def test_cleanup_is_idempotent_and_missing_properties_need_no_update(tmp_path: Path) -> None:
    database = tmp_path / "memory.sqlite"
    _create_database(database)
    with sqlite3.connect(database) as connection:
        connection.execute("UPDATE memory_records SET record_json='{}' WHERE id='r0'")
        connection.execute("UPDATE memory_records SET record_json='{\"importance\":null}' WHERE id='r1'")
        connection.execute("UPDATE memory_proposals SET proposal_json='{\"candidate\":{}}' WHERE id='p0'")
    first = migrate(database, apply=True, backup=tmp_path / "first.sqlite")
    assert first["records_changed"] == 4 and first["proposals_changed"] == 3
    before = _dump(database)
    second = migrate(database, apply=True, backup=tmp_path / "second.sqlite")
    assert second["records_changed"] == 0 and second["proposals_changed"] == 0
    assert _dump(database) == before


def test_second_table_failure_rolls_back_both_tables_and_preserves_backup(tmp_path: Path) -> None:
    database, backup = tmp_path / "memory.sqlite", tmp_path / "backup.sqlite"
    _create_database(database)
    with sqlite3.connect(database) as connection:
        connection.execute("""CREATE TRIGGER refuse_proposals BEFORE UPDATE ON memory_proposals
                            BEGIN SELECT RAISE(ABORT, 'private failure text'); END""")
    before = _dump(database)
    with pytest.raises(sqlite3.IntegrityError):
        migrate(database, apply=True, backup=backup)
    assert _dump(database) == before
    assert _dump(backup) == before


def test_trigger_side_effect_is_detected_and_rolled_back(tmp_path: Path) -> None:
    database = tmp_path / "memory.sqlite"
    _create_database(database)
    with sqlite3.connect(database) as connection:
        connection.execute("""CREATE TRIGGER unexpected_change AFTER UPDATE ON memory_records
                            BEGIN UPDATE memory_fact_definitions SET definition_json='changed'; END""")
    before = _dump(database)
    with pytest.raises(RuntimeError, match="outside"):
        migrate(database, apply=True, backup=tmp_path / "backup.sqlite")
    assert _dump(database) == before


@pytest.mark.parametrize("table,payload", [
    ("memory_records", "not json"), ("memory_records", "[]"),
    ("memory_records", '{"content":"one","content":"two"}'),
    ("memory_records", '{"importance": NaN}'),
    ("memory_proposals", "{}"), ("memory_proposals", '{"candidate":null}'),
    ("memory_proposals", '{"candidate":[]}'),
])
def test_invalid_json_shape_fails_before_backup_or_edits(tmp_path: Path, table: str, payload: str) -> None:
    database, backup = tmp_path / "memory.sqlite", tmp_path / "backup.sqlite"
    _create_database(database)
    column = "record_json" if table == "memory_records" else "proposal_json"
    with sqlite3.connect(database) as connection:
        connection.execute("UPDATE " + table + " SET " + column + "=?", (payload,))
    before = _dump(database)
    with pytest.raises(ValueError):
        migrate(database, apply=True, backup=backup)
    assert _dump(database) == before and not backup.exists()


def test_nonexistent_wrong_database_and_relative_paths_are_rejected(tmp_path: Path) -> None:
    absent = tmp_path / "missing.sqlite"
    with pytest.raises(ValueError):
        migrate(absent)
    assert not absent.exists()
    wrong = tmp_path / "wrong.sqlite"
    with sqlite3.connect(wrong) as connection:
        connection.execute("CREATE TABLE other (id TEXT)")
    before = wrong.read_bytes()
    with pytest.raises(ValueError, match="schema"):
        migrate(wrong, apply=True, backup=tmp_path / "backup.sqlite")
    assert wrong.read_bytes() == before and not (tmp_path / "backup.sqlite").exists()
    with pytest.raises(ValueError, match="absolute"):
        migrate(Path("memory.sqlite"))


def test_apply_requires_new_explicit_backup_and_never_overwrites(tmp_path: Path) -> None:
    database = tmp_path / "memory.sqlite"
    _create_database(database)
    before = _dump(database)
    with pytest.raises(ValueError, match="backup"):
        migrate(database, apply=True)
    with pytest.raises(ValueError, match="new file"):
        migrate(database, apply=True, backup=database)
    with pytest.raises(ValueError):
        migrate(database, apply=True, backup=tmp_path / "absent" / "backup.sqlite")
    with pytest.raises(ValueError):
        migrate(database, backup=tmp_path / "backup.sqlite")
    existing_backup = tmp_path / "existing.sqlite"
    _create_database(existing_backup)
    backup_bytes = existing_backup.read_bytes()
    with pytest.raises(ValueError, match="new file"):
        migrate(database, apply=True, backup=existing_backup)
    assert existing_backup.read_bytes() == backup_bytes
    assert _dump(database) == before


def test_existing_writer_fails_with_bounded_wait_before_backup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    database, backup = tmp_path / "memory.sqlite", tmp_path / "backup.sqlite"
    _create_database(database)
    before = _dump(database)
    monkeypatch.setattr(migrate_memory_scores, "_TIMEOUT_SECONDS", 0.01)
    with sqlite3.connect(database) as writer:
        writer.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            migrate(database, apply=True, backup=backup)
    assert not backup.exists() and _dump(database) == before


def test_cli_failure_never_echoes_stored_trigger_text(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    database = tmp_path / "memory.sqlite"
    _create_database(database)
    with sqlite3.connect(database) as connection:
        connection.execute("""CREATE TRIGGER refuse_update BEFORE UPDATE ON memory_records
                            BEGIN SELECT RAISE(ABORT, 'private failure text'); END""")
    assert main(["--database", str(database), "--apply", "--backup", str(tmp_path / "backup.sqlite")]) == 1
    output = capsys.readouterr()
    assert "private" not in output.err and output.out == ""
    assert "No migration changes were committed" in output.err
