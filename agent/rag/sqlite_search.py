"""Keep small search projections beside authoritative SQLite RAG records.

Triggers update visibility and filters in the source transaction. Search never
loads whole document bodies just to decide whether a candidate is eligible.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from typing import Any, Callable, Iterator, List, Optional, Sequence, Tuple

from agent.errors import ControlSignal
from agent.execution_control import check_execution_control, execution_lock, get_execution_control

from .models import Chunk, RetrievalFilters


_DOCUMENT_PROJECTION = """
    {row}.id, {row}.status,
    COALESCE(json_extract({row}.payload, '$.jurisdiction'), ''),
    COALESCE(json_extract({row}.payload, '$.language'), 'zh-CN'),
    COALESCE(json_extract({row}.payload, '$.document_type'), 'reference'),
    COALESCE(json_extract({row}.payload, '$.publisher'), 'unknown')
"""
_CHUNK_PROJECTION = """
    {row}.id, {row}.document_id,
    COALESCE(json_extract({row}.payload, '$.population'), '[]'),
    CASE WHEN json_extract({row}.payload, '$.metadata.source_format') = 'plain_text'
          AND json_extract({row}.payload, '$.metadata.core_spans_version') = 1
          AND json_type({row}.payload, '$.metadata.context_populations') = 'array'
         THEN json_extract({row}.payload, '$.metadata.context_populations') ELSE '[]' END
"""


class SQLiteSearchIndex:
    """Borrow the repository connection and lock; the repository owns closing."""

    def __init__(self, connection: sqlite3.Connection, lock: Any) -> None:
        self.connection = connection
        self.lock = lock
        self._fts_ready = False
        with self.lock, self.connection:
            self._busy_timeout = self.connection.execute("PRAGMA busy_timeout").fetchone()[0]
            self.connection.executescript("""
                CREATE TABLE IF NOT EXISTS rag_search_documents (
                    document_id TEXT PRIMARY KEY, status TEXT NOT NULL,
                    jurisdiction TEXT NOT NULL, language TEXT NOT NULL,
                    document_type TEXT NOT NULL, publisher TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_rag_search_documents_status
                    ON rag_search_documents(status);
                CREATE TABLE IF NOT EXISTS rag_search_chunks (
                    chunk_id TEXT PRIMARY KEY, document_id TEXT NOT NULL,
                    populations TEXT NOT NULL, context_populations TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_rag_search_chunks_document
                    ON rag_search_chunks(document_id);
            """)
            for action in ("INSERT", "UPDATE"):
                suffix = action.lower()
                self.connection.executescript(f"""
                    CREATE TRIGGER IF NOT EXISTS rag_search_document_{suffix}
                    AFTER {action} ON rag_documents BEGIN
                        INSERT INTO rag_search_documents VALUES (
                            {_DOCUMENT_PROJECTION.format(row='NEW')}
                        ) ON CONFLICT(document_id) DO UPDATE SET
                            status=excluded.status, jurisdiction=excluded.jurisdiction,
                            language=excluded.language, document_type=excluded.document_type,
                            publisher=excluded.publisher;
                    END;
                    CREATE TRIGGER IF NOT EXISTS rag_search_chunk_{suffix}
                    AFTER {action} ON rag_chunks BEGIN
                        DELETE FROM rag_search_chunks
                            WHERE chunk_id=NEW.id AND NEW.chunk_type!='child';
                        INSERT INTO rag_search_chunks
                            SELECT {_CHUNK_PROJECTION.format(row='NEW')}
                            WHERE NEW.chunk_type='child'
                        ON CONFLICT(chunk_id) DO UPDATE SET
                            document_id=excluded.document_id,
                            populations=excluded.populations,
                            context_populations=excluded.context_populations;
                    END;
                """)
            self.connection.executescript(f"""
                CREATE TRIGGER IF NOT EXISTS rag_search_document_delete
                AFTER DELETE ON rag_documents BEGIN
                    DELETE FROM rag_search_documents WHERE document_id=OLD.id;
                    DELETE FROM rag_search_chunks WHERE document_id=OLD.id;
                END;
                CREATE TRIGGER IF NOT EXISTS rag_search_chunk_delete
                AFTER DELETE ON rag_chunks BEGIN
                    DELETE FROM rag_search_chunks WHERE chunk_id=OLD.id;
                END;
                INSERT OR IGNORE INTO rag_search_documents
                    SELECT {_DOCUMENT_PROJECTION.format(row='d')} FROM rag_documents d;
                INSERT OR IGNORE INTO rag_search_chunks
                    SELECT {_CHUNK_PROJECTION.format(row='c')} FROM rag_chunks c
                    WHERE c.chunk_type='child';
            """)

    def initialize_fts(self) -> None:
        if self._fts_ready:
            return
        with execution_lock(self.lock), self.connection:
            if self._fts_ready:
                return
            try:
                self.connection.executescript("""
                    CREATE TABLE IF NOT EXISTS rag_lexical_content (
                        chunk_id TEXT PRIMARY KEY, document_id TEXT NOT NULL,
                        tokens TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS idx_rag_lexical_content_document
                        ON rag_lexical_content(document_id);
                    CREATE VIRTUAL TABLE IF NOT EXISTS rag_fts USING fts5(
                        tokens, chunk_id UNINDEXED, document_id UNINDEXED,
                        tokenize='ascii'
                    );
                    CREATE TRIGGER IF NOT EXISTS rag_lexical_insert
                    AFTER INSERT ON rag_lexical_content BEGIN
                        INSERT INTO rag_fts(rowid, tokens, chunk_id, document_id)
                            SELECT NEW.rowid, NEW.tokens, NEW.chunk_id, NEW.document_id
                            WHERE EXISTS (SELECT 1 FROM rag_search_documents
                                WHERE document_id=NEW.document_id AND status='active');
                    END;
                    CREATE TRIGGER IF NOT EXISTS rag_lexical_update
                    AFTER UPDATE ON rag_lexical_content BEGIN
                        DELETE FROM rag_fts WHERE rowid=OLD.rowid;
                        INSERT INTO rag_fts(rowid, tokens, chunk_id, document_id)
                            SELECT NEW.rowid, NEW.tokens, NEW.chunk_id, NEW.document_id
                            WHERE EXISTS (SELECT 1 FROM rag_search_documents
                                WHERE document_id=NEW.document_id AND status='active');
                    END;
                    CREATE TRIGGER IF NOT EXISTS rag_lexical_delete
                    AFTER DELETE ON rag_lexical_content BEGIN
                        DELETE FROM rag_fts WHERE rowid=OLD.rowid;
                    END;
                    CREATE TRIGGER IF NOT EXISTS rag_lexical_document_status
                    AFTER UPDATE OF status ON rag_search_documents
                    WHEN OLD.status != NEW.status BEGIN
                        DELETE FROM rag_fts WHERE rowid IN (
                            SELECT rowid FROM rag_lexical_content WHERE document_id=NEW.document_id
                        );
                        INSERT INTO rag_fts(rowid, tokens, chunk_id, document_id)
                            SELECT rowid, tokens, chunk_id, document_id FROM rag_lexical_content
                            WHERE document_id=NEW.document_id AND NEW.status='active';
                    END;
                    CREATE TRIGGER IF NOT EXISTS rag_lexical_document_delete
                    AFTER DELETE ON rag_search_documents BEGIN
                        DELETE FROM rag_lexical_content WHERE document_id=OLD.document_id;
                    END;
                    CREATE TRIGGER IF NOT EXISTS rag_lexical_chunk_delete
                    AFTER DELETE ON rag_search_chunks BEGIN
                        DELETE FROM rag_lexical_content WHERE chunk_id=OLD.chunk_id;
                    END;
                """)
            except sqlite3.OperationalError as exc:
                if "fts5" in str(exc).lower():
                    raise RuntimeError("SQLite FTS5 support is required for the fts5 RAG backend.") from exc
                raise
            self._fts_ready = True

    def index_chunks(self, chunks: Sequence[Chunk], encode: Callable[[Chunk], str]) -> None:
        self.initialize_fts()
        values = []
        for chunk in chunks:
            check_execution_control()
            if chunk.chunk_type == "child":
                values.append((chunk.id, chunk.document_id, encode(chunk)))
        with execution_lock(self.lock), self.connection:
            self.connection.executemany(
                "INSERT INTO rag_lexical_content VALUES (?, ?, ?) "
                "ON CONFLICT(chunk_id) DO UPDATE SET document_id=excluded.document_id, tokens=excluded.tokens",
                values,
            )

    def rebuild(self, decode: Callable[[str], Chunk], encode: Callable[[Chunk], str]) -> None:
        self.initialize_fts()
        # Keep staged terms too: a concurrent import may have indexed its new
        # version but not published it yet. Its later publish must still work.
        with execution_lock(self.lock), self.connection:
            self.connection.execute("DELETE FROM rag_lexical_content")
            rows = self.connection.execute("SELECT payload FROM rag_chunks WHERE chunk_type='child'").fetchall()
            for row in rows:
                check_execution_control()
                chunk = decode(row[0])
                self.connection.execute(
                    "INSERT INTO rag_lexical_content VALUES (?, ?, ?)",
                    (chunk.id, chunk.document_id, encode(chunk)),
                )

    @contextmanager
    def _controlled_read(self) -> Iterator[None]:
        with execution_lock(self.lock):
            control = get_execution_control()
            interrupted: List[ControlSignal] = []

            def progress() -> int:
                try:
                    if control is not None:
                        control.check()
                except ControlSignal as exc:
                    interrupted.append(exc)
                    return 1
                return 0

            if control is not None:
                # SQLite's busy handler does not run the VM progress callback.
                # Short waits plus explicit retries keep external write locks
                # responsive to the same cancellation signal as query execution.
                self.connection.execute("PRAGMA busy_timeout=50")
                self.connection.set_progress_handler(progress, 1000)
            try:
                yield
                check_execution_control()
            except sqlite3.OperationalError:
                if interrupted:
                    raise interrupted[0] from None
                raise
            finally:
                if control is not None:
                    self.connection.set_progress_handler(None, 0)
                    self.connection.execute(f"PRAGMA busy_timeout={int(self._busy_timeout)}")

    def _fetch_all(self, sql: str, parameters: Sequence[Any]) -> List[sqlite3.Row]:
        with self._controlled_read():
            while True:
                check_execution_control()
                try:
                    return self.connection.execute(sql, parameters).fetchall()
                except sqlite3.OperationalError as exc:
                    control = get_execution_control()
                    code = getattr(exc, "sqlite_errorcode", 0) & 255
                    if control is None or code not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                        raise
                    control.cancel_event.wait(min(0.01, control.remaining()))

    def matching_chunk_ids(
        self, filters: RetrievalFilters, candidate_ids: Optional[Sequence[str]] = None,
    ) -> List[str]:
        check_execution_control()
        if candidate_ids is not None and not candidate_ids:
            return []
        where, parameters = _filter_sql(filters, candidate_ids)
        rows = self._fetch_all(
            "SELECT c.chunk_id FROM rag_search_chunks c "
            "JOIN rag_search_documents d ON d.document_id=c.document_id WHERE " + where,
            parameters,
        )
        return [row[0] for row in rows]

    def search(self, match: str, filters: RetrievalFilters, limit: int) -> List[Tuple[str, float]]:
        check_execution_control()
        if limit <= 0 or not match:
            return []
        self.initialize_fts()
        where, parameters = _filter_sql(filters)
        rows = self._fetch_all(
            "SELECT rag_fts.chunk_id, -bm25(rag_fts) AS score FROM rag_fts "
            "JOIN rag_search_chunks c ON c.chunk_id=rag_fts.chunk_id "
            "JOIN rag_search_documents d ON d.document_id=c.document_id "
            "WHERE rag_fts MATCH ? AND " + where + " ORDER BY score DESC, rag_fts.rowid LIMIT ?",
            [match, *parameters, limit],
        )
        return [(row[0], row[1]) for row in rows]


def _filter_sql(
    filters: RetrievalFilters, candidate_ids: Optional[Sequence[str]] = None,
) -> Tuple[str, List[str]]:
    clauses = ["d.status='active'"]
    parameters: List[str] = []
    for column, value in (("jurisdiction", filters.jurisdiction), ("language", filters.language)):
        if value:
            clauses.append(f"d.{column}=?")
            parameters.append(value)
    for column, values in (("document_type", filters.document_types), ("publisher", filters.publishers)):
        if values:
            clauses.append(f"d.{column} IN (SELECT value FROM json_each(?))")
            parameters.append(json.dumps(values, ensure_ascii=False))
    if filters.populations:
        clauses.append("""(
            EXISTS (SELECT 1 FROM json_each(c.populations) p
                WHERE p.type='text' AND p.value IN (SELECT value FROM json_each(?)))
            OR EXISTS (SELECT 1 FROM json_each(c.context_populations) p
                WHERE p.type='text' AND p.value IN (SELECT value FROM json_each(?)))
        )""")
        values = json.dumps(filters.populations, ensure_ascii=False)
        parameters.extend([values, values])
    if candidate_ids is not None:
        clauses.append("c.chunk_id IN (SELECT value FROM json_each(?))")
        parameters.append(json.dumps(list(candidate_ids)))
    return " AND ".join(clauses), parameters
