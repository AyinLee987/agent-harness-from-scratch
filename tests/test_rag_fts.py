"""Native lexical search preserves token boundaries and governed visibility."""

from __future__ import annotations

import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional

import pytest

from agent.execution_control import DeadlineExceeded, ExecutionCancelled, ExecutionControl, use_execution_control
from agent.rag.fts import SQLiteFTS5BM25Retriever
from agent.rag.models import Chunk, Document, DocumentStatus, MedicalQuery, RetrievalFilters
from agent.rag.repository import InMemoryRAGRepository, SQLiteRAGRepository
from agent.rag.retrieval import DenseRetriever
from agent.state.store import NumPyVectorStore


def _query(text: str, filters: Optional[RetrievalFilters] = None) -> MedicalQuery:
    return MedicalQuery(text, text, [text], [text], filters=filters or RetrievalFilters())


def _add(repository, retriever, text: str, *, logical_id: str = "", publish: bool = True, **values):
    document = Document(logical_id or text, text, text, text, text, **values)
    repository.insert_document(document)
    chunk = Chunk(document.id, text, text, [], 0)
    repository.insert_chunks([chunk])
    if retriever is not None:
        retriever.index_document(document, [chunk])
    if publish:
        document = repository.publish(document.id)
    return document, chunk


@pytest.fixture
def runtime():
    repository = SQLiteRAGRepository(":memory:")
    try:
        yield repository, SQLiteFTS5BM25Retriever(repository)
    finally:
        repository.close()


def test_chinese_bigrams_and_numeric_punctuation_survive_fts_tokenization(runtime):
    repository, retriever = runtime
    _, expected = _add(repository, retriever, "高血压 hba1c 5.0 drug-dose")
    _add(repository, retriever, "low pressure 5 unrelated dose")
    for term in ("高血", "血压", "hba1c", "5.0", "drug-dose"):
        assert [hit.chunk_id for hit in retriever.search(_query(term))] == [expected.id]
    assert not retriever.search(_query("5.00"))
    assert len(retriever.search(_query("5"))) == 1


def test_table_values_are_lexical_even_when_vector_text_is_only_a_title(runtime):
    repository, retriever = runtime
    document = Document("table", "Dose table", "", "", "table")
    repository.insert_document(document)
    chunk = Chunk(
        document.id, "| Dose | Threshold |\n| 5.75 | 81.4 |", "Dose table", [], 0,
        metadata={"table_id": "table-1"},
    )
    repository.insert_chunks([chunk])
    retriever.index_document(document, [chunk])
    repository.publish(document.id)
    assert [hit.chunk_id for hit in retriever.search(_query("81.4"))] == [chunk.id]


def test_match_operators_and_punctuation_cannot_inject_fts_query_syntax(runtime):
    repository, retriever = runtime
    _add(repository, retriever, "asthma care")
    for text in ("asthma OR care", 'asthma" NEAR(', "{tokens}:asthma*", "asthma'); DROP TABLE rag_documents; --"):
        assert retriever.search(_query(text))
    assert len(repository.list_documents()) == 1
    assert not retriever.search(_query("!!!"))
    assert not retriever.search(_query("asthma"), 0)
    assert not retriever.search(_query("asthma"), -1)


def test_stage_failure_withdrawal_and_reactivation_update_native_corpus_statistics(runtime):
    repository, retriever = runtime
    _, live = _add(repository, retriever, "asthma care")
    original_score = retriever.search(_query("asthma"))[0].score
    staged, pending = _add(repository, retriever, "asthma " * 50, publish=False)
    assert [hit.chunk_id for hit in retriever.search(_query("asthma"))] == [live.id]
    assert retriever.search(_query("asthma"))[0].score == original_score
    staged.status = DocumentStatus.FAILED
    repository.update_document(staged)
    assert retriever.search(_query("asthma"))[0].score == original_score
    staged.status = DocumentStatus.ACTIVE
    repository.update_document(staged)
    assert {hit.chunk_id for hit in retriever.search(_query("asthma"))} == {live.id, pending.id}
    staged.status = DocumentStatus.WITHDRAWN
    repository.update_document(staged)
    assert retriever.search(_query("asthma"))[0].score == original_score


def test_rebuild_keeps_pending_import_terms_and_publish_supersedes_atomically(runtime):
    repository, retriever = runtime
    _, first = _add(repository, retriever, "asthma old recommendation", logical_id="guide")
    new_document, second = _add(repository, retriever, "asthma updated recommendation", logical_id="guide", publish=False)
    retriever.rebuild()
    assert [hit.chunk_id for hit in retriever.search(_query("asthma"))] == [first.id]
    repository.publish(new_document.id)
    assert [hit.chunk_id for hit in retriever.search(_query("asthma"))] == [second.id]


def test_index_upsert_is_idempotent_and_survives_repository_reopen(tmp_path):
    path = tmp_path / "rag.sqlite"
    repository = SQLiteRAGRepository(path)
    retriever = SQLiteFTS5BM25Retriever(repository)
    document, chunk = _add(repository, retriever, "asthma care")
    original = retriever.search(_query("asthma"))[0].score
    retriever.index_document(document, [chunk])
    assert len(retriever.search(_query("asthma"))) == 1
    assert retriever.search(_query("asthma"))[0].score == original
    repository.close()
    reopened = SQLiteRAGRepository(path)
    try:
        assert [hit.chunk_id for hit in SQLiteFTS5BM25Retriever(reopened).search(_query("asthma"))] == [chunk.id]
    finally:
        reopened.close()


def test_filters_are_applied_before_limit_without_chunk_or_document_hydration(runtime, monkeypatch):
    repository, retriever = runtime
    for index in range(20):
        _add(repository, retriever, f"asthma asthma asthma blocked{index}", jurisdiction="US")
    _, expected = _add(repository, retriever, "asthma eligible", jurisdiction="CN", language="zh-CN", publisher="society", document_type="guideline")

    def forbidden(*args):
        raise AssertionError("Retrieval must use lightweight metadata, not document bodies.")

    monkeypatch.setattr(repository, "get_chunk", forbidden)
    monkeypatch.setattr(repository, "get_document", forbidden)
    query = _query("asthma", RetrievalFilters(jurisdiction="CN", language="zh-CN", publishers=["society"], document_types=["guideline"]))
    assert [hit.chunk_id for hit in retriever.search(query, 1)] == [expected.id]
    assert repository.matching_chunk_ids(query.filters) == [expected.id]


@pytest.mark.parametrize("metadata,expected", [
    ({"source_format": "plain_text", "core_spans_version": 1, "context_populations": ["pediatric", 7]}, True),
    ({"source_format": "markdown", "core_spans_version": 1, "context_populations": ["pediatric"]}, False),
    ({"source_format": "plain_text", "core_spans_version": 2, "context_populations": ["pediatric"]}, False),
    ({"source_format": "plain_text", "core_spans_version": 1, "context_populations": "pediatric"}, False),
])
def test_population_context_projection_agrees_with_reference(metadata, expected):
    repositories = [InMemoryRAGRepository(), SQLiteRAGRepository(":memory:")]
    document = Document("guide", "guide", "text", "text", "text")
    chunk = Chunk(document.id, "asthma", "asthma", [], 0, population=["adult"], metadata=metadata)
    try:
        for repository in repositories:
            repository.insert_document(document)
            repository.insert_chunks([chunk])
            repository.publish(document.id)
            assert bool(repository.matching_chunk_ids(RetrievalFilters(populations=["pediatric"]))) is expected
            assert repository.matching_chunk_ids(RetrievalFilters(populations=["adult"])) == [chunk.id]
            assert repository.matching_chunk_ids(RetrievalFilters(), []) == []
            assert repository.matching_chunk_ids(RetrievalFilters(), ["missing"]) == []
    finally:
        repositories[1].close()


def test_existing_repository_schema_is_backfilled_and_other_connections_update_visibility(tmp_path):
    path = tmp_path / "old.sqlite"
    connection = sqlite3.connect(path)
    connection.executescript("""
        CREATE TABLE rag_documents (id TEXT PRIMARY KEY, logical_id TEXT NOT NULL, checksum TEXT NOT NULL, status TEXT NOT NULL, payload TEXT NOT NULL);
        CREATE TABLE rag_chunks (id TEXT PRIMARY KEY, document_id TEXT NOT NULL, chunk_type TEXT NOT NULL, sequence_no INTEGER NOT NULL, payload TEXT NOT NULL);
    """)
    document = Document("legacy", "legacy", "asthma", "asthma", "legacy", status=DocumentStatus.ACTIVE)
    chunk = Chunk(document.id, "asthma", "asthma", [], 0)
    connection.execute("INSERT INTO rag_documents VALUES (?, ?, ?, ?, ?)", SQLiteRAGRepository._document_values(document))
    connection.execute("INSERT INTO rag_chunks VALUES (?, ?, ?, ?, ?)", (chunk.id, document.id, "child", 0, SQLiteRAGRepository._json(chunk)))
    connection.commit()
    connection.close()
    repository = SQLiteRAGRepository(path)
    other = SQLiteRAGRepository(path)
    try:
        retriever = SQLiteFTS5BM25Retriever(repository)
        retriever.rebuild()
        assert repository.matching_chunk_ids(RetrievalFilters()) == [chunk.id]
        assert retriever.search(_query("asthma"))
        document.status = DocumentStatus.WITHDRAWN
        other.update_document(document)
        assert not retriever.search(_query("asthma"))
        assert not repository.matching_chunk_ids(RetrievalFilters())
    finally:
        repository.close()
        other.close()


def test_sqlite_progress_handler_propagates_cancellation_and_is_removed(runtime):
    repository, retriever = runtime
    _add(repository, retriever, "asthma")
    cancel = threading.Event()
    control = ExecutionControl(time.monotonic() + 30, cancel)

    def cancel_query(statement: str) -> None:
        if "FROM rag_fts " in statement:
            cancel.set()

    repository._connection.set_trace_callback(cancel_query)
    try:
        with use_execution_control(control), pytest.raises(ExecutionCancelled):
            retriever.search(_query("asthma"))
    finally:
        repository._connection.set_trace_callback(None)
    assert retriever.search(_query("asthma"))


def test_cancelled_search_does_not_wait_for_an_unrelated_repository_lock(runtime):
    repository, retriever = runtime
    _add(repository, retriever, "asthma")
    started = threading.Event()
    cancel = threading.Event()
    control = ExecutionControl(time.monotonic() + 30, cancel)

    def search() -> None:
        with use_execution_control(control):
            started.set()
            retriever.search(_query("asthma"))

    with ThreadPoolExecutor(max_workers=1) as executor:
        with repository._lock:
            future = executor.submit(search)
            assert started.wait(2)
            cancel.set()
            with pytest.raises(ExecutionCancelled):
                future.result(timeout=2)


def test_external_sqlite_write_lock_is_bounded_by_the_run_deadline(tmp_path):
    path = tmp_path / "locked.sqlite"
    repository = SQLiteRAGRepository(path)
    writer = sqlite3.connect(path)
    try:
        retriever = SQLiteFTS5BM25Retriever(repository)
        _add(repository, retriever, "asthma")
        writer.execute("BEGIN EXCLUSIVE")
        control = ExecutionControl(time.monotonic() + 0.08, threading.Event())
        started = time.monotonic()
        with use_execution_control(control), pytest.raises(DeadlineExceeded):
            retriever.search(_query("asthma"))
        assert time.monotonic() - started < 1
        writer.rollback()
        assert retriever.search(_query("asthma"))
        assert repository._connection.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
    finally:
        writer.close()
        repository.close()


class _Embeddings:
    def embed_query(self, text: str) -> List[float]:
        return [1.0, 0.0]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [[1.0, 0.0] if "blocked" in text else [0.5, 0.5] for text in texts]


def test_dense_prefilters_low_rank_eligible_hits_without_loading_whole_bodies(runtime, monkeypatch):
    repository, _ = runtime
    dense = DenseRetriever(repository, _Embeddings())
    _add(repository, dense, "blocked", jurisdiction="US")
    _, expected = _add(repository, dense, "eligible", jurisdiction="CN")

    def forbidden(*args):
        raise AssertionError("Dense TopK must not hydrate every chunk or document.")

    monkeypatch.setattr(repository, "get_chunk", forbidden)
    monkeypatch.setattr(repository, "get_document", forbidden)
    assert [hit.chunk_id for hit in dense.search(_query("q", RetrievalFilters(jurisdiction="CN")), 1)] == [expected.id]


def test_dense_rechecks_visibility_after_native_search(runtime):
    repository, _ = runtime
    document, chunk = _add(repository, None, "eligible")

    class WithdrawDuringSearch(NumPyVectorStore):
        def search_filtered(self, query_embedding, record_ids, k=3):
            hits = super().search_filtered(query_embedding, record_ids, k)
            document.status = DocumentStatus.WITHDRAWN
            repository.update_document(document)
            return hits

    store = WithdrawDuringSearch()
    dense = DenseRetriever(repository, _Embeddings(), store)
    dense.index_document(document, [chunk])
    assert not dense.search(_query("q"))
