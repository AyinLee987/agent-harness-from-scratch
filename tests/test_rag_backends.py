"""Server and import commands resolve the same explicit backend choices."""

from __future__ import annotations

import pytest

from agent.rag.fts import SQLiteFTS5BM25Retriever
from agent.rag.repository import InMemoryRAGRepository, SQLiteRAGRepository
from agent.rag.retrieval import BM25Retriever
from agent.state.store import NumPyVectorStore
from app.rag_backends import build_bm25, build_dense_store


def test_default_bm25_uses_fts5_and_reference_is_an_explicit_switch(monkeypatch):
    monkeypatch.delenv("RAG_BM25_BACKEND", raising=False)
    repository = SQLiteRAGRepository(":memory:")
    try:
        assert isinstance(build_bm25(repository), SQLiteFTS5BM25Retriever)
        monkeypatch.setenv("RAG_BM25_BACKEND", "python")
        assert isinstance(build_bm25(repository), BM25Retriever)
        assert isinstance(build_bm25(InMemoryRAGRepository()), BM25Retriever)
    finally:
        repository.close()


def test_fts5_does_not_silently_fall_back_for_an_incompatible_repository(monkeypatch):
    monkeypatch.setenv("RAG_BM25_BACKEND", "fts5")
    with pytest.raises(ValueError, match="SQLiteRAGRepository"):
        build_bm25(InMemoryRAGRepository())


def test_default_vector_backend_is_native_and_numpy_is_an_explicit_switch(monkeypatch):
    pytest.importorskip("faiss")
    from agent.state.faiss_store import FaissVectorStore

    monkeypatch.delenv("RAG_VECTOR_BACKEND", raising=False)
    assert isinstance(build_dense_store(), FaissVectorStore)
    monkeypatch.setenv("RAG_VECTOR_BACKEND", "numpy")
    assert isinstance(build_dense_store(), NumPyVectorStore)


@pytest.mark.parametrize("variable", ["RAG_BM25_BACKEND", "RAG_VECTOR_BACKEND"])
def test_unknown_backend_fails_loudly_instead_of_changing_retrieval(variable, monkeypatch):
    monkeypatch.setenv(variable, "misspelled")
    with pytest.raises(ValueError, match=variable):
        build_bm25(InMemoryRAGRepository()) if variable == "RAG_BM25_BACKEND" else build_dense_store()
