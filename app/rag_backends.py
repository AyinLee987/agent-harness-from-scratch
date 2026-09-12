"""Use the same explicit retrieval backend choices for HTTP and CLI ingestion."""

from __future__ import annotations

import os
from typing import Union

from agent.rag.fts import SQLiteFTS5BM25Retriever
from agent.rag.repository import RAGRepository, SQLiteRAGRepository
from agent.rag.retrieval import BM25Retriever
from agent.state.store import BaseVectorStore, NumPyVectorStore


def build_bm25(repository: RAGRepository) -> Union[BM25Retriever, SQLiteFTS5BM25Retriever]:
    backend = os.getenv("RAG_BM25_BACKEND", "fts5").strip().lower()
    if backend == "python":
        return BM25Retriever(repository)
    if backend == "fts5":
        if not isinstance(repository, SQLiteRAGRepository):
            raise ValueError("RAG_BM25_BACKEND=fts5 requires SQLiteRAGRepository.")
        return SQLiteFTS5BM25Retriever(repository)
    raise ValueError("RAG_BM25_BACKEND must be fts5 or python.")


def build_dense_store() -> BaseVectorStore:
    backend = os.getenv("RAG_VECTOR_BACKEND", "faiss").strip().lower()
    if backend == "numpy":
        return NumPyVectorStore()
    if backend == "faiss":
        from agent.state.faiss_store import FaissVectorStore

        return FaissVectorStore()
    raise ValueError("RAG_VECTOR_BACKEND must be faiss or numpy.")
