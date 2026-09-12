"""Use SQLite's native inverted index without changing RAG token boundaries."""

from __future__ import annotations

from typing import List, Sequence

from agent.execution_control import check_execution_control

from .models import Chunk, Document, MedicalQuery, RetrievalHit
from .repository import SQLiteRAGRepository
from .retrieval import tokenize


def _encode_token(token: str) -> str:
    # ASCII hex keeps Chinese unigrams/bigrams and numeric punctuation intact
    # through SQLite's tokenizer, and cannot inject MATCH query operators.
    return "t" + token.encode("utf-8").hex()


def _chunk_terms(chunk: Chunk) -> str:
    text = chunk.contextual_text
    if chunk.metadata.get("table_id"):
        text += "\n" + chunk.text
    return " ".join(_encode_token(term) for term in tokenize(text))


class SQLiteFTS5BM25Retriever:
    """Native BM25 over ACTIVE children, with all filters applied before TopK.

    FTS5 uses k1=1.2, b=0.75 and its own IDF floor; scores and some ordering
    differ from the Python reference. Negating its score keeps higher better.
    """

    name = "bm25"

    def __init__(self, repository: SQLiteRAGRepository) -> None:
        self.repository = repository
        repository.initialize_lexical_index()

    def rebuild(self) -> None:
        self.repository.rebuild_lexical_index(_chunk_terms)

    def index_document(self, document: Document, chunks: Sequence[Chunk]) -> None:
        if any(chunk.document_id != document.id for chunk in chunks):
            raise ValueError("Indexed chunks must belong to the supplied document.")
        self.repository.index_lexical_chunks(chunks, _chunk_terms)

    def search(self, query: MedicalQuery, limit: int = 20) -> List[RetrievalHit]:
        check_execution_control()
        if limit <= 0:
            return []
        terms = tokenize(" ".join(query.lexical_queries) or query.normalized)
        # Repeated terms retain the reference query-frequency weighting.
        match = " OR ".join(_encode_token(term) for term in terms)
        hits = self.repository.search_lexical_index(match, query.filters, limit)
        return [RetrievalHit(chunk_id, score, rank, self.name) for rank, (chunk_id, score) in enumerate(hits, 1)]
