"""Startup must preserve source governance while rebuilding chunk versions."""

from __future__ import annotations

from agent import MockLLM
from agent.memory import LLMEmbeddingProvider
from agent.rag import DocumentStatus, MedicalParentChildChunker, RAGIngestionService, SQLiteRAGRepository


class _Embeddings(LLMEmbeddingProvider):
    def __init__(self):
        super().__init__(MockLLM(), model_id="test:hash")

    def close(self):
        pass


def test_startup_rechunks_without_overwriting_source_provenance(tmp_path, monkeypatch):
    import app.rag_ingest as ingest_cli
    import app.server as server

    source_dir = tmp_path / "sources"
    source_dir.mkdir()
    content = "# Official title\n\n## Symptoms\n\nA persistent cough needs evaluation.\n"
    (source_dir / "topic.md").write_text(content, encoding="utf-8")
    db_path = tmp_path / "rag.sqlite"
    repository = SQLiteRAGRepository(db_path)
    original = RAGIngestionService(
        repository, MedicalParentChildChunker(version="old-version"),
    ).ingest_text(
        logical_id="topic.md", title="Official title", content=content,
        source_url="https://medlineplus.gov/example.html", publisher="NLM",
        jurisdiction="US", language="en", version="2026-09-05",
        document_type="health_topic", metadata={"review_required": True},
    ).document
    repository.close()
    monkeypatch.setattr(ingest_cli, "build_rag_embeddings", _Embeddings)
    monkeypatch.setenv("ENABLE_RAG", "1")
    monkeypatch.setenv("ENABLE_LLM_RERANKER", "1")
    monkeypatch.setenv("ENABLE_RAG_QUERY_DECOMPOSITION", "0")
    monkeypatch.setenv("RAG_RERANK_MAX_PASSAGE_CHARS", "2000")
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "fake")
    monkeypatch.setenv("RAG_DB_PATH", str(db_path))
    monkeypatch.setenv("RAG_SOURCE_DIR", str(source_dir))
    for name in ("RAG_REPOSITORY", "RAG_PIPELINE", "RAG_INGESTION", "RAG_EMBEDDINGS"):
        monkeypatch.setattr(server, name, None)
    try:
        server._start_rag()
        active = server.RAG_REPOSITORY.list_documents(DocumentStatus.ACTIVE)
        assert len(active) == 1
        document = active[0]
        assert document.id != original.id
        assert document.chunker_version == MedicalParentChildChunker().version
        for attribute in (
            "logical_id", "title", "source_url", "publisher", "jurisdiction",
            "document_type", "language", "version", "metadata",
        ):
            assert getattr(document, attribute) == getattr(original, attribute)
        assert type(server.RAG_PIPELINE.reranker).__name__ == "LLMReranker"
        assert server.RAG_PIPELINE.reranker.max_passage_chars == 2000
    finally:
        if server.RAG_REPOSITORY is not None:
            server.RAG_REPOSITORY.close()
        if server.RAG_EMBEDDINGS is not None:
            server.RAG_EMBEDDINGS.close()
