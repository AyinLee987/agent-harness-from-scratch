"""Governed, hybrid RAG subsystem."""

from .chunking import ChunkValidation, MedicalParentChildChunker, approximate_tokens, normalize_document_text
from .context import RAGContextProvider, create_rag_search_tool
from .decomposition import LLMQueryDecomposer, QueryDecomposer, QueryDecomposition
from .embedding_cache import CachedEmbeddingProvider
from .fts import SQLiteFTS5BM25Retriever
from .ingestion import DocumentIndexer, RAGIngestionService
from .models import (
    Chunk, Citation, Document, DocumentStatus, Evidence, EvidenceBundle, EvidenceConflict, EvidenceContext,
    EvidenceStatus, IngestionResult, MedicalQuery, RetrievalFilters, RetrievalHit,
)
from .pipeline import CitationCounter, RAGConfig, RAGPipeline, assemble_evidence_context, format_evidence_context
from .parsing import (
    AssetStore, ContentBlock, DocumentParser, HTTPDocumentParser, InMemoryAssetStore,
    InMemoryDocumentParser, LocalAssetStore, LocalTextParser, PaddleOCRParser, PaddleOCRPendingJob,
    ParsedDocument, ParseLimits, ParserRegistry, PypdfParser, SourceAsset, SourceRegion,
)
from .query import MedicalQueryPlanner
from .repository import InMemoryRAGRepository, RAGRepository, SQLiteRAGRepository, content_checksum
from .rerank import CallableReranker, HeuristicReranker, LLMReranker, Reranker
from .retrieval import BM25Retriever, DenseRetriever, Retriever, reciprocal_rank_fusion, tokenize

__all__ = [
    "AssetStore", "ContentBlock", "DocumentParser", "HTTPDocumentParser",
    "InMemoryAssetStore", "InMemoryDocumentParser", "LocalAssetStore", "LocalTextParser",
    "PaddleOCRParser", "PaddleOCRPendingJob", "ParsedDocument", "ParseLimits", "ParserRegistry", "PypdfParser", "SourceAsset", "SourceRegion",
    "BM25Retriever", "CachedEmbeddingProvider", "CallableReranker", "Chunk", "ChunkValidation", "Citation",
    "CitationCounter",
    "DenseRetriever", "Document", "DocumentIndexer", "DocumentStatus", "Evidence",
    "EvidenceBundle", "EvidenceConflict", "EvidenceContext", "EvidenceStatus", "HeuristicReranker",
    "InMemoryRAGRepository", "IngestionResult", "LLMQueryDecomposer", "LLMReranker",
    "MedicalParentChildChunker", "MedicalQuery", "MedicalQueryPlanner", "QueryDecomposer",
    "QueryDecomposition", "RAGConfig", "RAGContextProvider",
    "RAGIngestionService", "RAGPipeline", "RAGRepository", "Reranker", "Retriever",
    "RetrievalFilters", "RetrievalHit", "SQLiteFTS5BM25Retriever", "SQLiteRAGRepository", "approximate_tokens", "assemble_evidence_context",
    "content_checksum", "create_rag_search_tool", "format_evidence_context",
    "normalize_document_text", "reciprocal_rank_fusion", "tokenize",
]
