"""Policy-controlled agent memory public API."""

from .consolidation import (
    ConservativeMemoryConsolidator,
    ConsolidationDecision,
    LLMMemoryConsolidator,
    MemoryConsolidator,
)
from .context import SessionContextProvider
from .definitions import MemoryDefinitionStore, MemoryFactDefinition
from .dictionary import (
    InMemorySemanticDictionaryStore,
    SQLiteSemanticDictionaryStore,
    SemanticDictionary,
    SemanticDictionaryEntry,
    SemanticDictionaryHit,
    SemanticDictionaryStore,
)
from .embeddings import (
    EmbeddingProvider,
    LLMEmbeddingProvider,
    OpenAICompatibleEmbeddingProvider,
)
from .errors import (
    MemoryConfigurationError,
    MemoryError,
    MemoryNotFoundError,
    MemoryProtectedError,
)
from .extraction import LLMMemoryExtractor
from .fact_keys import COMMON_FACT_DEFINITIONS, is_canonical_fact_key, validate_fact_key
from .index import InMemoryVectorIndex, MemoryVectorIndex, VectorHit
from .integrity import ContextIntegrityError
from .manager import MemoryManager
from .models import (
    MemoryAction,
    MemoryCandidate,
    MemoryDecision,
    MemoryEvidenceKind,
    MemoryKind,
    MemoryProposal,
    MemoryProposalStatus,
    MemoryRecord,
    MemorySearchResult,
    MemoryStatus,
    RetentionPolicy,
    RunCompletedEvent,
    Sensitivity,
    SummarySnapshot,
)
from .policy import (
    DefaultMemoryPolicy,
    ExplicitRequestMemoryExtractor,
    MemoryExtractor,
    MemoryPolicy,
    NoopMemoryExtractor,
)
from .repository import (
    InMemoryMemoryRepository,
    MemoryRepository,
    SQLiteMemoryRepository,
)
from .session import InMemorySessionStore, SessionMemoryStore, SQLiteSessionStore

__all__ = [
    "COMMON_FACT_DEFINITIONS",
    "ConservativeMemoryConsolidator",
    "ConsolidationDecision",
    "ContextIntegrityError",
    "DefaultMemoryPolicy",
    "EmbeddingProvider",
    "ExplicitRequestMemoryExtractor",
    "InMemoryMemoryRepository",
    "InMemorySemanticDictionaryStore",
    "InMemorySessionStore",
    "InMemoryVectorIndex",
    "LLMEmbeddingProvider",
    "LLMMemoryConsolidator",
    "LLMMemoryExtractor",
    "MemoryAction",
    "MemoryCandidate",
    "MemoryConfigurationError",
    "MemoryConsolidator",
    "MemoryDecision",
    "MemoryDefinitionStore",
    "MemoryError",
    "MemoryEvidenceKind",
    "MemoryExtractor",
    "MemoryFactDefinition",
    "MemoryKind",
    "MemoryManager",
    "MemoryNotFoundError",
    "MemoryPolicy",
    "MemoryProposal",
    "MemoryProposalStatus",
    "MemoryProtectedError",
    "MemoryRecord",
    "MemoryRepository",
    "MemorySearchResult",
    "MemoryStatus",
    "MemoryVectorIndex",
    "NoopMemoryExtractor",
    "OpenAICompatibleEmbeddingProvider",
    "RetentionPolicy",
    "RunCompletedEvent",
    "SQLiteMemoryRepository",
    "SQLiteSemanticDictionaryStore",
    "SQLiteSessionStore",
    "SemanticDictionary",
    "SemanticDictionaryEntry",
    "SemanticDictionaryHit",
    "SemanticDictionaryStore",
    "Sensitivity",
    "SessionContextProvider",
    "SessionMemoryStore",
    "SummarySnapshot",
    "VectorHit",
    "is_canonical_fact_key",
    "validate_fact_key",
]
