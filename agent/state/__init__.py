"""State Layer — manages WHAT the agent knows.

Components:
    - ExecutionContext: messages, steps, budget, run_id — all mutable run state
    - ShortTermMemory: sliding window + summarization fallback
    - LongTermMemory: persistent-capable vector recall
    - VectorStore: pluggable backends (NumPy / SQLite / Chroma / future FAISS, Qdrant)
    - CheckpointStore: durable discovery and exclusive ownership of unfinished runs
"""

from .checkpoints import (
    CheckpointStore,
    InMemoryCheckpointStore,
    RunCheckpoint,
    RunStatus,
    SQLiteCheckpointStore,
)
from .chroma_store import ChromaVectorStore, VectorStoreConfigurationError
from .context import ExecutionContext, Step
from .faiss_store import FaissVectorStore
from .memory import LongTermMemory, MemoryRecord, ShortTermMemory
from .steering import (
    InMemorySteeringStore,
    SQLiteSteeringStore,
    Steering,
    SteeringClosedError,
    SteeringNotFoundError,
    SteeringOwnershipError,
    SteeringRunStatus,
    SteeringStatus,
    SteeringStore,
    get_steering,
    use_steering,
)
from .store import BaseVectorStore, NumPyVectorStore, SQLiteVectorStore

__all__ = [
    "BaseVectorStore",
    "CheckpointStore",
    "ChromaVectorStore",
    "ExecutionContext",
    "FaissVectorStore",
    "InMemoryCheckpointStore",
    "InMemorySteeringStore",
    "LongTermMemory",
    "MemoryRecord",
    "NumPyVectorStore",
    "RunCheckpoint",
    "RunStatus",
    "SQLiteCheckpointStore",
    "SQLiteSteeringStore",
    "SQLiteVectorStore",
    "ShortTermMemory",
    "Steering",
    "SteeringClosedError",
    "SteeringNotFoundError",
    "SteeringOwnershipError",
    "SteeringRunStatus",
    "SteeringStatus",
    "SteeringStore",
    "Step",
    "VectorStoreConfigurationError",
    "get_steering",
    "use_steering",
]
