"""Choose durable storage implementations in one place.

Every store in ``agent/`` is already written against a Protocol, with an
in-memory and a SQLite implementation. What was missing is a single place
that decides *which* implementation the server gets: ``app/server.py`` built
each ``SQLite*`` class inline, reading its path from the environment at the
construction site. Adding a backend meant finding and editing every one of
those sites.

This module is that single place. ``STORAGE_BACKEND`` selects the backend and
is validated when settings are loaded, so a typo fails at startup instead of
at the first request that touches storage. Only ``sqlite`` exists today.

Settings are read from the environment at call time, never cached: tests
point individual stores at temporary files with ``monkeypatch.setenv``
between cases, and a cached value would silently keep the previous path.

The RAG corpus tools under ``app/rag_*.py`` take an explicit ``--db`` path and
are SQLite-specific by design (``rag_rebuild`` works on SQLite pages and
PRAGMAs), so they do not go through this module.
"""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Tuple, Type

from agent.auth import AuthStore, SQLiteAuthStore
from agent.experience.repository import ExperienceRepository, SQLiteExperienceRepository
from agent.jobs.store import JobStore, SQLiteJobStore
from agent.memory.dictionary import SemanticDictionaryStore, SQLiteSemanticDictionaryStore
from agent.memory.repository import MemoryRepository, SQLiteMemoryRepository
from agent.memory.session import SessionMemoryStore, SQLiteSessionStore
from agent.rag.repository import SQLiteRAGRepository
from agent.sandbox.store import SandboxStore, SQLiteSandboxStore
from agent.state.checkpoints import CheckpointStore, SQLiteCheckpointStore
from agent.state.steering import SQLiteSteeringStore, SteeringStore

SUPPORTED_BACKENDS = ("sqlite",)

#: Exceptions any supported backend raises when storage is temporarily unable
#: to serve, mapped to HTTP 503 by the app layer. A union over *all* supported
#: backends, so callers need not know which one is active; each new backend
#: adds its own lock-timeout error here.
BUSY_ERRORS: Tuple[Type[BaseException], ...] = (sqlite3.OperationalError,)


@dataclass(frozen=True)
class StorageSettings:
    backend: str
    auth_db_path: str
    session_db_path: str
    experience_db_path: str
    checkpoint_db_path: str
    jobs_db_path: str
    sandbox_db_path: str
    memory_db_path: str
    memory_dictionary_db_path: str
    rag_db_path: str
    steering_db_path: str = "data/steering.sqlite"

    @classmethod
    def from_env(cls, environ: Optional[Mapping[str, str]] = None) -> "StorageSettings":
        env = os.environ if environ is None else environ
        backend = env.get("STORAGE_BACKEND", "sqlite").strip().lower()
        if backend not in SUPPORTED_BACKENDS:
            raise ValueError(
                f"STORAGE_BACKEND must be one of {', '.join(SUPPORTED_BACKENDS)}; got {backend!r}."
            )
        return cls(
            backend=backend,
            auth_db_path=env.get("AUTH_DB_PATH", "data/auth.sqlite"),
            session_db_path=env.get("SESSION_DB_PATH", "data/sessions.sqlite"),
            experience_db_path=env.get("EXPERIENCE_DB_PATH", "data/experience.sqlite"),
            checkpoint_db_path=env.get("CHECKPOINT_DB_PATH", "data/checkpoints.sqlite"),
            jobs_db_path=env.get("JOBS_DB_PATH", "data/jobs.sqlite"),
            sandbox_db_path=env.get("SANDBOX_DB_PATH", "data/sandboxes.sqlite"),
            memory_db_path=env.get("MEMORY_DB_PATH", "data/memory.sqlite"),
            memory_dictionary_db_path=env.get(
                "MEMORY_DICTIONARY_DB_PATH", "data/memory_dictionary.sqlite",
            ),
            rag_db_path=env.get("RAG_DB_PATH", "data/rag.sqlite"),
            steering_db_path=env.get("STEERING_DB_PATH", "data/steering.sqlite"),
        )


def _settings(settings: Optional[StorageSettings]) -> StorageSettings:
    return StorageSettings.from_env() if settings is None else settings


def build_auth_store(settings: Optional[StorageSettings] = None) -> AuthStore:
    return SQLiteAuthStore(_settings(settings).auth_db_path)


def build_session_store(settings: Optional[StorageSettings] = None) -> SessionMemoryStore:
    return SQLiteSessionStore(_settings(settings).session_db_path)


def build_experience_repository(settings: Optional[StorageSettings] = None) -> ExperienceRepository:
    return SQLiteExperienceRepository(_settings(settings).experience_db_path)


def build_checkpoint_store(settings: Optional[StorageSettings] = None) -> CheckpointStore:
    return SQLiteCheckpointStore(_settings(settings).checkpoint_db_path)


def build_steering_store(settings: Optional[StorageSettings] = None) -> SteeringStore:
    return SQLiteSteeringStore(_settings(settings).steering_db_path)


def build_job_store(settings: Optional[StorageSettings] = None) -> JobStore:
    return SQLiteJobStore(_settings(settings).jobs_db_path)


def build_sandbox_store(settings: Optional[StorageSettings] = None) -> SandboxStore:
    return SQLiteSandboxStore(_settings(settings).sandbox_db_path)


def build_memory_repository(settings: Optional[StorageSettings] = None) -> MemoryRepository:
    return SQLiteMemoryRepository(_settings(settings).memory_db_path)


def build_semantic_dictionary_store(
    settings: Optional[StorageSettings] = None,
) -> SemanticDictionaryStore:
    return SQLiteSemanticDictionaryStore(_settings(settings).memory_dictionary_db_path)


def build_rag_repository(settings: Optional[StorageSettings] = None) -> SQLiteRAGRepository:
    """Return the concrete SQLite repository: FTS5 retrieval and the rebuild
    tooling both require it, so RAG is not abstracted over backends."""

    path = Path(_settings(settings).rag_db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return SQLiteRAGRepository(path)


def close_store(store: object) -> None:
    """Close ``store`` if its implementation holds resources.

    Durable implementations expose ``close()``; the in-memory ones do not.
    Checking for the method rather than for ``SQLite*`` types means a new
    backend's connections are released at shutdown without editing callers.
    """

    close = getattr(store, "close", None)
    if callable(close):
        close()
