from __future__ import annotations

import sqlite3

import pytest

from agent.auth import SQLiteAuthStore
from agent.experience.repository import SQLiteExperienceRepository
from agent.jobs.store import InMemoryJobStore, SQLiteJobStore
from agent.memory.dictionary import SQLiteSemanticDictionaryStore
from agent.memory.repository import SQLiteMemoryRepository
from agent.memory.session import InMemorySessionStore, SQLiteSessionStore
from agent.rag.repository import SQLiteRAGRepository
from agent.sandbox.store import SQLiteSandboxStore
from agent.state.checkpoints import InMemoryCheckpointStore, SQLiteCheckpointStore
from agent.state.steering import SQLiteSteeringStore
from app import storage

# (builder, implementation, environment variable, historical default path).
# The defaults are the literals app/server.py used before the factory existed;
# changing one would silently point an existing deployment at an empty file.
BUILDERS = [
    (storage.build_auth_store, SQLiteAuthStore, "AUTH_DB_PATH", "data/auth.sqlite"),
    (storage.build_session_store, SQLiteSessionStore, "SESSION_DB_PATH", "data/sessions.sqlite"),
    (storage.build_experience_repository, SQLiteExperienceRepository, "EXPERIENCE_DB_PATH", "data/experience.sqlite"),
    (storage.build_checkpoint_store, SQLiteCheckpointStore, "CHECKPOINT_DB_PATH", "data/checkpoints.sqlite"),
    (storage.build_steering_store, SQLiteSteeringStore, "STEERING_DB_PATH", "data/steering.sqlite"),
    (storage.build_job_store, SQLiteJobStore, "JOBS_DB_PATH", "data/jobs.sqlite"),
    (storage.build_sandbox_store, SQLiteSandboxStore, "SANDBOX_DB_PATH", "data/sandboxes.sqlite"),
    (storage.build_memory_repository, SQLiteMemoryRepository, "MEMORY_DB_PATH", "data/memory.sqlite"),
    (storage.build_semantic_dictionary_store, SQLiteSemanticDictionaryStore,
     "MEMORY_DICTIONARY_DB_PATH", "data/memory_dictionary.sqlite"),
    (storage.build_rag_repository, SQLiteRAGRepository, "RAG_DB_PATH", "data/rag.sqlite"),
]
IDS = [env for _builder, _cls, env, _default in BUILDERS]


def _field_for(env: str) -> str:
    return env.lower()


def test_defaults_match_the_paths_the_server_used_before():
    settings = storage.StorageSettings.from_env({})
    assert settings.backend == "sqlite"
    for _builder, _cls, env, default in BUILDERS:
        assert getattr(settings, _field_for(env)) == default


@pytest.mark.parametrize("builder,cls,env,_default", BUILDERS, ids=IDS)
def test_builder_opens_the_configured_path(monkeypatch, tmp_path, builder, cls, env, _default):
    path = tmp_path / "nested" / f"{env.lower()}.sqlite"
    path.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv(env, str(path))
    store = builder()
    try:
        assert isinstance(store, cls)
        assert path.exists()
    finally:
        store.close()


def test_settings_are_read_at_call_time_not_cached(monkeypatch, tmp_path):
    # Tests retarget stores between cases with setenv; a cached settings
    # object would keep writing to the first case's file.
    first, second = tmp_path / "first.sqlite", tmp_path / "second.sqlite"
    monkeypatch.setenv("JOBS_DB_PATH", str(first))
    storage.build_job_store().close()
    monkeypatch.setenv("JOBS_DB_PATH", str(second))
    storage.build_job_store().close()
    assert first.exists() and second.exists()


def test_explicit_settings_take_precedence_over_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBS_DB_PATH", str(tmp_path / "from-env.sqlite"))
    explicit = storage.StorageSettings.from_env({"JOBS_DB_PATH": str(tmp_path / "explicit.sqlite")})
    storage.build_job_store(explicit).close()
    assert (tmp_path / "explicit.sqlite").exists()
    assert not (tmp_path / "from-env.sqlite").exists()


def test_rag_builder_creates_the_parent_directory(monkeypatch, tmp_path):
    path = tmp_path / "missing" / "dir" / "rag.sqlite"
    monkeypatch.setenv("RAG_DB_PATH", str(path))
    storage.build_rag_repository().close()
    assert path.exists()


@pytest.mark.parametrize("value", ["SQLite", " sqlite ", "sqlite"])
def test_backend_name_is_normalized(value):
    assert storage.StorageSettings.from_env({"STORAGE_BACKEND": value}).backend == "sqlite"


@pytest.mark.parametrize("value", ["postgres", "sqlit", ""])
def test_unknown_backend_fails_when_settings_load(value):
    with pytest.raises(ValueError, match="STORAGE_BACKEND"):
        storage.StorageSettings.from_env({"STORAGE_BACKEND": value})


def test_unknown_backend_fails_before_opening_any_file(monkeypatch, tmp_path):
    path = tmp_path / "jobs.sqlite"
    monkeypatch.setenv("STORAGE_BACKEND", "postgres")
    monkeypatch.setenv("JOBS_DB_PATH", str(path))
    with pytest.raises(ValueError, match="STORAGE_BACKEND"):
        storage.build_job_store()
    assert not path.exists()


def test_busy_errors_cover_sqlite_lock_contention():
    # app/auth.py and app/sandbox.py map these to HTTP 503.
    assert issubclass(sqlite3.OperationalError, storage.BUSY_ERRORS)


def test_close_store_closes_durable_stores(tmp_path):
    store = SQLiteJobStore(str(tmp_path / "jobs.sqlite"))
    storage.close_store(store)
    with pytest.raises(sqlite3.ProgrammingError):
        store.get("any")


@pytest.mark.parametrize("store", [InMemoryJobStore(), InMemorySessionStore(), InMemoryCheckpointStore()])
def test_close_store_is_a_no_op_without_close(store):
    storage.close_store(store)
