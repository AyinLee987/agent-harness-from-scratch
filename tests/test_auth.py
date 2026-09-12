"""Account races must be resolved in the store, with no plaintext credentials."""

from __future__ import annotations

import hashlib
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from agent.auth import AccountExists, AuthService, InMemoryAuthStore, PasswordHasher, SQLiteAuthStore, User


class FastHasher(PasswordHasher):
    def hash(self, password: str) -> str:
        return "test-only:" + hashlib.sha256(password.encode()).hexdigest()

    def verify(self, password: str, encoded: str) -> bool:
        return self.hash(password) == encoded


@pytest.fixture(params=["memory", "sqlite"])
def store(request: pytest.FixtureRequest, tmp_path: Path):
    value = InMemoryAuthStore() if request.param == "memory" else SQLiteAuthStore(str(tmp_path / "auth.sqlite"))
    yield value
    value.close()


def test_real_password_hashes_are_salted_and_check_exact_passwords() -> None:
    hasher = PasswordHasher()
    first, second = hasher.hash("A long test password!"), hasher.hash("A long test password!")
    assert first != second
    assert "A long test password!" not in first
    assert hasher.verify("A long test password!", first)
    assert not hasher.verify("A long test password?", first)
    assert not hasher.verify("anything", "scrypt-v1$malformed$value")


def test_unique_registration_is_atomic(store) -> None:
    def create(index: int) -> bool:
        try:
            store.create_user(User(str(index), "alice", "hashed", time.time()))
            return True
        except AccountExists:
            return False
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(create, range(16)))
    assert sum(results) == 1
    assert store.find_user("alice") is not None


def test_sessions_expire_revoke_and_do_not_expose_raw_tokens(store) -> None:
    service = AuthService(store, hasher=FastHasher())
    user = service.register("Alice", "long-test-password", "local")
    assert user.username == "alice"
    assert set(user.public()) == {"user_id", "username"}
    assert user.password_hash not in repr(user)
    assert service.login("alice", "wrong-test-password", "local") is None
    assert service.login("missing", "wrong-test-password", "local") is None
    result = service.login("ALICE", "long-test-password", "local")
    assert result is not None
    _, token = result
    assert service.authenticate(token) == user
    assert store.resolve_session(token, time.time()) is None
    assert store.resolve_session(service.token_hash(token), time.time() + 43201) is None
    service.logout(token)
    assert service.authenticate(token) is None


def test_concurrent_sessions_remain_bounded_and_rate_admission_is_atomic(store) -> None:
    store.create_user(User("alice-id", "alice", "hash"))
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: store.save_session(str(i), "alice-id", 200, 100 + i / 100), range(20)))
        admitted = list(pool.map(lambda i: store.admit([("same", 3, 60)], 100), range(20)))
    assert sum(store.resolve_session(str(i), 101) is not None for i in range(20)) == 5
    assert sum(admitted) == 3
    assert store.admit([("same", 3, 60)], 160)


def test_resource_ownership_cannot_be_reassigned(store) -> None:
    for name in ("alice", "bob"):
        store.create_user(User(name, name, "hash"))
    store.own_resource("run", "shared-id", "alice")
    with pytest.raises(ValueError):
        store.own_resource("run", "shared-id", "bob")
    assert store.resource_owner("run", "shared-id") == "alice"


def test_sqlite_connections_share_atomic_registration_limits_and_durable_sessions(tmp_path: Path) -> None:
    path = str(tmp_path / "accounts.sqlite")
    stores = [SQLiteAuthStore(path), SQLiteAuthStore(path)]
    def create(index: int) -> bool:
        try:
            stores[index % 2].create_user(User(str(index), "alice", "hash"))
            return True
        except AccountExists:
            return False
    try:
        with ThreadPoolExecutor(8) as pool:
            assert sum(pool.map(create, range(20))) == 1
            assert sum(pool.map(lambda i: stores[i % 2].admit([("global", 4, 60)], 10), range(20))) == 4
        user = stores[0].find_user("alice")
        assert user is not None
        stores[0].save_session("digest-only", user.user_id, time.time() + 100, time.time())
        stores[0].own_resource("run", "run-1", user.user_id)
    finally:
        for item in stores:
            item.close()
    reopened = SQLiteAuthStore(path)
    try:
        assert reopened.resolve_session("digest-only", time.time()) == user
        assert reopened.resource_owner("run", "run-1") == user.user_id
    finally:
        reopened.close()


@pytest.mark.parametrize("username,password", [("../escape", "long-test-password"), ("a", "long-test-password"), ("alice", "short"), ("alice", "x" * 129)])
def test_invalid_credentials_are_rejected(username: str, password: str) -> None:
    with pytest.raises(ValueError):
        AuthService(InMemoryAuthStore(), hasher=FastHasher()).register(username, password, "local")
