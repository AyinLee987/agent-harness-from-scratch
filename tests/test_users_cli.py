"""Administrator provisioning never exposes a public signup or password argument."""

from __future__ import annotations

import hashlib

import pytest

from agent.auth import AuthService, PasswordHasher, SQLiteAuthStore
from app import users
from app.config import AuthConfig, load_agent_config


class FastHasher(PasswordHasher):
    def hash(self, password: str) -> str:
        return "test-only:" + hashlib.sha256(password.encode()).hexdigest()


def test_administrator_can_create_accounts_while_server_store_is_open(tmp_path, monkeypatch, capsys) -> None:
    path = str(tmp_path / "accounts.sqlite")
    monkeypatch.setenv("AUTH_DB_PATH", path)
    monkeypatch.setattr(users, "load_dotenv", lambda: None)
    monkeypatch.setattr(users, "AuthService", lambda store: AuthService(store, hasher=FastHasher()))
    secret = "Disposable-test-password"
    monkeypatch.setattr(users.getpass, "getpass", lambda prompt: secret)
    server_store = SQLiteAuthStore(path)
    try:
        for index in range(6):
            assert users.main(["USER_" + str(index)]) == 0
            record = server_store.find_user("user_" + str(index))
            assert record is not None and record.password_hash != secret
        with pytest.raises(SystemExit) as error:
            users.main(["USER_0"])
        assert error.value.code == 2
        captured = capsys.readouterr()
        assert secret not in captured.out + captured.err
        assert "Username is unavailable" in captured.err
    finally:
        server_store.close()


def test_mismatched_passwords_do_not_create_database(tmp_path, monkeypatch) -> None:
    path = tmp_path / "accounts.sqlite"
    monkeypatch.setenv("AUTH_DB_PATH", str(path))
    monkeypatch.setattr(users, "load_dotenv", lambda: None)
    responses = iter(["Disposable-test-password", "different-password"])
    monkeypatch.setattr(users.getpass, "getpass", lambda prompt: next(responses))
    with pytest.raises(SystemExit):
        users.main(["alice"])
    assert not path.exists()


def test_authentication_defaults_to_administrator_created_accounts(tmp_path) -> None:
    assert AuthConfig().enabled and not AuthConfig().allow_registration
    config = load_agent_config(tmp_path / "missing.yaml")
    assert config.auth.enabled and not config.auth.allow_registration
    with pytest.raises(ValueError):
        AuthConfig(max_parallel_hashes=0)
    with pytest.raises(ValueError):
        AuthConfig(enabled="false")
