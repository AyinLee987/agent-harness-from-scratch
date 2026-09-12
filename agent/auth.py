"""Keep account credentials and revocable sessions separate from agent memory."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
import threading
import time
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Protocol, Sequence, Tuple


@dataclass(frozen=True)
class User:
    user_id: str
    username: str
    password_hash: str = field(repr=False)
    created_at: float = 0.0

    def public(self) -> Dict[str, str]:
        return {"user_id": self.user_id, "username": self.username}


current_user: ContextVar[Optional[User]] = ContextVar("authenticated_user", default=None)


class AccountExists(ValueError):
    pass


class AuthRateLimited(RuntimeError):
    pass


class AuthStore(Protocol):
    def create_user(self, user: User) -> None: ...
    def find_user(self, username: str) -> Optional[User]: ...
    def save_session(self, token_hash: str, user_id: str, expires_at: float, now: float) -> None: ...
    def resolve_session(self, token_hash: str, now: float) -> Optional[User]: ...
    def revoke_session(self, token_hash: str) -> None: ...
    def admit(self, buckets: Sequence[Tuple[str, int, float]], now: float) -> bool: ...
    def own_resource(self, kind: str, resource_id: str, user_id: str) -> None: ...
    def resource_owner(self, kind: str, resource_id: str) -> Optional[str]: ...
    def close(self) -> None: ...


class InMemoryAuthStore:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._users: Dict[str, User] = {}
        self._sessions: Dict[str, Tuple[str, float, float]] = {}
        self._buckets: Dict[str, Tuple[float, int]] = {}
        self._owners: Dict[Tuple[str, str], str] = {}

    def create_user(self, user: User) -> None:
        with self._lock:
            if user.username in self._users or any(u.user_id == user.user_id for u in self._users.values()):
                raise AccountExists("Username is unavailable.")
            self._users[user.username] = user

    def find_user(self, username: str) -> Optional[User]:
        with self._lock:
            return self._users.get(username)

    def save_session(self, token_hash: str, user_id: str, expires_at: float, now: float) -> None:
        with self._lock:
            if not any(u.user_id == user_id for u in self._users.values()):
                raise ValueError("Unknown user.")
            self._sessions = {k: v for k, v in self._sessions.items() if v[1] > now}
            own = sorted((v[2], k) for k, v in self._sessions.items() if v[0] == user_id)
            for _, key in own[:max(0, len(own) - 4)]:
                del self._sessions[key]
            self._sessions[token_hash] = (user_id, expires_at, now)

    def resolve_session(self, token_hash: str, now: float) -> Optional[User]:
        with self._lock:
            session = self._sessions.get(token_hash)
            if session is None or session[1] <= now:
                self._sessions.pop(token_hash, None)
                return None
            return next((u for u in self._users.values() if u.user_id == session[0]), None)

    def revoke_session(self, token_hash: str) -> None:
        with self._lock:
            self._sessions.pop(token_hash, None)

    def admit(self, buckets: Sequence[Tuple[str, int, float]], now: float) -> bool:
        with self._lock:
            self._buckets = {k: v for k, v in self._buckets.items() if v[0] > now - 3600}
            updates = {}
            for key, limit, window in buckets:
                start, count = self._buckets.get(key, (now, 0))
                if now >= start + window:
                    start, count = now, 0
                if count >= limit:
                    return False
                updates[key] = (start, count + 1)
            self._buckets.update(updates)
            return True

    def own_resource(self, kind: str, resource_id: str, user_id: str) -> None:
        with self._lock:
            key = (kind, resource_id)
            if key in self._owners and self._owners[key] != user_id:
                raise ValueError("Resource ownership cannot change.")
            self._owners[key] = user_id

    def resource_owner(self, kind: str, resource_id: str) -> Optional[str]:
        with self._lock:
            return self._owners.get((kind, resource_id))

    def close(self) -> None:
        pass


class SQLiteAuthStore:
    """Short atomic transactions protect races across threads and server processes."""

    def __init__(self, db_path: str) -> None:
        if db_path != ":memory:":
            path = Path(db_path).expanduser().resolve()
            path.parent.mkdir(parents=True, exist_ok=True)
            db_path = str(path)
        self._conn = sqlite3.connect(db_path, timeout=5, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript("""
                CREATE TABLE IF NOT EXISTS auth_users (
                    user_id TEXT PRIMARY KEY, username TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL, created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS auth_sessions (
                    token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES auth_users(user_id),
                    expires_at REAL NOT NULL, created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS auth_sessions_user ON auth_sessions(user_id, created_at);
                CREATE INDEX IF NOT EXISTS auth_sessions_expiry ON auth_sessions(expires_at);
                CREATE TABLE IF NOT EXISTS auth_buckets (
                    bucket_key TEXT PRIMARY KEY, window_start REAL NOT NULL, attempts INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS auth_resources (
                    kind TEXT NOT NULL, resource_id TEXT NOT NULL,
                    user_id TEXT NOT NULL REFERENCES auth_users(user_id), PRIMARY KEY(kind, resource_id)
                );
            """)

    def create_user(self, user: User) -> None:
        with self._lock:
            try:
                self._conn.execute("INSERT INTO auth_users VALUES (?, ?, ?, ?)",
                                   (user.user_id, user.username, user.password_hash, user.created_at))
            except sqlite3.IntegrityError:
                raise AccountExists("Username is unavailable.") from None

    def find_user(self, username: str) -> Optional[User]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM auth_users WHERE username=?", (username,)).fetchone()
            return User(**dict(row)) if row else None

    def save_session(self, token_hash: str, user_id: str, expires_at: float, now: float) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute("DELETE FROM auth_sessions WHERE expires_at<=?", (now,))
                self._conn.execute("DELETE FROM auth_sessions WHERE token_hash IN (SELECT token_hash FROM auth_sessions WHERE user_id=? ORDER BY created_at DESC, token_hash DESC LIMIT -1 OFFSET 4)", (user_id,))
                self._conn.execute("INSERT INTO auth_sessions VALUES (?, ?, ?, ?)", (token_hash, user_id, expires_at, now))
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def resolve_session(self, token_hash: str, now: float) -> Optional[User]:
        with self._lock:
            row = self._conn.execute("SELECT u.* FROM auth_sessions s JOIN auth_users u USING(user_id) WHERE s.token_hash=? AND s.expires_at>?", (token_hash, now)).fetchone()
            return User(**dict(row)) if row else None

    def revoke_session(self, token_hash: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM auth_sessions WHERE token_hash=?", (token_hash,))

    def admit(self, buckets: Sequence[Tuple[str, int, float]], now: float) -> bool:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute("DELETE FROM auth_buckets WHERE window_start<?", (now - 3600,))
                for key, limit, window in buckets:
                    row = self._conn.execute("SELECT window_start, attempts FROM auth_buckets WHERE bucket_key=?", (key,)).fetchone()
                    start, count = (row[0], row[1]) if row and now < row[0] + window else (now, 0)
                    if count >= limit:
                        self._conn.execute("ROLLBACK")
                        return False
                    self._conn.execute("INSERT INTO auth_buckets VALUES (?, ?, ?) ON CONFLICT(bucket_key) DO UPDATE SET window_start=excluded.window_start, attempts=excluded.attempts", (key, start, count + 1))
                self._conn.execute("COMMIT")
                return True
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def own_resource(self, kind: str, resource_id: str, user_id: str) -> None:
        with self._lock:
            self._conn.execute("INSERT INTO auth_resources VALUES (?, ?, ?) ON CONFLICT DO NOTHING", (kind, resource_id, user_id))
            if self.resource_owner(kind, resource_id) != user_id:
                raise ValueError("Resource ownership cannot change.")

    def resource_owner(self, kind: str, resource_id: str) -> Optional[str]:
        with self._lock:
            row = self._conn.execute("SELECT user_id FROM auth_resources WHERE kind=? AND resource_id=?", (kind, resource_id)).fetchone()
            return row[0] if row else None

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class PasswordHasher:
    """Versioned scrypt hashes; salts and parameters travel with the digest."""

    def hash(self, password: str) -> str:
        salt = secrets.token_bytes(16)
        digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**17, r=8, p=1,
                                maxmem=192 * 1024 * 1024, dklen=32)
        return "scrypt-v1$" + salt.hex() + "$" + digest.hex()

    def verify(self, password: str, encoded: str) -> bool:
        parts = encoded.split("$")
        if len(parts) != 3 or parts[0] != "scrypt-v1" or len(parts[1]) != 32 or len(parts[2]) != 64:
            return False
        try:
            salt, expected = bytes.fromhex(parts[1]), bytes.fromhex(parts[2])
        except ValueError:
            return False
        actual = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**17, r=8, p=1,
                                maxmem=192 * 1024 * 1024, dklen=32)
        return hmac.compare_digest(actual, expected)


class AuthService:
    def __init__(self, store: AuthStore, *, session_seconds: float = 43200,
                 hasher: Optional[PasswordHasher] = None, max_hashes: int = 2) -> None:
        self.store = store
        self.session_seconds = session_seconds
        self.hasher = hasher or PasswordHasher()
        self.slots = threading.BoundedSemaphore(max_hashes)

    def credentials(self, username: str, password: str) -> Tuple[str, str]:
        username = username.strip().lower()
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{2,31}", username):
            raise ValueError("Username must contain 3-32 ASCII letters, digits, underscores or hyphens.")
        if not 12 <= len(password) <= 128 or len(password.encode("utf-8")) > 512:
            raise ValueError("Password must contain 12-128 characters (at most 512 UTF-8 bytes).")
        return username, password

    def _admit(self, action: str, username: str, address: str, now: float) -> None:
        key = lambda value: hashlib.sha256(value.encode()).hexdigest()
        if not self.store.admit([
            (action + ":global", 200, 60),
            (action + ":ip:" + key(address), 30 if action == "login" else 5, 60),
            (action + ":name:" + key(username), 10, 300),
        ], now):
            raise AuthRateLimited("Too many attempts. Try again later.")

    def register(self, username: str, password: str, address: str) -> User:
        username, password = self.credentials(username, password)
        self._admit("register", username, address, time.time())
        return self.provision(username, password)

    def provision(self, username: str, password: str) -> User:
        """Create an account from a trusted local administrator, without HTTP quotas."""
        username, password = self.credentials(username, password)
        user = User(uuid.uuid4().hex[:12], username, self.hasher.hash(password), time.time())
        self.store.create_user(user)
        return user

    def login(self, username: str, password: str, address: str) -> Optional[Tuple[User, str]]:
        username, password = self.credentials(username, password)
        now = time.time()
        self._admit("login", username, address, now)
        user = self.store.find_user(username)
        encoded = user.password_hash if user else "scrypt-v1$" + "00" * 16 + "$" + "00" * 32
        matches = self.hasher.verify(password, encoded)
        if user is None or not matches:
            return None
        token = secrets.token_urlsafe(32)
        now = time.time()
        self.store.save_session(self.token_hash(token), user.user_id, now + self.session_seconds, now)
        return user, token

    @staticmethod
    def token_hash(token: str) -> str:
        return hashlib.sha256(token.encode("ascii")).hexdigest()

    def authenticate(self, token: str) -> Optional[User]:
        if not re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
            return None
        return self.store.resolve_session(self.token_hash(token), time.time())

    def logout(self, token: str) -> None:
        if re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
            self.store.revoke_session(self.token_hash(token))
