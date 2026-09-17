"""Keep persistent user workspaces outside the lifetime of their execution VM."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import stat
from typing import Dict, Optional


_USER_ID = re.compile(r"[A-Za-z0-9_-]{1,128}", re.ASCII)
_MARKER = re.compile(r"[a-f0-9]{32}", re.ASCII)
_MARKER_NAME = ".harness-workspace"
_RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL", *("COM" + str(n) for n in range(1, 10)),
                   *("LPT" + str(n) for n in range(1, 10))}


def validate_scope_id(value: str, kind: str) -> str:
    if (not isinstance(value, str) or _USER_ID.fullmatch(value) is None
            or value.upper() in _RESERVED_NAMES):
        raise ValueError("Sandbox " + kind + " ID must contain 1-128 ASCII letters, digits, '_' or '-' "
                         "and must not be a reserved device name.")
    return value


def _resolved_path(path: Path) -> Path:
    resolved = path.resolve()
    value = str(resolved)
    # Windows can retain this prefix when a missing directory appears during resolution.
    if os.name == "nt" and value.startswith("\\\\?\\"):
        value = "\\\\" + value[8:] if value.startswith("\\\\?\\UNC\\") else value[4:]
        return Path(value)
    return resolved

def _reject_links(path: Path) -> None:
    for item in (path, *path.parents):
        if item.is_symlink() or getattr(item, "is_junction", lambda: False)():
            raise ValueError("Sandbox file paths must not contain symbolic links or junctions.")


def _host_root(value: str) -> PurePosixPath:
    path = PurePosixPath(value)
    if (not value or not path.is_absolute() or path == PurePosixPath("/")
            or ".." in path.parts or "\\" in value or "\x00" in value
            or value.startswith("//")):
        raise ValueError("Sandbox host file root must be an absolute POSIX directory without '..'.")
    return path


class SandboxFiles:
    """Resolve one owner's host directory without granting host execution access."""

    def __init__(self, file_platform: str = "sandbox", file_root: str = "data/sandbox_files",
                 host_file_root: Optional[str] = None) -> None:
        if file_platform not in ("local", "sandbox"):
            raise ValueError("SANDBOX_FILE_PLATFORM must be 'local' or 'sandbox'.")
        self.file_platform = file_platform
        self.file_root: Optional[Path] = None
        self.host_file_root: Optional[str] = None
        if file_platform == "sandbox":
            return
        if not file_root or not str(file_root).strip():
            raise ValueError("Sandbox file root must not be empty.")
        original = Path(file_root).expanduser().absolute()
        _reject_links(original)
        root = _resolved_path(original)
        if root in (Path(root.anchor), Path.home().resolve(), Path.cwd().resolve()):
            raise ValueError("Sandbox file root must be a dedicated directory.")
        self.file_root = root
        if host_file_root is None:
            if os.name == "nt":
                if not re.fullmatch(r"[A-Za-z]:", root.drive):
                    raise ValueError("Windows network paths require an explicit sandbox host file root.")
                host_file_root = "/mnt/" + root.drive[0].lower() + "/" + "/".join(root.parts[1:])
            else:
                host_file_root = root.as_posix()
        self.host_file_root = str(_host_root(host_file_root))

    def signature(self, user_id: str, session_id: str = "default") -> str:
        """Identify the owner, conversation, and mapping before reusing a VM."""
        validate_scope_id(user_id, "user")
        validate_scope_id(session_id, "session")
        value = json.dumps(["session-v1", self.file_platform, str(self.file_root),
                            str(self.host_file_root), user_id, session_id], separators=(",", ":"))
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    @staticmethod
    def _directory(parent: Path, name: str) -> Path:
        path = parent / name
        _reject_links(path)
        if _resolved_path(path).parent != parent:
            raise ValueError("Sandbox directory escaped the configured file root.")
        if path.exists():
            for existing in parent.iterdir():
                if existing.name != name and existing.name.casefold() == name.casefold():
                    if existing.samefile(path):
                        raise ValueError("Sandbox directory aliases another owner or session.")
        return path

    def local_path(self, user_id: str, session_id: str = "default") -> Path:
        validate_scope_id(user_id, "user")
        validate_scope_id(session_id, "session")
        if self.file_root is None:
            raise ValueError("Sandbox-only files have no application host directory.")
        owner = self._directory(self.file_root, user_id)
        return self._directory(owner, session_id)

    def prepare(self, user_id: str, session_id: str = "default") -> Dict[str, str]:
        path = self.local_path(user_id, session_id)
        path.mkdir(parents=True, exist_ok=True)
        path = self.local_path(user_id, session_id)
        for name in ("output", "workspace", "upload"):
            directory = self._directory(path, name)
            directory.mkdir(exist_ok=True)
            self._directory(path, name)
        marker = self._read_marker(path / _MARKER_NAME)
        if marker is None:
            marker = secrets.token_hex(16)
            temporary = path / (_MARKER_NAME + "-" + secrets.token_hex(16))
            try:
                descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(descriptor, "w", encoding="ascii", newline="") as stream:
                    stream.write(marker)
                    stream.flush()
                    os.fsync(stream.fileno())
                self.local_path(user_id, session_id)
                try:
                    # Publishing a complete inode prevents partially read concurrent markers.
                    os.link(temporary, path / _MARKER_NAME)
                except FileExistsError:
                    pass
            finally:
                temporary.unlink(missing_ok=True)
            marker = self._read_marker(path / _MARKER_NAME)
            if marker is None:
                raise ValueError("Sandbox workspace marker disappeared during preparation.")
        assert self.host_file_root is not None
        return {"key": self.signature(user_id, session_id), "marker": marker,
                "host_path": str(PurePosixPath(self.host_file_root) / user_id / session_id)}

    @staticmethod
    def _read_marker(path: Path) -> Optional[str]:
        _reject_links(path)
        try:
            descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
                                 | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0))
        except FileNotFoundError:
            return None
        with os.fdopen(descriptor, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError("Sandbox workspace marker must be a regular file.")
            value = stream.read(64)
        try:
            marker = value.decode("ascii")
        except UnicodeDecodeError as exc:
            raise ValueError("Sandbox workspace marker is invalid.") from exc
        if _MARKER.fullmatch(marker) is None:
            raise ValueError("Sandbox workspace marker is invalid.")
        return marker
