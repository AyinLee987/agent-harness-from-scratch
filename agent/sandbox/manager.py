"""Bind remote execution to a trusted account, an operation lease, and a deadline."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from pathlib import PurePosixPath
from typing import Any, Dict, List, Optional

from ..errors import ControlSignal, RecoverableToolError
from ..execution_control import DeadlineExceeded, ExecutionControl, get_execution_control
from ..observability import get_logger, log_event
from ..tools import BaseTool, tool
from .files import validate_scope_id
from .provider import SandboxCreationRejected, SandboxProvider
from .store import SandboxRecord, SandboxState, SandboxStore

logger = get_logger(__name__)


class SandboxManager:
    def __init__(self, store: SandboxStore, provider: SandboxProvider, *, max_active: int = 4,
                 execution_seconds: float = 60, idle_seconds: int = 900,
                 request_timeout: float = 5, max_input_bytes: int = 65536,
                 max_output_bytes: int = 65536, start_reaper: bool = True) -> None:
        self.store = store
        self.provider = provider
        self.max_active = max_active
        self.execution_seconds = execution_seconds
        self.idle_seconds = idle_seconds
        self.request_timeout = request_timeout
        self.max_input_bytes = max_input_bytes
        self.max_output_bytes = max_output_bytes
        self._lock = threading.RLock()
        self._threads: Dict[str, threading.Thread] = {}
        self._closed = threading.Event()
        self._reaper: Optional[threading.Thread] = None
        if start_reaper:
            self._reaper = threading.Thread(target=self._reap_loop, name="sandbox-reaper", daemon=True)
            self._reaper.start()

    def status(self, user_id: str, *, session_id: str = "default") -> Optional[Dict[str, Any]]:
        self._validate_scope(user_id, session_id)
        item = self.store.get(user_id, session_id=session_id)
        return item.public() if item else None

    @staticmethod
    def _validate_scope(user_id: str, session_id: str) -> None:
        try:
            validate_scope_id(user_id, "user")
            validate_scope_id(session_id, "session")
        except ValueError as exc:
            raise RecoverableToolError(str(exc)) from None

    def execute(self, user_id: str, operation: str, payload: Dict[str, str],
                control: Optional[ExecutionControl] = None, *, session_id: str = "default") -> Dict[str, Any]:
        self._validate(operation, payload)
        return self._execute(user_id, session_id, operation, payload, control)

    def write_upload(self, user_id: str, session_id: str, filename: str, data: bytes,
                     control: Optional[ExecutionControl] = None) -> Dict[str, Any]:
        """Store a server-named attachment without exposing binary data as a model tool."""
        if (not isinstance(filename, str)
                or re.fullmatch(r"[a-f0-9]{12,32}\.(pdf|png|jpg|jpeg|webp)", filename) is None):
            raise RecoverableToolError("Upload filename must be a generated identifier with a supported extension.")
        if not isinstance(data, bytes) or not data or len(data) > 20 * 1024 * 1024:
            raise RecoverableToolError("Upload must contain between 1 byte and 20 MiB.")
        result = self._execute(user_id, session_id, "upload_file", {"path": filename, "data": data}, control)
        return {"path": "upload/" + filename, "size": len(data), "sandbox_id": result["sandbox_id"]}

    def _execute(self, user_id: str, session_id: str, operation: str, payload: Dict[str, Any],
                 control: Optional[ExecutionControl]) -> Dict[str, Any]:
        self._validate_scope(user_id, session_id)
        parent = control or get_execution_control()
        deadline = time.monotonic() + self.execution_seconds
        if parent:
            deadline = min(deadline, time.monotonic() + parent.remaining())
        done = threading.Event()
        stopped = threading.Event()
        outcome: Dict[str, Any] = {}
        with self._lock:
            self._threads = {key: value for key, value in self._threads.items() if value.is_alive()}
            if self._closed.is_set() or len(self._threads) >= self.max_active:
                raise RecoverableToolError("Sandbox execution capacity is unavailable.")
            # Include transport cleanup slack when another process inspects a lease.
            record = self.store.reserve(user_id, self.max_active,
                                        max(0.01, deadline - time.monotonic()) + self.request_timeout * 4,
                                        session_id=session_id)

            try:
                self.provider.validate_workspace(record)
            except BaseException:
                if record.remote:
                    self.store.idle(record, self.idle_seconds)
                else:
                    self.store.remove(record)
                raise

            def invoke() -> None:
                remote = dict(record.remote)
                creation_started = False
                creation_rejected = False
                try:
                    if parent:
                        parent.check()
                    if stopped.is_set() or self._closed.is_set() or time.monotonic() >= deadline:
                        raise DeadlineExceeded("Sandbox stopped before provisioning.")
                    if not remote:
                        creation_started = True
                        remote = self.provider.create(record)
                        record.remote = dict(remote)
                        if not self.store.attach(record, remote):
                            self.provider.kill(remote)
                            raise RecoverableToolError("Sandbox lease changed during creation.")
                    latest = self.store.get(user_id, session_id=session_id)
                    if (stopped.is_set() or self._closed.is_set() or time.monotonic() >= deadline
                            or latest is None or latest.lease_id != record.lease_id
                            or latest.state == SandboxState.STOPPING):
                        raise DeadlineExceeded("Sandbox stopped before execution.")
                    value = self.provider.execute(remote, operation, payload,
                                                  max(0.01, deadline - time.monotonic()))
                    if len(json.dumps(value, ensure_ascii=False).encode("utf-8")) > self.max_output_bytes:
                        raise ValueError("Sandbox output exceeded the configured limit.")
                    if operation == "upload_file" and value.get("error"):
                        raise ValueError("Sandbox attachment could not be saved.")
                    outcome["result"] = value
                except BaseException as exc:
                    creation_rejected = isinstance(exc, SandboxCreationRejected)
                    outcome["error"] = exc
                finally:
                    try:
                        if stopped.is_set() or "error" in outcome or self._closed.is_set():
                            if not remote and (not creation_started or creation_rejected):
                                self.store.remove(record)
                            else:
                                self._stop(record)
                    except Exception as exc:
                        self._event("sandbox.cleanup.pending", record, error_type=type(exc).__name__)
                    finally:
                        done.set()

            thread = threading.Thread(target=invoke, name="sandbox-" + record.lease_id, daemon=True)
            self._threads[record.lease_id] = thread
            try:
                thread.start()
            except BaseException:
                self._threads.pop(record.lease_id, None)
                if record.remote:
                    self.store.idle(record, self.idle_seconds)
                else:
                    self.store.remove(record)
                raise
        self._event("sandbox.execution.started", record, operation=operation)
        try:
            while not done.wait(0.02):
                if parent:
                    parent.check()
                if self._closed.is_set():
                    raise RecoverableToolError("Sandbox service is shutting down.")
                if time.monotonic() >= deadline:
                    raise DeadlineExceeded("Sandbox execution deadline exceeded.")
            if parent:
                parent.check()
            if time.monotonic() >= deadline:
                raise DeadlineExceeded("Sandbox execution deadline exceeded.")
            error = outcome.get("error")
            if error is not None:
                if isinstance(error, ControlSignal):
                    raise error
                self._event("sandbox.execution.failed", record, error_type=type(error).__name__)
                raise RecoverableToolError(
                    "Sandbox execution failed; cleanup was requested (" + type(error).__name__ + ")."
                ) from error
            if not self.store.idle(record, self.idle_seconds):
                raise RecoverableToolError("Sandbox was stopped before the result could be delivered.")
            self._event("sandbox.execution.completed", record, operation=operation)
            return {**outcome["result"], "sandbox_id": record.sandbox_id}
        except BaseException:
            stopped.set()
            self._stop(record)
            raise

    def _validate(self, operation: str, payload: Dict[str, str]) -> None:
        fields = {"python": {"code"}, "shell": {"command"},
                  "read_file": {"path"}, "write_file": {"path", "content"}}
        if operation not in fields or set(payload) != fields[operation] or any(
                not isinstance(value, str) for value in payload.values()):
            raise RecoverableToolError("Invalid sandbox operation or arguments.")
        if len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) > self.max_input_bytes:
            raise RecoverableToolError("Sandbox input is too large.")
        if "path" in payload:
            value = payload["path"]
            path = PurePosixPath(value)
            if not value or path.is_absolute() or ".." in path.parts or "\\" in value or "\x00" in value:
                raise RecoverableToolError("Use a relative path inside the sandbox workspace.")

    def delete(self, user_id: str, *, session_id: str = "default") -> bool:
        self._validate_scope(user_id, session_id)
        item = self.store.get(user_id, session_id=session_id)
        return True if item is None else self._stop(item)

    def _stop(self, record: SandboxRecord) -> bool:
        try:
            if not self.store.stop(record):
                return True
            latest = self.store.get(record.user_id, session_id=record.session_id)
            if latest is None or latest.lease_id != record.lease_id:
                return True
            remotes = [latest.remote] if latest.remote else self.provider.find(latest)
            if not remotes:
                # A timed-out POST may still finish later. An empty inventory is
                # not proof that creation was rejected, so retain the reservation.
                return False
            for remote in remotes:
                self.provider.kill(remote)
            removed = self.store.remove(latest)
            self._event("sandbox.cleanup.completed", record)
            return removed
        except Exception as exc:
            self._event("sandbox.cleanup.pending", record, error_type=type(exc).__name__)
            return False

    def reap(self) -> None:
        for item in self.store.expired():
            self._stop(item)

    def _reap_loop(self) -> None:
        while not self._closed.wait(5):
            try:
                self.reap()
            except Exception as exc:
                log_event(logger, logging.WARNING, "sandbox.reaper.failed", error_type=type(exc).__name__)

    def close(self) -> None:
        self._closed.set()
        if self._reaper:
            self._reaper.join(timeout=self.request_timeout * 4 + 1)
        # Idle workspaces remain reusable after a restart. Expired operations are
        # reconciled by the next process; Cube's own idle TTL is a second guard.
        with self._lock:
            live = list(self._threads.values())
        until = time.monotonic() + self.request_timeout * 4 + 1
        for thread in live:
            thread.join(timeout=max(0, until - time.monotonic()))
        if not any(thread.is_alive() for thread in live) and not (self._reaper and self._reaper.is_alive()):
            self.store.close()

    @staticmethod
    def _event(name: str, record: SandboxRecord, **fields: Any) -> None:
        try:
            log_event(logger, logging.INFO, name, sandbox_id=record.sandbox_id,
                      user_id=record.user_id, session_id=record.session_id, lease_id=record.lease_id, **fields)
        except Exception:
            pass


SANDBOX_TOOL_NAMES = ("sandbox_python", "sandbox_shell", "sandbox_read_file", "sandbox_write_file")


def create_sandbox_tools(manager: SandboxManager, user_id: str,
                         session_id: str = "default") -> List[BaseTool]:
    """Capture server-authenticated identity before a Worker enters another thread."""

    def run(operation: str, **payload: str) -> str:
        return json.dumps(manager.execute(user_id, operation, payload, session_id=session_id), ensure_ascii=False)

    @tool
    def sandbox_python(code: str) -> str:
        """Execute Python for this conversation. Cwd: /session/workspace; inputs: /session/upload; final results: /session/output."""
        return run("python", code=code)

    @tool
    def sandbox_shell(command: str) -> str:
        """Run Linux commands for this conversation. Cwd: /session/workspace; read uploads in /session/upload; save final results in /session/output."""
        return run("shell", command=command)

    @tool
    def sandbox_read_file(path: str) -> str:
        """Read UTF-8 from upload/..., output/..., or workspace/... in this conversation. Bare paths use workspace/."""
        return run("read_file", path=path)

    @tool
    def sandbox_write_file(path: str, content: str) -> str:
        """Write UTF-8 to output/... for final results or workspace/... for temporary work. Bare paths use workspace/."""
        return run("write_file", path=path, content=content)

    return [sandbox_python, sandbox_shell, sandbox_read_file, sandbox_write_file]
