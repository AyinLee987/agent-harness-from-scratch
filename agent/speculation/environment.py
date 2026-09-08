"""Make speculative tools operate on disposable state instead of live effects.

Only registry factories whose effects stay inside their supplied dictionary
belong here. File, network, and production database tools are not forkable by
copying a dictionary and must provide their own environment implementation.
"""

from __future__ import annotations

import copy
import hashlib
import json
import threading
from typing import Any, Callable, Dict, List, Protocol, Set

from ..errors import RecoverableToolError
from ..llm import ToolCall
from ..tools import ToolRegistry


class SpeculativeEnvironment(Protocol):
    def fork(self) -> "SpeculativeEnvironment": ...
    def fingerprint(self) -> str: ...
    def schemas(self) -> List[Dict[str, Any]]: ...
    def execute(self, call: ToolCall) -> str: ...
    def can_speculate(self, call: ToolCall) -> bool: ...
    def adopt(self, snapshot: "SpeculativeEnvironment", expected: str) -> bool: ...


class InMemoryToolEnvironment:
    """Atomic compare-and-adopt for explicitly sandboxed, deterministic tools."""

    def __init__(
        self, state: Dict[str, Any], registry_factory: Callable[[Dict[str, Any]], ToolRegistry],
        safe_tools: Set[str],
    ) -> None:
        self.state = copy.deepcopy(state)
        self._factory = registry_factory
        self._safe_tools = frozenset(safe_tools)
        self._lock = threading.RLock()

    def fingerprint(self) -> str:
        with self._lock:
            encoded = json.dumps(self.state, sort_keys=True, separators=(",", ":"))
            return hashlib.sha256(encoded.encode()).hexdigest()

    def fork(self) -> "InMemoryToolEnvironment":
        with self._lock:
            return InMemoryToolEnvironment(self.state, self._factory, set(self._safe_tools))

    def schemas(self) -> List[Dict[str, Any]]:
        return self._factory(self.state).schemas()

    def can_speculate(self, call: ToolCall) -> bool:
        if call.name not in self._safe_tools or not isinstance(call.arguments, dict):
            return False
        target = self._factory(self.state).get(call.name)
        if target is None:
            return False
        try:
            target.validate_arguments(call.arguments)
        except RecoverableToolError:
            return False
        return True

    def execute(self, call: ToolCall) -> str:
        with self._lock:
            if not isinstance(call.arguments, dict):
                return "ERROR: arguments must be a JSON object"
            try:
                return self._factory(self.state).dispatch(call.name, call.arguments)
            except RecoverableToolError as exc:
                return "ERROR: " + str(exc)

    def adopt(self, snapshot: SpeculativeEnvironment, expected: str) -> bool:
        if not isinstance(snapshot, InMemoryToolEnvironment):
            return False
        if snapshot._factory is not self._factory or snapshot._safe_tools != self._safe_tools:
            return False
        with self._lock:
            if self.fingerprint() != expected:
                return False
            self.state = copy.deepcopy(snapshot.state)
            return True
