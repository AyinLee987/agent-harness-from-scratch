"""Pluggable context providers executed before the first model call."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Protocol, Sequence

if TYPE_CHECKING:
    from .state.context import ExecutionContext


class ContextProvider(Protocol):
    def prepare(self, task: str) -> Sequence[Dict[str, Any]]: ...


class RunContextProvider(ContextProvider, Protocol):
    """Optional lifecycle for context whose activation belongs to one run.

    The loop calls these hooks at its I/O boundary, never inside graph nodes.
    ``state_key`` identifies JSON-safe state owned by ExecutionContext and
    lets resume refuse a checkpoint whose required provider is now disabled.
    Existing prepare-only providers need not implement any of these hooks.
    """

    state_key: str

    def prepare_run(self, task: str, context: ExecutionContext) -> Sequence[Dict[str, Any]]: ...

    def restore_run(self, context: ExecutionContext) -> None: ...

    def refresh_context(self, context: ExecutionContext) -> None: ...

    def validate_context(self, context: ExecutionContext, messages: Sequence[Dict[str, Any]]) -> None: ...
