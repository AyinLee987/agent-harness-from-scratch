"""Opt-in, forkable-environment experiments in speculative agent execution."""

from .environment import InMemoryToolEnvironment, SpeculativeEnvironment
from .mining import Macro, MacroLibrary, beta_lower_bound, normalize_actions
from .runtime import ExecutionMode, SpeculativeRunner

__all__ = [
    "ExecutionMode", "InMemoryToolEnvironment", "Macro", "MacroLibrary",
    "SpeculativeEnvironment", "SpeculativeRunner", "beta_lower_bound", "normalize_actions",
]
