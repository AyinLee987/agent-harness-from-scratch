"""Registry of named Worker roles and factories."""

from __future__ import annotations

import threading
from typing import Callable, Dict, List, Optional

from ..agent import ReActAgent
from ..errors import RecoverableToolError
from ..tools import ToolRegistry
from .contracts import DelegationContract
from .models import AgentSpec
from .selection import AgentSelection, eligibility_errors, select_agent

AgentFactory = Callable[[], ReActAgent]


class AgentRegistry:
    """Maps a stable role name to a factory that creates a fresh Agent."""

    def __init__(self) -> None:
        self._specs: Dict[str, AgentSpec] = {}
        self._factories: Dict[str, AgentFactory] = {}
        self._lock = threading.RLock()

    def register(self, spec: AgentSpec, factory: AgentFactory) -> AgentSpec:
        if not callable(factory):
            raise TypeError("Agent factory must be callable.")
        with self._lock:
            if spec.name in self._specs:
                raise ValueError(f"Agent role {spec.name!r} is already registered.")
            self._specs[spec.name] = spec
            self._factories[spec.name] = factory
        return spec

    def __contains__(self, name: str) -> bool:
        with self._lock:
            return name in self._specs

    def names(self) -> List[str]:
        with self._lock:
            return list(self._specs)

    def specs(self) -> List[AgentSpec]:
        with self._lock:
            return list(self._specs.values())

    def get(self, name: str) -> Optional[AgentSpec]:
        with self._lock:
            return self._specs.get(name)

    def create(self, name: str) -> ReActAgent:
        with self._lock:
            factory = self._factories.get(name)
        if factory is None:
            raise KeyError(name)
        agent = factory()
        if not isinstance(agent, ReActAgent):
            raise TypeError(
                f"Factory for {name!r} must return ReActAgent, "
                f"got {type(agent).__name__}."
            )
        return agent

    def select(
        self, role: str, task: str, contract: Optional[DelegationContract] = None,
    ) -> AgentSelection:
        return select_agent(self.specs(), role, task, contract)

    def prepare(self, name: str, contract: Optional[DelegationContract] = None) -> ReActAgent:
        """Check the constructed inventory and narrow it; a request cannot add tools."""

        spec = self.get(name)
        if spec is None:
            raise RecoverableToolError(f"Unknown subagent role {name!r}.")
        errors = eligibility_errors(spec, contract)
        if errors:
            raise RecoverableToolError(f"Worker {name!r} is unavailable: " + "; ".join(errors))
        agent = self.create(name)
        actual = set(agent.tools.names())
        if spec.tool_names is not None:
            missing = set(spec.tool_names) - actual
            if missing:
                raise RecoverableToolError(
                    f"Worker {name!r} tool availability changed: " + ", ".join(sorted(missing))
                )
            actual.intersection_update(spec.tool_names)
        if contract is not None and contract.allowed_tools is not None:
            actual.intersection_update(contract.allowed_tools)
        if contract is not None and not set(contract.required_tools) <= actual:
            raise RecoverableToolError(f"Worker {name!r} cannot provide required tools within its permissions.")
        agent.tools = ToolRegistry([
            tool for tool_name in agent.tools.names()
            if tool_name in actual and (tool := agent.tools.get(tool_name)) is not None
        ])
        return agent

    def role_summary(self) -> str:
        with self._lock:
            return "; ".join(
                f"{spec.name}: {spec.description}"
                + (f" Capabilities: {', '.join(spec.capabilities)}." if spec.capabilities else "")
                + (f" Tools: {', '.join(spec.tool_names) or '(none)'}." if spec.tool_names is not None else "")
                + (" Fallback role; prefer a matching specialist." if spec.is_fallback else "")
                for spec in self._specs.values() if spec.enabled
            )
