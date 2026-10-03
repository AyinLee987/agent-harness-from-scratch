"""Leader-facing tools backed by :class:`MultiAgentOrchestrator`."""

from __future__ import annotations

import json
from typing import Any, Dict, TYPE_CHECKING, List, Optional

from ..tools import BaseTool, tool
from .contracts import CONTRACT_SCHEMA

if TYPE_CHECKING:
    from .orchestrator import MultiAgentOrchestrator


def create_leader_tools(orchestrator: "MultiAgentOrchestrator") -> List[BaseTool]:
    """Create tools bound to one orchestrator.

    The tools resolve the active root run from thread-local state, so the same
    orchestrator may serve independent leader runs on different threads.
    """

    roles = orchestrator.registry.role_summary() or "(no worker roles registered)"

    class SpawnSubagentTool(BaseTool):
        name = "spawn_subagent"
        description = (
            "Start a Worker task and immediately return its task id. "
            "Choose an explicit role, or auto for capability selection; "
            "ambiguous selection requires a more specific task or role. "
            "An optional contract requests output structure and tighter limits. "
            "Workers retain their dispatch instruction_version when later user additions arrive. "
            "Decide whether their results still satisfy the current requirements. "
            "Available roles: " + roles
        )

        def parameters_schema(self) -> Dict[str, Any]:
            return {
                "type": "object", "additionalProperties": False,
                "properties": {
                    "role": {"type": "string", "minLength": 1, "maxLength": 128},
                    "task": {"type": "string", "minLength": 1, "maxLength": 32768},
                    "contract": {"anyOf": [CONTRACT_SCHEMA, {"type": "null"}]},
                },
                "required": ["role", "task"],
            }

        def run(self, role: str, task: str, contract: Optional[Dict[str, Any]] = None) -> str:
            self.validate_arguments({"role": role, "task": task, "contract": contract})
            return json.dumps(
                orchestrator.spawn_subagent(role, task, contract=contract), ensure_ascii=False,
            )

    spawn_subagent = SpawnSubagentTool()

    @tool
    def get_subagent_status(task_id: str) -> str:
        """Inspect one previously spawned Worker task.

        Args:
            task_id: Task id returned by spawn_subagent.
        """

        return json.dumps(
            orchestrator.get_subagent_status(task_id), ensure_ascii=False
        )

    @tool
    def wait_subagents(task_ids: list, timeout_seconds: float = 60.0) -> str:
        """Wait for Worker results, or return current progress when user additions arrive.

        A steering wakeup has wait_reason='steering' and preserves running
        Workers. Their success is null until finished; inspect or wait again
        to reuse work produced under an earlier instruction_version.

        Args:
            task_ids: Task ids returned by spawn_subagent.
            timeout_seconds: Maximum time to wait before returning control.
        """

        return json.dumps(
            orchestrator.wait_subagents(task_ids, timeout_seconds),
            ensure_ascii=False,
        )

    @tool
    def cancel_subagent(task_id: str) -> str:
        """Request cancellation of a pending or running Worker task.

        Args:
            task_id: Task id returned by spawn_subagent.
        """

        return json.dumps(
            orchestrator.cancel_subagent(task_id), ensure_ascii=False
        )

    return [
        spawn_subagent,
        get_subagent_status,
        wait_subagents,
        cancel_subagent,
    ]
