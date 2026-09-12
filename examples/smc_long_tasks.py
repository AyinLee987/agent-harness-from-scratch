"""Compose independent requests into long, stateful traces with familiar macros.

The model still chooses every business action. Request boundaries only select
the sandbox and check completion; they do not supply an action plan.
"""

from __future__ import annotations

import copy
import json
from typing import Any, Dict, List, Tuple

from agent.errors import RecoverableToolError
from agent.speculation import InMemoryToolEnvironment
from agent.tools import BaseTool, ToolRegistry, tool
from .smc_report import PROCEDURE_REASONS
from .smc_tasks import FAMILIES, SAFE_TOOLS, SYSTEM_PROMPT, build_tasks, grade, initial_state, registry_factory


LONG_SYSTEM_PROMPT = SYSTEM_PROMPT + """
This is a batch request. Start with list_requests. For EACH request in the listed order,
call select_request(request_id), resolve it using the business tools, verify with
check_service, then call finish_request(request_id). Do not stop after one request.
Only give the final answer once ALL requests have been finished. Request selectors
are not identity lookups: still look up the selected customer and inspect their line.
The tools are instant simulation stubs; their assumed cost does not change the workflow.
"""


def build_long_tasks() -> List[Dict[str, Any]]:
    templates = build_tasks()
    tasks = []
    for family_index, (family, count) in enumerate(zip(FAMILIES, (4, 4, 5, 5, 6))):
        cases = []
        for index in range(count):
            case = copy.deepcopy(next(t for t in templates if t["family"] == family and t["variant"] == index % 5))
            number = 1000 + family_index * 100 + index
            customer = f"Customer-{number}"
            case.update(task_id=f"long-{family}-{index + 1}", split="test", number=number,
                        customer_name=customer, prompt=case["prompt"].replace(case["customer_name"], customer))
            cases.append(case)
        tasks.append({"task_id": f"long-{family}", "split": "test", "family": family, "cases": cases,
                      "prompt": f"Complete all {count} {family.replace('_', ' ')} support requests in this batch. "
                                "Use list_requests to obtain the exact customer requirements. "
                                "Finish every request and briefly summarize the completed batch."})
    return tasks


def case_grade(case: Dict[str, Any]) -> Tuple[bool, List[str]]:
    return grade(case["task"], {"actions": case["actions"], "answer": "Sandbox completion check", "error": None}, case["state"])


class _SelectedTool(BaseTool):
    def __init__(self, template: BaseTool, state: Dict[str, Any]) -> None:
        self.name, self.description = template.name, template.description
        self._schema, self._state = template.parameters_schema(), state

    def parameters_schema(self) -> Dict[str, Any]:
        return self._schema

    def run(self, **kwargs: Any) -> str:
        active = self._state["active"]
        if active is None:
            raise RecoverableToolError("Select an unfinished request first")
        case = self._state["requests"][active]
        observation = registry_factory(case["state"]).dispatch(self.name, kwargs)
        case["actions"].append({"name": self.name, "arguments": copy.deepcopy(kwargs), "observation": observation})
        return observation


def bundle_registry(state: Dict[str, Any]) -> ToolRegistry:
    @tool
    def list_requests() -> str:
        """List the batch's ordered request IDs, exact requirements and completion status."""
        return json.dumps([{"request_id": key, "request": state["requests"][key]["task"]["prompt"],
                            "completed": key in state["completed"]} for key in state["order"]])

    @tool
    def select_request(request_id: str) -> str:
        """Select the next unfinished request's sandbox before using any business tool."""
        unfinished = [key for key in state["order"] if key not in state["completed"]]
        if state["active"] is not None or not unfinished or request_id != unfinished[0]:
            raise RecoverableToolError("Finish the active request, then select the next unfinished request in order")
        state["active"] = request_id
        return json.dumps({"request_id": request_id, "request": state["requests"][request_id]["task"]["prompt"]})

    @tool
    def finish_request(request_id: str) -> str:
        """Record a completed request after remediation and final check_service. Does not repair it."""
        if request_id != state["active"]:
            raise RecoverableToolError("This request is not active")
        strict, reasons = case_grade(state["requests"][request_id])
        blocking = [reason for reason in reasons if reason not in PROCEDURE_REASONS]
        if blocking:
            raise RecoverableToolError("Request is not complete: " + "; ".join(blocking))
        state["completed"].append(request_id)
        state["active"] = None
        return json.dumps({"status": "completed", "request_id": request_id, "strict_success": strict,
                           "remaining": len(state["order"]) - len(state["completed"])})

    template = registry_factory(state["requests"][state["order"][0]]["state"])
    return ToolRegistry([list_requests, select_request, finish_request,
                         *[_SelectedTool(template.get(name), state) for name in sorted(SAFE_TOOLS)]])


def make_long_environment(task: Dict[str, Any]) -> InMemoryToolEnvironment:
    requests = {case["task_id"]: {"task": copy.deepcopy(case), "state": initial_state(case), "actions": []}
                for case in task["cases"]}
    return InMemoryToolEnvironment({"requests": requests, "order": list(requests), "active": None, "completed": []},
                                   bundle_registry, SAFE_TOOLS | {"list_requests", "select_request", "finish_request"})


def grade_long(run: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
    cases = {key: {"strict_success": case_grade(case)[0], "reasons": case_grade(case)[1]}
             for key, case in state["requests"].items()}
    finished = (state["completed"] == state["order"] and state["active"] is None and bool(run["answer"].strip())
                and not run["error"] and not any(a["observation"].startswith("ERROR") for a in run["actions"]))
    goal = finished and all(not any(r not in PROCEDURE_REASONS for r in case["reasons"]) for case in cases.values())
    return {"success": finished and all(case["strict_success"] for case in cases.values()),
            "goal_success": goal, "case_grades": cases}
