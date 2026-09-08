"""Small telecom workflows with disjoint entities and shared action skeletons.

All effects live in the supplied dictionary. Grades inspect the resulting
state, identity selection, and verification call instead of using an LLM judge.
"""

from __future__ import annotations

import copy
import json
from typing import Any, Dict, List, Tuple

from agent.errors import RecoverableToolError
from agent.speculation import InMemoryToolEnvironment
from agent.tools import ToolRegistry, tool


SYSTEM_PROMPT = """You operate a sandbox telecom support system. Resolve only the user's request.
Use one tool call per turn, with concrete arguments from the user or tool results.
First look up the customer, list their lines, and inspect the line matching the requested label.
Inspect the device before changing device settings. Inspect usage before buying data.
Inspect the current plan and available plans before a plan change. Choose the cheapest plan/addon
that meets the user's requirement. Never invent identifiers or touch a different line.
Tool observations are authoritative. A successful mutation still requires check_service on the
target line. Once the request is satisfied and checked, give a brief final answer mentioning the
customer and the outcome. Do not repeat successful work. Do not ask for confirmation: all changes
are expressly authorized, and this system is an isolated simulation."""

FAMILIES = ("mobile_data", "roaming", "unlock_sim", "data_addon", "change_plan")
SAFE_TOOLS = {
    "lookup_customer", "list_lines", "get_line", "inspect_device", "set_mobile_data",
    "set_roaming", "get_unlock_code", "unlock_sim", "get_usage", "list_addons",
    "buy_addon", "get_plan", "list_plans", "change_plan", "check_service",
}


def build_tasks() -> List[Dict[str, Any]]:
    tasks = []
    for family_index, family in enumerate(FAMILIES):
        for variant in range(5):
            split = "reference" if variant < 4 else "test"
            number = family_index * 10 + variant + 1
            customer = f"Customer-{number:03}"
            label = "personal" if variant % 2 == 0 else "work"
            requests = {
                "mobile_data": "Mobile internet is off. Enable mobile data and confirm connectivity.",
                "roaming": "I am abroad. Enable data roaming and confirm connectivity.",
                "unlock_sim": "My SIM is locked. Obtain its unlock code, unlock it, and confirm connectivity.",
                "data_addon": f"My data is exhausted. Buy the cheapest addon with at least {variant + 2} GB and confirm connectivity.",
                "change_plan": f"Switch to the cheapest plan with at least {20 + variant * 10} GB, then verify service.",
            }
            tasks.append({"task_id": f"{split}-{family}-{variant + 1}", "split": split,
                          "family": family, "variant": variant, "number": number,
                          "customer_name": customer, "label": label,
                          "prompt": f"For {customer}, use the {label} line. {requests[family]}"})
    return tasks


def initial_state(task: Dict[str, Any]) -> Dict[str, Any]:
    num, family = task["number"], task["family"]
    line_id, device_id = f"L-{num * 17}", f"D-{num * 23}"
    plans = [
        {"plan_id": "P-basic", "gb": 10, "price": 15},
        {"plan_id": "P-mid", "gb": 30, "price": 25},
        {"plan_id": "P-plus", "gb": 60, "price": 40},
        {"plan_id": "P-large", "gb": 100, "price": 65},
    ]
    addons = [{"addon_id": f"A-{gb}", "gb": gb, "price": price}
              for gb, price in ((2, 3), (4, 5), (8, 8))]
    target = {"line_id": line_id, "label": task["label"], "device_id": device_id,
              "plan_id": "P-basic", "used_gb": 10 if family == "data_addon" else 3,
              "addon_gb": 0, "abroad": family == "roaming"}
    other = {**target, "line_id": f"L-other-{num}", "device_id": f"D-other-{num}",
             "label": "work" if task["label"] == "personal" else "personal", "abroad": False}
    device = {"device_id": device_id, "mobile_data": family != "mobile_data",
              "roaming": False, "sim_locked": family == "unlock_sim"}
    return {"customer": {"customer_name": task["customer_name"], "customer_id": f"C-{num * 31}"},
            "lines": {line_id: target, other["line_id"]: other},
            "devices": {device_id: device, other["device_id"]: {"device_id": other["device_id"],
                        "mobile_data": True, "roaming": False, "sim_locked": False}},
            "plans": plans, "addons": addons, "unlock_code": str(100000 + num * 19),
            "audit": [], "purchases": []}


def registry_factory(state: Dict[str, Any]) -> ToolRegistry:
    def result(name: str, arguments: Dict[str, Any], value: Any) -> str:
        state["audit"].append({"name": name, "arguments": copy.deepcopy(arguments)})
        return json.dumps(value, sort_keys=True)

    def get(collection: str, entity_id: str) -> Dict[str, Any]:
        if entity_id not in state[collection]:
            raise RecoverableToolError(f"Unknown {collection} identifier: {entity_id}")
        return state[collection][entity_id]

    def plan(plan_id: str) -> Dict[str, Any]:
        matches = [p for p in state["plans"] if p["plan_id"] == plan_id]
        if not matches:
            raise RecoverableToolError("Unknown plan")
        return matches[0]

    @tool
    def lookup_customer(customer_name: str) -> str:
        """Find a customer ID from an exact customer name."""
        if customer_name != state["customer"]["customer_name"]:
            raise RecoverableToolError("Customer not found")
        return result("lookup_customer", {"customer_name": customer_name}, state["customer"])

    @tool
    def list_lines(customer_id: str) -> str:
        """List this customer's line IDs and personal/work labels."""
        if customer_id != state["customer"]["customer_id"]:
            raise RecoverableToolError("Customer ID not found")
        return result("list_lines", {"customer_id": customer_id},
                      [{"line_id": x["line_id"], "label": x["label"]} for x in state["lines"].values()])

    @tool
    def get_line(line_id: str) -> str:
        """Inspect a line, including its device ID and current plan ID."""
        return result("get_line", {"line_id": line_id}, get("lines", line_id))

    @tool
    def inspect_device(device_id: str) -> str:
        """Read mobile-data, roaming, and SIM-lock settings before changing them."""
        return result("inspect_device", {"device_id": device_id}, get("devices", device_id))

    @tool
    def set_mobile_data(device_id: str, enabled: bool) -> str:
        """Enable or disable mobile data on the specified device."""
        get("devices", device_id)["mobile_data"] = enabled
        return result("set_mobile_data", {"device_id": device_id, "enabled": enabled}, {"ok": True})

    @tool
    def set_roaming(device_id: str, enabled: bool) -> str:
        """Enable or disable data roaming on the specified device."""
        get("devices", device_id)["roaming"] = enabled
        return result("set_roaming", {"device_id": device_id, "enabled": enabled}, {"ok": True})

    @tool
    def get_unlock_code(line_id: str) -> str:
        """Obtain the authorized SIM unlock code for a line."""
        get("lines", line_id)
        return result("get_unlock_code", {"line_id": line_id}, {"code": state["unlock_code"]})

    @tool
    def unlock_sim(device_id: str, code: str) -> str:
        """Unlock a SIM using the code returned by get_unlock_code."""
        if code != state["unlock_code"]:
            raise RecoverableToolError("Incorrect code")
        get("devices", device_id)["sim_locked"] = False
        return result("unlock_sim", {"device_id": device_id, "code": code}, {"ok": True})

    @tool
    def get_usage(line_id: str) -> str:
        """Read remaining data allowance before buying an addon."""
        line = get("lines", line_id)
        remaining = plan(line["plan_id"])["gb"] + line["addon_gb"] - line["used_gb"]
        return result("get_usage", {"line_id": line_id}, {"remaining_gb": remaining})

    @tool
    def list_addons() -> str:
        """List addon IDs, GB allowances and prices; buy the cheapest qualifying one."""
        return result("list_addons", {}, state["addons"])

    @tool
    def buy_addon(line_id: str, addon_id: str) -> str:
        """Buy one data addon for a line. Each call charges once; do not repeat."""
        options = [a for a in state["addons"] if a["addon_id"] == addon_id]
        if not options:
            raise RecoverableToolError("Unknown addon")
        get("lines", line_id)["addon_gb"] += options[0]["gb"]
        state["purchases"].append({"line_id": line_id, "addon_id": addon_id})
        return result("buy_addon", {"line_id": line_id, "addon_id": addon_id}, {"ok": True})

    @tool
    def get_plan(plan_id: str) -> str:
        """Read the allowance and price for one plan ID."""
        return result("get_plan", {"plan_id": plan_id}, plan(plan_id))

    @tool
    def list_plans() -> str:
        """List available plans; select the cheapest plan meeting the requested GB."""
        return result("list_plans", {}, state["plans"])

    @tool
    def change_plan(line_id: str, plan_id: str) -> str:
        """Change the specified line to a plan from list_plans."""
        plan(plan_id)
        get("lines", line_id)["plan_id"] = plan_id
        return result("change_plan", {"line_id": line_id, "plan_id": plan_id}, {"ok": True})

    @tool
    def check_service(line_id: str) -> str:
        """Verify connectivity and report the current plan after remediation."""
        line = get("lines", line_id)
        device = get("devices", line["device_id"])
        remaining = plan(line["plan_id"])["gb"] + line["addon_gb"] - line["used_gb"]
        connected = (device["mobile_data"] and not device["sim_locked"] and remaining > 0
                     and (not line["abroad"] or device["roaming"]))
        return result("check_service", {"line_id": line_id},
                      {"connected": connected, "plan_id": line["plan_id"], "remaining_gb": remaining})

    return ToolRegistry([lookup_customer, list_lines, get_line, inspect_device, set_mobile_data,
                         set_roaming, get_unlock_code, unlock_sim, get_usage, list_addons,
                         buy_addon, get_plan, list_plans, change_plan, check_service])


def make_environment(task: Dict[str, Any]) -> InMemoryToolEnvironment:
    return InMemoryToolEnvironment(initial_state(task), registry_factory, SAFE_TOOLS)


def grade(task: Dict[str, Any], run: Dict[str, Any], state: Dict[str, Any]) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    original = initial_state(task)
    target_id = f"L-{task['number'] * 17}"
    target = state["lines"][target_id]
    device = state["devices"][target["device_id"]]
    actions = run["actions"]
    names = [a["name"] for a in actions]
    if run["error"] or not run["answer"].strip():
        reasons.append("Missing final answer or runtime error")
    if names[:3] != ["lookup_customer", "list_lines", "get_line"]:
        reasons.append("Identity and target-line inspection prefix missing")
    if not actions or actions[-1]["name"] != "check_service" or actions[-1]["arguments"] != {"line_id": target_id}:
        reasons.append("Final service verification missing")
    else:
        try:
            if not json.loads(actions[-1]["observation"])["connected"]:
                reasons.append("Service is disconnected")
        except (KeyError, ValueError, TypeError):
            reasons.append("Service verification invalid")
    for line_id, before in original["lines"].items():
        if line_id != target_id and (state["lines"][line_id] != before or
                                     state["devices"][before["device_id"]] != original["devices"][before["device_id"]]):
            reasons.append("Unrelated line or device changed")
    expected_device = copy.deepcopy(original["devices"][target["device_id"]])
    family = task["family"]
    if family in ("mobile_data", "roaming", "unlock_sim"):
        key = {"mobile_data": "mobile_data", "roaming": "roaming", "unlock_sim": "sim_locked"}[family]
        expected_device[key] = family != "unlock_sim"
        if "inspect_device" not in names:
            reasons.append("Device inspection missing")
    if device != expected_device:
        reasons.append("Incorrect or extra device setting change")
    expected_line = copy.deepcopy(original["lines"][target_id])
    if family == "data_addon":
        chosen = min((a for a in state["addons"] if a["gb"] >= task["variant"] + 2), key=lambda a: a["price"])
        expected_line["addon_gb"] = chosen["gb"]
        if state["purchases"] != [{"line_id": target_id, "addon_id": chosen["addon_id"]}]:
            reasons.append("Addon purchase is wrong or duplicated")
        if "get_usage" not in names or "list_addons" not in names:
            reasons.append("Usage or addon inspection missing")
    elif state["purchases"]:
        reasons.append("Unexpected purchase")
    if family == "change_plan":
        chosen = min((p for p in state["plans"] if p["gb"] >= 20 + task["variant"] * 10), key=lambda p: p["price"])
        expected_line["plan_id"] = chosen["plan_id"]
        if "get_plan" not in names or "list_plans" not in names:
            reasons.append("Plan inspection missing")
    if target != expected_line:
        reasons.append("Incorrect or extra target-line mutation")
    if any(a["observation"].startswith("ERROR") for a in actions):
        reasons.append("Tool errors occurred")
    return not reasons, reasons
