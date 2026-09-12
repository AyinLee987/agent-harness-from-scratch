"""Long batches reuse reference action shapes without reusing customer state."""

from __future__ import annotations

import json
from typing import Any, Dict, List

from agent.llm import ToolCall
from examples.smc_experiment import ROOT, overlap, read_json
from examples.smc_long_tasks import build_long_tasks, grade_long, make_long_environment


def canonical(case: Dict[str, Any]) -> List[Dict[str, Any]]:
    number, family = case["number"], case["family"]
    line, device = f"L-{number * 17}", f"D-{number * 23}"
    pairs = [("lookup_customer", {"customer_name": case["customer_name"]}),
             ("list_lines", {"customer_id": f"C-{number * 31}"}), ("get_line", {"line_id": line})]
    if family in ("mobile_data", "roaming", "unlock_sim"):
        pairs.append(("inspect_device", {"device_id": device}))
        if family == "unlock_sim":
            pairs.extend([("get_unlock_code", {"line_id": line}), ("unlock_sim", {"device_id": device, "code": str(100000 + number * 19)})])
        else:
            pairs.append(("set_mobile_data" if family == "mobile_data" else "set_roaming", {"device_id": device, "enabled": True}))
    elif family == "data_addon":
        addon = next(gb for gb in (2, 4, 8) if gb >= case["variant"] + 2)
        pairs.extend([("get_usage", {"line_id": line}), ("list_addons", {}), ("buy_addon", {"line_id": line, "addon_id": f"A-{addon}"})])
    else:
        plan = "P-mid" if case["variant"] <= 1 else "P-plus"
        pairs.extend([("get_plan", {"plan_id": "P-basic"}), ("list_plans", {}), ("change_plan", {"line_id": line, "plan_id": plan})])
    pairs.append(("check_service", {"line_id": line}))
    return [{"name": name, "arguments": args} for name, args in pairs]


def test_all_five_long_tasks_grade_and_overlap_existing_references() -> None:
    references = [read_json(p) for p in (ROOT / "experiments/smc/deepseek-v4-flash-v2/references").glob("*.json")]
    assert len(references) == 20
    lengths = []
    for task in build_long_tasks():
        env, actions = make_long_environment(task), []

        def execute(name: str, arguments: Dict[str, Any]) -> str:
            observation = env.execute(ToolCall(str(len(actions)), name, arguments))
            assert not observation.startswith("ERROR"), observation
            actions.append({"name": name, "arguments": arguments, "observation": observation})
            return observation
        execute("list_requests", {})
        for case in task["cases"]:
            execute("select_request", {"request_id": case["task_id"]})
            for call in canonical(case):
                execute(call["name"], call["arguments"])
            assert json.loads(execute("finish_request", {"request_id": case["task_id"]}))["status"] == "completed"
        result = grade_long({"actions": actions, "answer": "All completed", "error": None}, env.state)
        assert result["success"] and result["goal_success"]
        # Old plan-change references omit get_plan; their common prefix is
        # three actions, while the other families share six or seven.
        assert overlap(actions, references)["length"] >= (3 if task["family"] == "change_plan" else 6)
        assert not grade_long({"actions": actions, "answer": "", "error": None}, env.state)["goal_success"]
        lengths.append(len(actions))
    assert lengths == [33, 33, 46, 46, 55]


def test_request_boundary_rejects_skips_premature_completion_and_reselection() -> None:
    task = build_long_tasks()[0]
    env = make_long_environment(task)
    assert env.execute(ToolCall("0", "get_line", {"line_id": "invented"})).startswith("ERROR")
    assert env.execute(ToolCall("1", "select_request", {"request_id": task["cases"][1]["task_id"]})).startswith("ERROR")
    first = task["cases"][0]["task_id"]
    assert not env.execute(ToolCall("2", "select_request", {"request_id": first})).startswith("ERROR")
    assert env.execute(ToolCall("3", "finish_request", {"request_id": first})).startswith("ERROR")
    assert env.execute(ToolCall("4", "select_request", {"request_id": first})).startswith("ERROR")
    assert env.state["completed"] == []


def test_forked_request_selection_does_not_mutate_live_batch() -> None:
    task = build_long_tasks()[0]
    env = make_long_environment(task)
    fork = env.fork()
    before = env.fingerprint()
    fork.execute(ToolCall("1", "select_request", {"request_id": task["cases"][0]["task_id"]}))
    assert env.state["active"] is None and env.fingerprint() == before
    assert env.adopt(fork, before) and env.state["active"] is not None
