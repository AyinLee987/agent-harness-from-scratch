"""Published real-time audits must reject early delivery and fake sleep claims."""

from __future__ import annotations

import copy

import pytest

from examples.smc_realtime import RealtimeRunner
from examples.smc_realtime_experiment import realtime_audit
from examples.smc_virtual import VirtualToolCost
from test_smc_virtual import CounterLLM, MESSAGES, environment


@pytest.mark.parametrize("change,check", [
    ("sleep", "actor_really_slept"),
    ("delivery", "no_early_model_delivery"),
    ("overlap", "one_request_per_role_lane"),
    ("budget", "all_started_usage_settled"),
])
def test_realtime_audit_rejects_invalid_accounting(change: str, check: str) -> None:
    result = RealtimeRunner(CounterLLM(), actor_sleep_seconds=.005,
                            cost=VirtualToolCost(0, 100)).run(MESSAGES, environment())
    assert all(realtime_audit(result).values())
    modified = copy.deepcopy(result)
    if change == "sleep":
        modified["calls"][0]["sleep_seconds"] = 0
    elif change == "delivery":
        modified["calls"][0]["delivered_at"] = 0
    elif change == "overlap":
        modified["calls"][1]["api_start"] = modified["calls"][0]["api_start"]
    else:
        modified["budget"]["usage_complete"] = False
    assert not realtime_audit(modified)[check]
