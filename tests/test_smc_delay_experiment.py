"""Counterfactual reports must expose missing coverage and reject unbacked costs."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from examples import smc_delay_experiment as experiment
from examples.smc_delay_replay import DelayReplayRunner
from examples.smc_experiment import write_json
from examples.smc_virtual import VirtualToolCost
from test_smc_delay_replay import recorded_source
from test_smc_virtual import MESSAGES, environment


@pytest.mark.parametrize("change,check", [
    ("response", "all_responses_backed_by_same_role_state_prompt"),
    ("latency", "uniform_actor_delay"),
    ("tokens", "recorded_token_proxy_reconciles"),
])
def test_audit_rejects_unbacked_replay_changes(change: str, check: str) -> None:
    source = recorded_source()
    result = DelayReplayRunner(source, actor_delay=1, cost=VirtualToolCost(.1, 100)).run(MESSAGES, environment())
    assert all(experiment.replay_audit(result, source).values())
    altered = copy.deepcopy(result)
    if change == "response":
        altered["calls"][0]["response"]["content"] = "An unrecorded answer"
    elif change == "latency":
        altered["calls"][0]["virtual_end"] += 1
    else:
        altered["usage"]["total_tokens"] += 1
    assert not experiment.replay_audit(altered, source)[check]


def test_report_keeps_one_common_source_cohort_when_a_condition_has_a_gap(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr(experiment, "ROOT", tmp_path)
    monkeypatch.setattr(experiment, "source_audit", lambda config: True)
    monkeypatch.setattr(experiment, "readiness_metrics", lambda result: {"usable_two_step_events": 0})
    output = tmp_path / "replay"
    config = {"source_ids": ["covered", "missing"], "delays": [0, 1], "modes": ["sequential", "sa"],
              "input_sha256": {}, "input_config": "original.json"}
    write_json(output / "config.json", config)
    write_json(tmp_path / "original.json", {})
    for source_id in config["source_ids"]:
        for delay in config["delays"]:
            for mode in config["modes"]:
                gap = source_id == "missing" and delay == 1 and mode == "sa"
                run = {"source_id": source_id, "actor_delay": delay, "mode": mode,
                       "error": "ReplayGap" if gap else None, "replay_gap": {"role": "drafter"} if gap else None,
                       "simulated": {"elapsed_seconds": 10 + delay if source_id == "covered" else 1000, "tool_tokens": 100},
                       "usage": {"total_tokens": 100, "actor": {"calls": 2}, "drafter": {"calls": 0}},
                       "macro_actions": 0, "recorded_future_preserved": not gap,
                       "zero_delay_source_matches": mode == "sa" and delay == 0,
                       "replay_audit": {"no_live_api_calls_or_tokens": True}}
                write_json(output / "tests" / f"{source_id}-{delay}-{mode}.json", run)
    summary = experiment.report(output)
    assert summary["scenario_count"] == 8 and summary["complete_count"] == 7
    assert summary["balanced_source_ids"] == ["covered"]
    assert len(summary["data_gaps"]) == 1
    assert len(summary["aggregate"]) == 4
    assert all(row["paired_sources"] == 1 and row["virtual_seconds"] == 10 + row["actor_delay"]
               for row in summary["aggregate"])
    assert all(summary["audit"].values())
