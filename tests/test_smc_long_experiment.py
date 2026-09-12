"""Keep reference collection completeness separate from retrieval eligibility."""

from __future__ import annotations

from pathlib import Path

import pytest

from examples.smc_experiment import ROOT, retrieve_references, write_json
from examples.smc_long_experiment import load_references
from examples.smc_long_tasks import build_long_tasks


def test_twenty_records_may_include_failed_traces_without_becoming_references() -> None:
    traces = load_references(ROOT / "experiments/smc/deepseek-v4-flash-v2")
    assert len(traces) == 20 and sum(t["success"] for t in traces) == 15
    for task in build_long_tasks():
        selected = retrieve_references(task, traces)
        assert len(selected) == 2 and all(t["success"] and t["split"] == "reference" for t in selected)


@pytest.mark.parametrize("problem", ["short", "duplicate", "test_leak", "no_successes"])
def test_invalid_reference_collections_fail_before_api_calls(tmp_path: Path, problem: str) -> None:
    for index in range(19 if problem == "short" else 20):
        write_json(tmp_path / "references" / f"{index}.json", {
            "task_id": "duplicate" if problem == "duplicate" else f"ref-{index}",
            "split": "test" if problem == "test_leak" and index == 19 else "reference",
            "success": problem != "no_successes",
        })
    with pytest.raises(ValueError):
        load_references(tmp_path)
