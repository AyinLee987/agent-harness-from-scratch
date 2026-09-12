"""Keep bounded retrieval diagnostics in run state, never in model messages."""

from __future__ import annotations

import copy
import json
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List

from ..rag.trace import capture_retrieval_trace
from ..state.context import ExecutionContext
from .events import RAG_COMPLETED, RunEvent


_STATE_KEY = "__retrieval_trace__"
_MAX_EVENTS = 16
_MAX_BYTES = 2_000_000


@contextmanager
def capture_run_retrievals(context: ExecutionContext, agent_name: str) -> Iterator[None]:
    def record(payload: Dict[str, Any]) -> None:
        state = context.state.setdefault(_STATE_KEY, {
            "records": [], "emitted": 0, "bytes": 0, "truncated": False,
        })
        if state["truncated"]:
            return
        size = len(json.dumps(payload, ensure_ascii=True, allow_nan=False).encode("utf-8"))
        if len(state["records"]) >= _MAX_EVENTS or state["bytes"] + size > _MAX_BYTES - 16_384:
            if not state["truncated"]:
                notice = {
                    "retrieval_id": str(payload.get("retrieval_id", ""))[:80],
                    "agent_name": agent_name[:128], "origin": payload.get("origin", "tool"),
                    "query": str(payload.get("query", ""))[:1000],
                    "status": payload.get("status", "insufficient"),
                    "candidate_count": payload.get("candidate_count", 0),
                    "evidence_count": payload.get("evidence_count", 0),
                    "candidates": [], "evidence": [],
                    "degraded_components": [],
                    "missing_information": ["The retrieval display has reached its count or size limit. Further diagnostic details are not retained; retrieval and answer generation are unaffected."],
                    "payload_truncated": True, "candidates_truncated": True,
                    "evidence_truncated": True, "trace_limit_reached": True,
                }
                state["records"].append(notice)
                state["bytes"] += len(json.dumps(notice, ensure_ascii=True).encode("utf-8"))
            state["truncated"] = True
            return
        state["records"].append(copy.deepcopy(payload))
        state["bytes"] += size

    with capture_retrieval_trace(record, agent_name=agent_name):
        yield


def drain_retrieval_events(context: ExecutionContext) -> Iterator[RunEvent]:
    state = context.state.get(_STATE_KEY)
    if state is None:
        return
    while state["emitted"] < len(state["records"]):
        payload = state["records"][state["emitted"]]
        state["emitted"] += 1
        yield RunEvent(RAG_COMPLETED, copy.deepcopy(payload))


def retrieval_records(context: ExecutionContext) -> List[Dict[str, Any]]:
    return copy.deepcopy(context.state.get(_STATE_KEY, {}).get("records", []))


def retrieval_trace_truncated(context: ExecutionContext) -> bool:
    return bool(context.state.get(_STATE_KEY, {}).get("truncated", False))
