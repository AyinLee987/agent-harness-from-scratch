"""Run-level retrieval diagnostics remain bounded and separate from Worker answers."""

from __future__ import annotations

import copy
import json
from typing import Any, Dict

import pytest

from agent.multi_agent.models import SubagentResult
from agent.rag import trace as rag_trace
from agent.state.context import ExecutionContext
from agent.trigger import retrieval_trace as trace_state
from agent.trigger.events import RAG_COMPLETED


def _payload(retrieval_id: str, text: str = "用于前端展示的原文") -> Dict[str, Any]:
    return {
        "retrieval_id": retrieval_id,
        "agent_name": "leader", "origin": "tool", "query": "用户问题",
        "status": "sufficient", "candidate_count": 1, "evidence_count": 1,
        "candidates": [],
        "evidence": [{
            "document_id": "parent-document", "chunk_id": "child-chunk",
            "parent_chunk_id": "parent-section", "text": text,
            "section_path": ["症状"], "text_truncated": False,
        }],
        "degraded_components": [], "missing_information": [],
        "payload_truncated": False, "candidates_truncated": False,
    }


@pytest.fixture
def record_payload(monkeypatch):
    """Drive the real observer without needing a retriever or model."""
    next_payload = {}
    monkeypatch.setattr(rag_trace, "_build_payload", lambda *args: next_payload["value"])

    def record(context, payload, agent_name="leader"):
        next_payload["value"] = payload
        with trace_state.capture_run_retrievals(context, agent_name):
            rag_trace.emit_retrieval_trace(None)

    return record


def _records_size(context: ExecutionContext) -> int:
    return sum(
        len(json.dumps(row, ensure_ascii=True, allow_nan=False).encode("ascii"))
        for row in trace_state.retrieval_records(context)
    )


def test_empty_state_has_no_events_and_does_not_create_diagnostic_state():
    context = ExecutionContext()
    assert list(trace_state.drain_retrieval_events(context)) == []
    assert trace_state.retrieval_records(context) == []
    assert trace_state.retrieval_trace_truncated(context) is False
    assert context.state == {}


def test_recording_deep_copies_payload_and_keeps_trace_out_of_messages(record_payload):
    context = ExecutionContext(messages=[{"role": "user", "content": "问题"}])
    payload = _payload("first")
    record_payload(context, payload)
    payload["evidence"][0]["text"] = "之后被改变"
    payload["evidence"][0]["section_path"].append("改变")
    stored = trace_state.retrieval_records(context)
    assert stored[0]["evidence"][0]["text"] == "用于前端展示的原文"
    assert stored[0]["evidence"][0]["section_path"] == ["症状"]
    assert context.messages == [{"role": "user", "content": "问题"}]


def test_readers_and_event_consumers_cannot_mutate_stored_diagnostics(record_payload):
    context = ExecutionContext()
    record_payload(context, _payload("first"))
    rows = trace_state.retrieval_records(context)
    rows[0]["evidence"][0]["text"] = "reader changed"
    event = next(trace_state.drain_retrieval_events(context))
    assert event.kind == RAG_COMPLETED
    event.data["evidence"][0]["text"] = "consumer changed"
    assert trace_state.retrieval_records(context)[0]["evidence"][0]["text"] == "用于前端展示的原文"


def test_drain_cursor_is_incremental_and_does_not_reemit_old_records(record_payload):
    context = ExecutionContext()
    for retrieval_id in ["first", "second", "third"]:
        record_payload(context, _payload(retrieval_id))
    events = trace_state.drain_retrieval_events(context)
    assert next(events).data["retrieval_id"] == "first"
    assert context.state[trace_state._STATE_KEY]["emitted"] == 1
    events.close()
    assert [event.data["retrieval_id"] for event in trace_state.drain_retrieval_events(context)] == ["second", "third"]
    assert list(trace_state.drain_retrieval_events(context)) == []
    record_payload(context, _payload("fourth"))
    assert [event.data["retrieval_id"] for event in trace_state.drain_retrieval_events(context)] == ["fourth"]


def test_checkpoint_round_trip_preserves_emitted_cursor_and_pending_events(record_payload):
    context = ExecutionContext()
    record_payload(context, _payload("sent"))
    record_payload(context, _payload("pending"))
    assert next(trace_state.drain_retrieval_events(context)).data["retrieval_id"] == "sent"
    checkpoint = json.loads(json.dumps(context.checkpoint(), ensure_ascii=False))
    restored = ExecutionContext.restore(checkpoint)
    events = list(trace_state.drain_retrieval_events(restored))
    assert [event.data["retrieval_id"] for event in events] == ["pending"]
    assert len(trace_state.retrieval_records(restored)) == 2
    assert context.state[trace_state._STATE_KEY]["emitted"] == 1
    record_payload(restored, _payload("new"))
    assert [event.data["retrieval_id"] for event in trace_state.drain_retrieval_events(restored)] == ["new"]
    assert len(trace_state.retrieval_records(context)) == 2


def test_per_run_event_limit_emits_one_notice_and_stops_retaining_records(record_payload):
    context = ExecutionContext()
    for index in range(trace_state._MAX_EVENTS + 10):
        record_payload(context, _payload(str(index)))
    rows = trace_state.retrieval_records(context)
    notices = [row for row in rows if row.get("trace_limit_reached")]
    assert len(rows) == trace_state._MAX_EVENTS + 1
    assert len(notices) == 1
    assert notices[0]["candidates"] == notices[0]["evidence"] == []
    assert notices[0]["payload_truncated"] and notices[0]["evidence_truncated"]
    assert trace_state.retrieval_trace_truncated(context)
    assert _records_size(context) <= trace_state._MAX_BYTES


def test_byte_limit_is_terminal_even_when_later_payloads_are_smaller(record_payload):
    context = ExecutionContext()
    for index in range(10):
        record_payload(context, _payload(str(index), "x" * 220_000))
    before = trace_state.retrieval_records(context)
    assert trace_state.retrieval_trace_truncated(context)
    assert len(before) < trace_state._MAX_EVENTS
    record_payload(context, _payload("small-after-limit", "small"))
    assert trace_state.retrieval_records(context) == before


def test_state_byte_counter_includes_the_limit_notice(record_payload):
    context = ExecutionContext()
    for index in range(trace_state._MAX_EVENTS + 1):
        record_payload(context, _payload(str(index)))
    assert context.state[trace_state._STATE_KEY]["bytes"] == _records_size(context)


def test_byte_ceiling_counts_utf8_size_instead_of_character_count(record_payload):
    context = ExecutionContext()
    for index in range(14):
        record_payload(context, _payload(str(index), "😀" * 55_000))
    assert trace_state.retrieval_trace_truncated(context)
    assert len(trace_state.retrieval_records(context)) < trace_state._MAX_EVENTS
    assert _records_size(context) <= trace_state._MAX_BYTES


def test_limit_notice_bounds_worker_name_and_stays_within_reserved_bytes(record_payload):
    context = ExecutionContext()
    for index in range(trace_state._MAX_EVENTS):
        record_payload(context, _payload(str(index)))
    record_payload(context, _payload("overflow"), agent_name="😀" * 100_000)
    notice = trace_state.retrieval_records(context)[-1]
    assert notice["trace_limit_reached"]
    assert len(notice["agent_name"]) <= 128
    assert _records_size(context) <= trace_state._MAX_BYTES


def test_limit_notice_and_truncation_state_survive_checkpoint_resume(record_payload):
    context = ExecutionContext()
    for index in range(trace_state._MAX_EVENTS + 3):
        record_payload(context, _payload(str(index)))
    list(trace_state.drain_retrieval_events(context))
    restored = ExecutionContext.restore(copy.deepcopy(context.checkpoint()))
    before = trace_state.retrieval_records(restored)
    record_payload(restored, _payload("after-resume"))
    assert trace_state.retrieval_trace_truncated(restored)
    assert trace_state.retrieval_records(restored) == before
    assert list(trace_state.drain_retrieval_events(restored)) == []


def test_invalid_diagnostic_payload_fails_soft_and_next_valid_payload_is_recorded(record_payload):
    context = ExecutionContext()
    invalid = _payload("invalid")
    invalid["score"] = float("nan")
    record_payload(context, invalid)
    assert trace_state.retrieval_records(context) == []
    record_payload(context, _payload("valid"))
    assert [row["retrieval_id"] for row in trace_state.retrieval_records(context)] == ["valid"]


def test_capture_scope_exits_on_answer_exception_without_leaking_observer(record_payload):
    context = ExecutionContext()
    with pytest.raises(RuntimeError):
        with trace_state.capture_run_retrievals(context, "leader"):
            record_payload(context, _payload("before-error"))
            raise RuntimeError("answer failed")
    rag_trace.emit_retrieval_trace(None)
    assert [row["retrieval_id"] for row in trace_state.retrieval_records(context)] == ["before-error"]


def test_independent_contexts_have_independent_diagnostic_budgets(record_payload):
    first, second = ExecutionContext(), ExecutionContext()
    for index in range(trace_state._MAX_EVENTS + 1):
        record_payload(first, _payload(str(index)))
    record_payload(second, _payload("second-request"))
    assert trace_state.retrieval_trace_truncated(first)
    assert not trace_state.retrieval_trace_truncated(second)
    assert [row["retrieval_id"] for row in trace_state.retrieval_records(second)] == ["second-request"]


def _worker_result() -> SubagentResult:
    return SubagentResult(
        task_id="worker-task", agent_name="researcher", success=True,
        answer="简明答案", stop_reason="final", error_type=None,
        trajectory=[{"observation": "步骤内容", "tool_calls": [{"name": "medical_evidence_search", "ok": True}]}],
        rag_results=[_payload("worker-retrieval", "仅用于 UI 的原文")],
        rag_trace_truncated=True,
    )


def test_worker_default_result_does_not_expose_ui_only_diagnostics_to_leader():
    result = _worker_result()
    model_payload = result.to_dict()
    assert "rag_results" not in model_payload
    assert "rag_trace_truncated" not in model_payload
    assert "trajectory" not in model_payload
    assert "仅用于 UI 的原文" not in json.dumps(model_payload, ensure_ascii=False)
    assert model_payload["answer"] == "简明答案"
    assert model_payload["tool_calls"] == [{"tool": "medical_evidence_search", "ok": True}]


def test_worker_ui_result_explicitly_includes_retrieval_diagnostics():
    result = _worker_result()
    ui_payload = result.to_dict(include_trajectory=True)
    assert ui_payload["rag_results"] == result.rag_results
    assert ui_payload["rag_trace_truncated"] is True
    assert ui_payload["trajectory"] == result.trajectory


def test_worker_ui_result_does_not_alias_nested_retrieval_records():
    result = _worker_result()
    ui_payload = result.to_dict(include_trajectory=True)
    ui_payload["rag_results"][0]["evidence"][0]["text"] = "消费者修改了内容"
    ui_payload["rag_results"][0]["evidence"][0]["section_path"].append("消费者修改")
    assert result.rag_results[0]["evidence"][0]["text"] == "仅用于 UI 的原文"
    assert result.rag_results[0]["evidence"][0]["section_path"] == ["症状"]
