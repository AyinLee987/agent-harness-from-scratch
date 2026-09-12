"""Separate a memory relation proposal from permission to change durable facts.

Evidence and uncertainty rules adapt OpenAI Codex commit
3d2ee51ca2d5db578f328aa75e20aa22c0197c9a:
https://github.com/openai/codex/blob/3d2ee51ca2d5db578f328aa75e20aa22c0197c9a/
codex-rs/memories/write/templates/memories/consolidation.md
The manager remains responsible for authorization and atomic state changes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol

from ..errors import ControlSignal
from ..execution_control import check_execution_control
from ..llm import BaseLLM
from .extraction import _bounded_chat, _contains_secret, _positive_limit, _strict_object
from .models import (
    MemoryAction, MemoryCandidate, MemoryEvidenceKind, MemoryRecord, MemoryStatus,
    Sensitivity,
)


_PROMPT = (Path(__file__).with_name("prompts") / "consolidation.md").read_text(encoding="utf-8")
_EVIDENCE_STRENGTH = {
    MemoryEvidenceKind.UNVERIFIED: 0, MemoryEvidenceKind.INFERRED: 1,
    MemoryEvidenceKind.USER_STATED: 2, MemoryEvidenceKind.VERIFIED: 3,
}


@dataclass
class ConsolidationDecision:
    action: MemoryAction
    related_record_ids: List[str] = field(default_factory=list)
    reason: str = ""


class MemoryConsolidator(Protocol):
    def decide(
        self, candidate: MemoryCandidate, existing: List[MemoryRecord],
    ) -> ConsolidationDecision:
        ...


def _normalized(value: str) -> str:
    return " ".join(value.casefold().split())


def _eligible(candidate: MemoryCandidate, existing: List[MemoryRecord]) -> List[MemoryRecord]:
    return [record for record in existing if (
        record.namespace == candidate.namespace and record.subject_id == candidate.subject_id
        and record.scope == candidate.scope and record.status == MemoryStatus.ACTIVE
    )]


def _time(value: Any) -> Optional[datetime]:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        return None
    return value.astimezone(timezone.utc)


def _strength(value: Any) -> int:
    try:
        return _EVIDENCE_STRENGTH[MemoryEvidenceKind(value)]
    except (ValueError, KeyError, TypeError):
        return 0


def _duplicate_blocker(candidate: MemoryCandidate, record: MemoryRecord) -> str:
    if candidate.fact_key and record.fact_key:
        if candidate.fact_key != record.fact_key:
            return "Matching text has incompatible structured fact keys; review its meaning."
        if (candidate.fact_value and record.fact_value
                and _normalized(candidate.fact_value) != _normalized(record.fact_value)):
            return "Matching text has incompatible structured values; review the source evidence."
    new_scope = candidate.metadata.get("temporal_scope", "current")
    old_scope = record.metadata.get("temporal_scope", "current")
    if new_scope == old_scope == "current":
        return ""
    if new_scope == old_scope == "historical":
        new_quote = candidate.metadata.get("source_quote")
        old_quote = record.metadata.get("source_quote")
        if (isinstance(new_quote, str) and isinstance(old_quote, str)
                and new_quote.strip() and _normalized(new_quote) == _normalized(old_quote)):
            return ""
    return "Matching text does not establish matching temporal context; retain the uncertainty."


def _update_blocker(candidate: MemoryCandidate, record: MemoryRecord) -> str:
    if (not candidate.fact_key or not candidate.fact_value or not record.fact_key
            or not record.fact_value or candidate.fact_key != record.fact_key):
        return "Updating an unstructured or different fact could discard unrelated information."
    if (candidate.scope != record.scope or candidate.namespace != record.namespace
            or candidate.subject_id != record.subject_id or candidate.kind != record.kind):
        return "Fact ownership, kind, or scope does not match."
    if candidate.metadata.get("temporal_scope", "current") != "current":
        return "Historical or uncertain evidence does not establish a new current state."
    if record.metadata.get("temporal_scope", "current") != "current":
        return "The old record does not establish a comparable current state."
    if candidate.metadata.get("fact_cardinality") in {"multi", "unknown"}:
        return "The proposed slot may hold several simultaneous values."
    if record.metadata.get("fact_cardinality") in {"multi", "unknown"}:
        return "The existing slot may hold several simultaneous values."
    new_strength, old_strength = _strength(candidate.evidence_kind), _strength(record.evidence_kind)
    if new_strength < 2 or new_strength < old_strength:
        return "Inferred, unverified, or weaker evidence cannot replace a stronger fact."
    new_time, old_time = _time(candidate.observed_at), _time(record.observed_at)
    if new_time is None or old_time is None or new_time <= old_time:
        return "A newer reliable observation is required; its order is missing, tied, or older."
    return ""


class ConservativeMemoryConsolidator:
    """Compare exact identities and explicit slots without semantic guessing.

    Unstructured legacy records keep their previous additive behavior. Similarity
    is a candidate retrieval signal, not sufficient evidence of a contradiction.
    A structured key denotes one current attribute; multi-valued slots must be
    marked in metadata or represented by separate keys.
    """

    def decide(
        self, candidate: MemoryCandidate, existing: List[MemoryRecord],
    ) -> ConsolidationDecision:
        if not candidate.content.strip():
            return ConsolidationDecision(MemoryAction.IGNORE, reason="Empty memory content.")
        if candidate.sensitivity == Sensitivity.SECRET or _contains_secret(candidate.content):
            return ConsolidationDecision(MemoryAction.IGNORE, reason="Credentials are not reusable memory.")
        records = _eligible(candidate, existing)
        duplicates = [record for record in records if record.content_hash == candidate.content_hash()]
        if duplicates:
            record_ids = [record.id for record in duplicates]
            blocker = next((_duplicate_blocker(candidate, record) for record in duplicates
                            if _duplicate_blocker(candidate, record)), "")
            if blocker:
                return ConsolidationDecision(MemoryAction.CONFLICT, record_ids, blocker)
            return ConsolidationDecision(MemoryAction.DUPLICATE, record_ids, "The complete scoped content already exists.")
        if not candidate.fact_key or not candidate.fact_value:
            return ConsolidationDecision(MemoryAction.ADD, reason="No structured relation establishes a conflict.")
        same_slot = [record for record in records if record.fact_key == candidate.fact_key]
        if not same_slot:
            return ConsolidationDecision(MemoryAction.ADD, reason="No existing record has this scoped fact key.")
        matches = [record for record in same_slot if (
            record.kind == candidate.kind and record.fact_value
            and _normalized(record.fact_value) == _normalized(candidate.fact_value)
        )]
        if matches and len(matches) == len(same_slot):
            blocker = next((_duplicate_blocker(candidate, record) for record in matches
                            if _duplicate_blocker(candidate, record)), "")
            if blocker:
                return ConsolidationDecision(MemoryAction.CONFLICT, [record.id for record in matches], blocker)
            return ConsolidationDecision(
                MemoryAction.DUPLICATE, [record.id for record in matches],
                "The same scoped attribute value is already recorded.",
            )
        record_ids = [record.id for record in same_slot]
        if len(same_slot) != 1:
            return ConsolidationDecision(
                MemoryAction.CONFLICT, record_ids, "Several current records disagree within the same fact slot.",
            )
        blocker = _update_blocker(candidate, same_slot[0])
        if blocker:
            return ConsolidationDecision(MemoryAction.CONFLICT, record_ids, blocker)
        return ConsolidationDecision(
            MemoryAction.UPDATE, record_ids,
            "Newer evidence of sufficient strength changes the same atomic scoped fact.",
        )


class LLMMemoryConsolidator:
    """Use one bounded semantic classification when exact/slot rules are insufficient.

    Model output never grants write permission. Invalid, ambiguous, or foreign
    references become conflicts, leaving both original records available for review.
    """

    def __init__(
        self, llm: BaseLLM, max_existing: int = 12, max_input_chars: int = 18000,
    ) -> None:
        self._llm = llm
        self.max_existing = _positive_limit(max_existing, "max_existing")
        self.max_input_chars = _positive_limit(max_input_chars, "max_input_chars")
        self._fallback = ConservativeMemoryConsolidator()

    def decide(
        self, candidate: MemoryCandidate, existing: List[MemoryRecord],
    ) -> ConsolidationDecision:
        check_execution_control()
        records = _eligible(candidate, existing)
        baseline = self._fallback.decide(candidate, records)
        if baseline.action != MemoryAction.ADD or not records:
            return baseline
        selected: List[MemoryRecord] = []
        rows: List[Dict[str, Any]] = []
        data = {"candidate": self._view(candidate), "existing": rows}
        if len(json.dumps(data, ensure_ascii=False)) > self.max_input_chars:
            return self._conflict(records[:self.max_existing], "Candidate exceeds the semantic comparison bound.")
        for record in records[:self.max_existing]:
            if record.sensitivity == Sensitivity.SECRET or _contains_secret(record.content):
                continue
            view = self._view(record)
            rows.append(view)
            if len(json.dumps(data, ensure_ascii=False)) > self.max_input_chars:
                rows.pop()
                break
            selected.append(record)
        if not selected:
            return self._conflict(records[:self.max_existing], "No complete existing evidence fits a safe comparison.")
        try:
            response = _bounded_chat(self._llm, _PROMPT, data, 768)
            if getattr(response, "tool_calls", None):
                raise ValueError("Memory consolidation cannot request tools.")
            result = self._parse(response.content or "", candidate, selected)
        except ControlSignal:
            raise
        except Exception:
            result = self._conflict(selected, "Semantic relation was not validated; retain the alternatives for review.")
        check_execution_control()
        return result

    @staticmethod
    def _view(item: Any) -> Dict[str, Any]:
        timestamp = _time(item.observed_at)
        result = {
            "content": item.content, "kind": item.kind.value,
            "fact_key": item.fact_key, "fact_value": item.fact_value, "scope": item.scope,
            "evidence_kind": str(getattr(item.evidence_kind, "value", item.evidence_kind)),
            "observed_at": timestamp.isoformat() if timestamp else None,
            "temporal_scope": item.metadata.get("temporal_scope", "current"),
        }
        if isinstance(item, MemoryRecord):
            result["record_id"] = item.id
            result["evidence_reference_count_upper_bound"] = len(set(item.evidence_ids))
        return result

    @staticmethod
    def _conflict(records: List[MemoryRecord], reason: str) -> ConsolidationDecision:
        return ConsolidationDecision(MemoryAction.CONFLICT, [record.id for record in records], reason)

    def _parse(
        self, raw: str, candidate: MemoryCandidate, records: List[MemoryRecord],
    ) -> ConsolidationDecision:
        data = _strict_object(raw, 4096)
        if set(data) != {"action", "related_record_ids", "reason"}:
            raise ValueError("Invalid consolidation fields.")
        if not isinstance(data["action"], str):
            raise ValueError("Invalid action type.")
        action = MemoryAction(data["action"])
        ids, reason = data["related_record_ids"], data["reason"]
        if (not isinstance(ids, list) or len(ids) > len(records)
                or any(not isinstance(value, str) for value in ids)):
            raise ValueError("Invalid related record IDs.")
        if len(set(ids)) != len(ids) or any(value not in {r.id for r in records} for value in ids):
            raise ValueError("Foreign or duplicate record reference.")
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 600 or _contains_secret(reason):
            raise ValueError("Invalid relation explanation.")
        if action in {MemoryAction.ADD, MemoryAction.IGNORE}:
            if ids:
                raise ValueError("Independent/no-op proposals cannot reference old records.")
            return ConsolidationDecision(action, [], reason)
        if not ids:
            raise ValueError("A relation needs existing evidence.")
        related = [record for record in records if record.id in ids]
        if action == MemoryAction.UPDATE:
            if len(related) != 1:
                return self._conflict(related, "An automatic update can replace only one atomic old fact.")
            blocker = _update_blocker(candidate, related[0])
            if blocker:
                return self._conflict(related, blocker)
        if action == MemoryAction.DUPLICATE:
            blocker = next((_duplicate_blocker(candidate, record) for record in related
                            if _duplicate_blocker(candidate, record)), "")
            if blocker:
                return self._conflict(related, blocker)
            if candidate.fact_key and any(record.fact_key != candidate.fact_key for record in related):
                return self._conflict(related, "A partial or unknown old fact cannot be discarded as a duplicate.")
            if candidate.fact_key and any(
                _normalized(record.fact_value) != _normalized(candidate.fact_value) for record in related
            ):
                return self._conflict(related, "Different structured values are not duplicate facts.")
        return ConsolidationDecision(action, ids, reason)
