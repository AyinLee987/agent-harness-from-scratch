"""Keep user evidence separate from model-proposed atomic memory slots.

Prompts adapt evidence, uncertainty, and secret-handling ideas from OpenAI Codex
commit 3d2ee51ca2d5db578f328aa75e20aa22c0197c9a, rather than copying its rollout
writer: https://github.com/openai/codex/blob/3d2ee51ca2d5db578f328aa75e20aa22c0197c9a/
codex-rs/memories/write/templates/memories/stage_one_system.md
Only the current user task is eligible evidence. Assistant text is never sent.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

from ..errors import ControlSignal
from ..execution_control import check_execution_control
from ..llm import BaseLLM
from ..token_budget import TokenBudget, budget_scope, budgeted_chat
from .models import (
    MemoryCandidate, MemoryEvidenceKind, MemoryKind, RetentionPolicy,
    RunCompletedEvent, Sensitivity, utc_now,
)
from .policy import ExplicitRequestMemoryExtractor, _classify_sensitivity


_PROMPT = (Path(__file__).with_name("prompts") / "extraction.md").read_text(encoding="utf-8")
_FIELDS = {
    "content", "kind", "fact_key", "fact_value", "scope", "source_quote",
    "evidence_kind", "temporal_scope",
}
_CREDENTIAL = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{12,}|Bearer\s+\S{8,}|AKIA[A-Z0-9]{16})"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----", re.I,
)
_DECLINED_MEMORY = re.compile(
    r"\b(?:do\s+not|don't|never)\s+(?:save|store|remember)\b"
    r"|(?:不要|别)(?:保存|存储|记住)", re.I,
)


def _contains_secret(text: str) -> bool:
    return _classify_sensitivity(text) == Sensitivity.SECRET or bool(_CREDENTIAL.search(text))


def _strict_object(raw: str, max_chars: int) -> Dict[str, Any]:
    if not isinstance(raw, str) or not raw or len(raw) > max_chars:
        raise ValueError("Memory model output is empty or exceeds its size bound.")

    def pairs(items: List[Any]) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON field.")
            result[key] = value
        return result

    def invalid_constant(value: str) -> None:
        raise ValueError("Non-finite JSON number.")

    value = json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid_constant)
    if not isinstance(value, dict):
        raise ValueError("Memory model output must be a JSON object.")
    return value


def _positive_limit(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _bounded_chat(llm: BaseLLM, prompt: str, data: Dict[str, Any], output_tokens: int) -> Any:
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
    ]
    # A per-call ledger also activates provider completion limits outside a run.
    # Legacy providers without chat_with_budget can only be bounded on readback.
    prompt_bound = len(json.dumps(messages, ensure_ascii=False)) + 512
    with budget_scope(TokenBudget(prompt_bound + output_tokens, output_reserve_tokens=output_tokens)):
        return budgeted_chat(llm, messages, tools=[], output_reserve_tokens=output_tokens)


class LLMMemoryExtractor:
    """Propose at most one bounded batch; malformed extraction falls back to opt-in text.

    A verbatim content span prevents fabricated summaries from becoming direct
    user facts. Slot semantics still involve model judgment and need consolidation.
    Inputs above the configured bound are skipped, never cut into a new assertion.
    """

    def __init__(
        self, llm: BaseLLM, max_candidates: int = 8, max_input_chars: int = 16000,
        *, explicit_only: bool = True,
    ) -> None:
        self._llm = llm
        self.max_candidates = _positive_limit(max_candidates, "max_candidates")
        self.max_input_chars = _positive_limit(max_input_chars, "max_input_chars")
        if not isinstance(explicit_only, bool):
            raise ValueError("explicit_only must be a boolean.")
        self.explicit_only = explicit_only
        self._fallback = ExplicitRequestMemoryExtractor()

    def extract(self, event: RunCompletedEvent) -> List[MemoryCandidate]:
        check_execution_control()
        if not event.success or not isinstance(event.task, str) or not event.task.strip():
            return []
        if len(event.task) > self.max_input_chars or _contains_secret(event.task):
            return []
        if _DECLINED_MEMORY.search(event.task):
            return []
        explicit = self._fallback.extract(event)
        if self.explicit_only and not explicit:
            return []
        try:
            response = _bounded_chat(self._llm, _PROMPT, {
                "task": event.task, "explicit_only": self.explicit_only,
                "max_candidates": self.max_candidates,
            }, min(8192, 512 + self.max_candidates * 256))
            if getattr(response, "tool_calls", None):
                raise ValueError("Memory extraction cannot request tools.")
            result = self._parse(response.content or "", event, explicit)
        except ControlSignal:
            raise
        except Exception:
            result = explicit
            for candidate in result:
                candidate.evidence_kind = MemoryEvidenceKind.USER_STATED
                candidate.metadata = {
                    **candidate.metadata, "source_quote": candidate.content,
                    "extraction_fallback": True,
                }
        check_execution_control()
        return result

    def _parse(
        self, raw: str, event: RunCompletedEvent, explicit: List[MemoryCandidate],
    ) -> List[MemoryCandidate]:
        data = _strict_object(raw, max(4096, self.max_candidates * 2048))
        if set(data) != {"candidates"} or not isinstance(data["candidates"], list):
            raise ValueError("Invalid memory extraction envelope.")
        if len(data["candidates"]) > self.max_candidates:
            raise ValueError("Too many memory candidates.")
        observed_at = utc_now()
        candidates: List[MemoryCandidate] = []
        seen = set()
        for item in data["candidates"]:
            if not isinstance(item, dict) or set(item) != _FIELDS:
                raise ValueError("Invalid memory candidate fields.")
            if any(not isinstance(value, str) for value in item.values()):
                raise ValueError("Memory candidate fields must be strings.")
            limits = {"content": 1600, "source_quote": 4000, "fact_key": 120,
                      "fact_value": 512, "scope": 120, "kind": 32,
                      "evidence_kind": 32, "temporal_scope": 32}
            if any(len(item[key]) > limit for key, limit in limits.items()):
                raise ValueError("Memory field exceeds its size bound.")
            content, quote = item["content"].strip(), item["source_quote"]
            if not content or not quote.strip() or quote not in event.task or content not in quote:
                raise ValueError("Memory content must have verbatim current-user evidence.")
            explicitly_requested = any(content in request.content for request in explicit)
            if self.explicit_only and not explicitly_requested:
                raise ValueError("The content is outside the user's explicit memory request.")
            if _contains_secret(" ".join(item.values())):
                raise ValueError("Credentials cannot become memory evidence.")
            kind = MemoryKind(item["kind"])
            if kind not in {MemoryKind.USER_FACT, MemoryKind.USER_PREFERENCE}:
                raise ValueError("This extractor only accepts user facts and preferences.")
            evidence = MemoryEvidenceKind(item["evidence_kind"])
            if evidence == MemoryEvidenceKind.VERIFIED:
                raise ValueError("User text cannot establish independent verification.")
            if self.explicit_only and evidence != MemoryEvidenceKind.USER_STATED:
                raise ValueError("Opt-in extraction cannot introduce inferred facts.")
            temporal = item["temporal_scope"]
            if temporal not in {"current", "historical", "uncertain"}:
                raise ValueError("Invalid temporal scope.")
            key, value, scope = item["fact_key"], item["fact_value"], item["scope"]
            if bool(key) != bool(value) or (key and not re.fullmatch(r"[a-z][a-z0-9_.-]*", key)):
                raise ValueError("Fact slots require both a canonical key and a value.")
            if value and value not in quote:
                raise ValueError("Fact values must occur in the source quote.")
            if not scope.strip() or (scope != "global" and scope not in quote):
                raise ValueError("Project scope must be explicit in the source quote.")
            if temporal != "current":
                key, value = "", ""
            candidate = MemoryCandidate(
                content=content, kind=kind, namespace=event.namespace, subject_id=event.subject_id,
                source_type="user_message" if evidence == MemoryEvidenceKind.USER_STATED else "model_inference",
                source_ref=f"run:{event.run_id}:task", source_run_id=event.run_id,
                confidence=1.0 if evidence == MemoryEvidenceKind.USER_STATED else 0.5,
                importance=0.7, sensitivity=_classify_sensitivity(content),
                verification_status=evidence.value, retention_policy=RetentionPolicy.EXPLICIT_DELETE_ONLY,
                explicit_user_request=explicitly_requested, fact_key=key, fact_value=value, scope=scope,
                observed_at=observed_at, evidence_kind=evidence,
                metadata={"source_quote": quote, "temporal_scope": temporal, "atomic_extraction": True},
            )
            fingerprint = (candidate.content_hash(), key, value)
            if fingerprint not in seen:
                seen.add(fingerprint)
                candidates.append(candidate)
        return candidates
