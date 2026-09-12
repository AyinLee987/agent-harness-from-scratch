"""Choose eligible Workers and abstain when lexical evidence does not distinguish them."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set

from ..errors import RecoverableToolError
from ..rag.retrieval import tokenize
from .contracts import DelegationContract
from .models import AgentSpec


_QUERY_STOPWORDS = {
    "about", "and", "are", "can", "could", "for", "from", "help", "into",
    "its", "me", "only", "please", "the", "their", "these", "this", "those",
    "to", "use", "uses", "using", "was", "what", "when", "which", "will",
    "with", "would", "you", "your", "帮我", "一下", "请问", "这个", "任务",
    "进行", "需要", "处理",
}


@dataclass(frozen=True)
class AgentSelection:
    """A chosen factory key and the evidence used for the choice."""

    agent_name: str
    reason: str
    scores: Dict[str, float] = field(default_factory=dict)
    excluded: Dict[str, List[str]] = field(default_factory=dict)


def eligibility_errors(
    spec: AgentSpec, contract: Optional[DelegationContract],
) -> List[str]:
    """Declared requirements are hard filters, never suggestions to the model."""

    errors: List[str] = []
    if not spec.enabled:
        errors.append("disabled")
    if contract is None:
        return errors
    missing = set(contract.required_capabilities) - set(spec.capabilities)
    if missing:
        errors.append("missing capabilities: " + ", ".join(sorted(missing)))
    required_tools = set(contract.required_tools)
    for capability in contract.required_capabilities:
        required_tools.update(spec.capability_tools.get(capability, []))
    if contract.allowed_tools is not None:
        forbidden = required_tools - set(contract.allowed_tools)
        if forbidden:
            errors.append("required capabilities/tools exceed allowed_tools: " + ", ".join(sorted(forbidden)))
    if required_tools and spec.tool_names is None:
        errors.append("tool availability is undeclared")
    elif required_tools - set(spec.tool_names or []):
        errors.append("missing tools: " + ", ".join(sorted(required_tools - set(spec.tool_names or []))))
    if contract.output_format not in spec.output_formats:
        errors.append("unsupported output format: " + contract.output_format)
    return errors


def _terms(text: str) -> Set[str]:
    # Shared tokenization has CJK single characters as well as bigrams. A
    # shared character alone is too weak to automatically dispatch a task.
    return {
        term for term in tokenize(text)
        if len(term) > 1 and not term.isdigit() and term not in _QUERY_STOPWORDS
    }


def _contains_phrase(query: str, phrase: str) -> bool:
    value = phrase.casefold().strip()
    if len(value) < 2:
        return False
    if re.search(r"[\u3400-\u9fff]", value):
        return value in query
    return re.search(r"(?<![a-z0-9_])" + re.escape(value) + r"(?![a-z0-9_])", query) is not None


def _select_fallback(
    fallbacks: Sequence[AgentSpec], reason: str, scores: Dict[str, float],
    excluded: Dict[str, List[str]],
) -> AgentSelection:
    if len(fallbacks) != 1:
        raise RecoverableToolError(
            "agent_selection.ambiguous: multiple eligible fallback Workers; choose a role. "
            + json.dumps({
                "fallbacks": [spec.name for spec in fallbacks],
                "scores": scores, "excluded": excluded,
            }, ensure_ascii=False)
        )
    return AgentSelection(fallbacks[0].name, reason, scores=scores, excluded=excluded)


def select_agent(
    specs: Sequence[AgentSpec], role: str, task: str,
    contract: Optional[DelegationContract] = None,
    *, min_score: float = 1.0, ambiguity_margin: float = 0.75,
) -> AgentSelection:
    """Respect explicit roles; prefer matching specialists before a unique fallback."""

    candidates: List[AgentSpec] = []
    excluded: Dict[str, List[str]] = {}
    for spec in specs:
        errors = eligibility_errors(spec, contract)
        if errors:
            excluded[spec.name] = errors
        else:
            candidates.append(spec)
    if role != "auto":
        named = next((spec for spec in specs if spec.name == role), None)
        if named is None:
            raise RecoverableToolError(
                f"Unknown subagent role {role!r}. Available roles: "
                + (", ".join(spec.name for spec in specs) or "(none)") + "."
            )
        if role in excluded:
            raise RecoverableToolError(
                f"Subagent role {role!r} does not meet requirements: " + "; ".join(excluded[role])
            )
        return AgentSelection(role, "explicit role; requirements satisfied", excluded=excluded)
    if not candidates:
        raise RecoverableToolError(
            "agent_selection.no_match: no eligible Worker. "
            + json.dumps({"excluded": excluded}, ensure_ascii=False)
        )
    fallbacks = [spec for spec in candidates if spec.is_fallback]
    candidates = [spec for spec in candidates if not spec.is_fallback]
    if not candidates:
        return _select_fallback(
            fallbacks, "fallback Worker; no eligible specialist", {}, excluded,
        )
    if len(candidates) == 1 and contract is not None and (
        contract.required_capabilities or contract.required_tools
    ):
        return AgentSelection(
            candidates[0].name, "only specialist Worker satisfying required capabilities/tools", excluded=excluded,
        )

    documents = {
        spec.name: _terms(" ".join([spec.name, spec.description, *spec.capabilities, *spec.aliases]))
        for spec in candidates
    }
    frequencies: Counter[str] = Counter()
    for terms in documents.values():
        frequencies.update(terms)
    query = task.casefold()
    query_terms = _terms(query)
    scores: Dict[str, float] = {}
    for spec in candidates:
        aliases = set([spec.name, *spec.capabilities, *spec.aliases])
        phrase_score = 4.0 * sum(_contains_phrase(query, alias) for alias in aliases)
        lexical_score = sum(
            1.0 + math.log((len(candidates) + 1) / (frequencies[term] + 1))
            for term in documents[spec.name] & query_terms
        )
        scores[spec.name] = round(phrase_score + lexical_score, 6)
    ranked = sorted(candidates, key=lambda spec: (-scores[spec.name], spec.name))
    first = ranked[0]
    if scores[first.name] < min_score:
        if fallbacks:
            return _select_fallback(
                fallbacks, "fallback Worker; insufficient specialist task/capability match", scores, excluded,
            )
        raise RecoverableToolError(
            "agent_selection.no_match: insufficient task/capability match; clarify the task or choose a role. "
            + json.dumps({"scores": scores, "excluded": excluded}, ensure_ascii=False)
        )
    if len(ranked) > 1:
        second = ranked[1]
        required_margin = max(ambiguity_margin, scores[first.name] * 0.15)
        if scores[first.name] - scores[second.name] <= required_margin:
            raise RecoverableToolError(
                "agent_selection.ambiguous: multiple Workers match; clarify requirements or choose a role. "
                + json.dumps({"scores": scores, "excluded": excluded}, ensure_ascii=False)
            )
    return AgentSelection(
        first.name, "highest bilingual capability match after requirement filtering",
        scores=scores, excluded=excluded,
    )
