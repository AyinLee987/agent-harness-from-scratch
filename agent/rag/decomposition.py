"""Intent classification + sub-question decomposition for RAG queries.

``MedicalQueryPlanner.plan()`` already computes a ``subquestions`` field by
splitting on Chinese/English question marks and semicolons -- but nothing
downstream ever reads it (``RAGPipeline.retrieve()`` only ever issues one
retrieval, against the whole normalized text). This module replaces that
dead, purely-syntactic split with a real one: an LLM call that classifies a
question into one of three modes and, for the mode where it's actually
possible, produces sub-questions retrieval can act on independently.

The three modes, and why only one of them gets pre-split sub-questions:

* ``single_hop`` -- one retrieval answers it. No decomposition needed.
* ``parallel`` -- multiple *independent* sub-questions bundled into one
  message (e.g. "Can pregnant patients take ibuprofen? What is the recommended adult dose?"). Each
  sub-question's full text is already knowable from the original message,
  so they can all be retrieved separately and merged.
* ``sequential`` -- a later sub-question's content depends on an earlier
  retrieval's *result* (e.g. "What dose of the first-line hypertension drug is recommended for older adults?"
  -- the drug name isn't in the question, it only exists after the
  first hop runs). This genuinely cannot be pre-split at classification
  time: the second sub-question's text doesn't exist yet. Rather than fake
  a split, this mode is left to the agent's own ``medical_evidence_search``
  tool calls (a normal ReAct loop can already chain them); the point of
  labeling it here is so the injected evidence context can tell the model
  to expect that instead of leaving it to guess.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import List, Optional, Protocol

from ..llm import BaseLLM
from ..errors import ControlSignal
from ..execution_control import check_execution_control
from ..token_budget import budgeted_chat

VALID_MODES = ("single_hop", "parallel", "sequential")


@dataclass
class QueryDecomposition:
    mode: str = "single_hop"
    subquestions: List[str] = field(default_factory=list)
    reasoning: str = ""


class QueryDecomposer(Protocol):
    def decompose(self, text: str) -> QueryDecomposition:
        ...


_SYSTEM_PROMPT = """You classify retrieval questions. Given a user question, choose one of three modes:

1. single_hop: one retrieval can answer it, or it is a single question about one subject despite its complexity.
2. parallel: it contains independent subquestions that can be retrieved in any order. Each subquestion is complete and searchable on its own.
3. sequential: a later question depends on a specific result from an earlier retrieval. For example, the second part refers to an entity whose identity the first part is asking for. The later subquestion's concrete content is not yet known; do not invent it.

Return only one JSON object, with no surrounding text:
{"mode": "single_hop" | "parallel" | "sequential", "subquestions": [...], "reasoning": "one-sentence rationale"}

Rules:
- For parallel, subquestions must contain at least two complete, independent, directly searchable questions. Each needs enough context; do not use fragments such as "what about the other one?" Keep the user's original language and entities.
- For single_hop or sequential, subquestions must be an empty array []. Do not invent sequential follow-up questions before the earlier retrieval result is known.
- If uncertain, choose single_hop."""


class LLMQueryDecomposer:
    """Classifies a question and, for genuinely independent compound
    questions, splits it into sub-questions the pipeline can retrieve
    separately. Fail-closed: any parse/classification error falls back to
    ``single_hop`` with no sub-questions -- i.e. today's plain behavior --
    rather than guessing or raising.
    """

    def __init__(self, llm: BaseLLM) -> None:
        self._llm = llm

    def decompose(self, text: str) -> QueryDecomposition:
        check_execution_control()
        try:
            response = budgeted_chat(
                self._llm,
                [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": text},
                ],
                tools=[],
            )
        except ControlSignal:
            raise
        except Exception:
            return QueryDecomposition()
        check_execution_control()
        return _parse(response.content or "")


def _parse(raw: str) -> QueryDecomposition:
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return QueryDecomposition()
    try:
        data = json.loads(match.group(0))
    except (json.JSONDecodeError, ValueError):
        return QueryDecomposition()
    mode = data.get("mode")
    if mode not in VALID_MODES:
        return QueryDecomposition()
    subquestions = data.get("subquestions") or []
    if not isinstance(subquestions, list):
        return QueryDecomposition()
    subquestions = [str(item).strip() for item in subquestions if str(item).strip()]
    if mode == "parallel" and len(subquestions) < 2:
        # A "parallel" verdict without real sub-questions isn't actionable --
        # fail closed rather than run a "parallel" retrieval of one item.
        return QueryDecomposition()
    if mode != "parallel":
        subquestions = []
    reasoning = str(data.get("reasoning") or "").strip()
    return QueryDecomposition(mode=mode, subquestions=subquestions, reasoning=reasoning)
