"""Hybrid retrieval pipeline that returns traceable, gated evidence."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import timedelta
from typing import Any, Callable, Dict, List, Optional

from ..errors import ControlSignal
from ..execution_control import check_execution_control

from .decomposition import QueryDecomposer, QueryDecomposition
from .models import (
    Citation, Evidence, EvidenceBundle, EvidenceConflict, EvidenceContext, EvidenceStatus,
    MedicalQuery, RetrievalFilters, utc_now,
)
from .query import MedicalQueryPlanner
from .rerank import HeuristicReranker, Reranker
from .repository import RAGRepository
from .retrieval import Retriever, reciprocal_rank_fusion
from .trace import emit_retrieval_trace
from .limits import conservative_tokens, validate_token_limit

_SEQUENTIAL_HINT = (
    "This question appears to require sequential retrieval. The retrieval below only covers "
    "the literal wording of the whole question and may be incomplete. If the answer depends "
    "on a specific entity, such as a drug or condition, that has not appeared in the evidence, "
    "identify it from the available evidence or reasoning, then call medical_evidence_search "
    "again with that entity. Do not invent an answer while evidence is incomplete."
)


@dataclass
class RAGConfig:
    candidate_limit: int = 30
    evidence_limit: int = 8
    minimum_evidence: int = 1
    minimum_rerank_score: float = 0.0
    require_multiple_documents: bool = False
    max_evidence_age_days: Optional[int] = None


class RAGPipeline:
    def __init__(
        self,
        repository: RAGRepository,
        lexical: Optional[Retriever],
        dense: Optional[Retriever],
        *,
        query_planner: Optional[MedicalQueryPlanner] = None,
        reranker: Optional[Reranker] = None,
        config: Optional[RAGConfig] = None,
        decomposer: Optional[QueryDecomposer] = None,
    ) -> None:
        if lexical is None and dense is None:
            raise ValueError("At least one retriever is required.")
        self.repository = repository
        self.lexical = lexical
        self.dense = dense
        self.query_planner = query_planner or MedicalQueryPlanner()
        self.reranker = reranker or HeuristicReranker()
        self.config = config or RAGConfig()
        self.decomposer = decomposer

    def retrieve(self, text: str, filters: RetrievalFilters | None = None) -> EvidenceBundle:
        """Retrieve evidence for ``text``.

        With no ``decomposer`` configured, behaves exactly as before: one
        retrieval against the whole text. With one configured, the question
        is first classified (single_hop / parallel / sequential -- see
        ``agent/rag/decomposition.py``); a "parallel" verdict fans out into
        one retrieval per independent sub-question and merges the results,
        a "sequential" verdict runs the normal single retrieval but attaches
        a hint telling the model to chain ``medical_evidence_search`` calls,
        and any classification failure fails closed to plain single_hop.
        """
        check_execution_control()
        decomposition: Optional[QueryDecomposition] = None
        if self.decomposer is not None:
            try:
                decomposition = self.decomposer.decompose(text)
            except ControlSignal:
                raise
            except Exception:
                decomposition = None
            check_execution_control()
        if decomposition is not None and decomposition.mode == "parallel" and decomposition.subquestions:
            bundle = self._retrieve_parallel(text, decomposition, filters)
            emit_retrieval_trace(bundle)
            return bundle
        bundle = self._retrieve_single(text, filters)
        if decomposition is not None and decomposition.mode == "sequential":
            bundle.query.mode = "sequential"
            bundle.decomposition_hint = _SEQUENTIAL_HINT
        emit_retrieval_trace(bundle)
        return bundle

    def _retrieve_parallel(
        self, original_text: str, decomposition: QueryDecomposition, filters: RetrievalFilters | None,
    ) -> EvidenceBundle:
        sub_bundles = []
        for subquestion in decomposition.subquestions:
            check_execution_control()
            sub_bundles.append(self._retrieve_single(subquestion, filters))
        check_execution_control()
        query = self.query_planner.plan(original_text, filters)
        query.subquestions = list(decomposition.subquestions)
        query.mode = "parallel"
        return _merge_parallel_bundles(query, sub_bundles)

    def _retrieve_single(self, text: str, filters: RetrievalFilters | None) -> EvidenceBundle:
        check_execution_control()
        query = self.query_planner.plan(text, filters)
        check_execution_control()
        result_sets: Dict[str, list] = {}
        degraded: List[str] = []
        for retriever in (self.lexical, self.dense):
            if retriever is None:
                continue
            check_execution_control()
            try:
                result_sets[retriever.name] = retriever.search(query, self.config.candidate_limit)
            except ControlSignal:
                raise
            except Exception:
                degraded.append(retriever.name)
            check_execution_control()
        if not result_sets:
            return EvidenceBundle(
                EvidenceStatus.RETRIEVAL_FAILED, query,
                missing_information=["All configured retrievers failed."],
                degraded_components=degraded,
            )
        source_scores = {
            name: {hit.chunk_id: hit.score for hit in hits} for name, hits in result_sets.items()
        }
        evidence: List[Evidence] = []
        seen_chunks: set[str] = set()
        for fused in reciprocal_rank_fusion(result_sets):
            check_execution_control()
            chunk = self.repository.get_chunk(fused.chunk_id)
            document = self.repository.get_document(chunk.document_id) if chunk else None
            if not chunk or not document or chunk.id in seen_chunks:
                continue
            seen_chunks.add(chunk.id)
            parent = self.repository.get_chunk(chunk.parent_chunk_id) if chunk.parent_chunk_id else None
            evidence.append(Evidence(
                document=document,
                chunk=chunk,
                parent_chunk=parent,
                citation=Citation(
                    document.id, chunk.id, document.title, document.publisher,
                    document.version, chunk.section_path, document.source_url,
                    chunk.page_start, chunk.page_end,
                ),
                bm25_score=source_scores.get("bm25", {}).get(chunk.id),
                dense_score=source_scores.get("dense", {}).get(chunk.id),
                rrf_score=fused.score,
            ))
        candidates = list(evidence)
        try:
            check_execution_control()
            evidence = self.reranker.rerank(query, evidence)
        except ControlSignal:
            raise
        except Exception:
            degraded.append("reranker")
        check_execution_control()
        evidence = [
            item for item in evidence
            if (item.rerank_score if item.rerank_score is not None else item.rrf_score)
            >= self.config.minimum_rerank_score
        ][:self.config.evidence_limit]
        conflicts = self._find_conflicts(evidence)
        documents = {item.document.id for item in evidence}
        enough = len(evidence) >= self.config.minimum_evidence and (
            not self.config.require_multiple_documents or len(documents) >= 2
        )
        stale = self._all_stale(evidence)
        if conflicts:
            status = EvidenceStatus.CONFLICTING
        elif stale:
            status = EvidenceStatus.STALE
        elif enough:
            status = EvidenceStatus.SUFFICIENT
        else:
            status = EvidenceStatus.INSUFFICIENT
        if stale:
            missing = ["Matching evidence exists but is older than the configured review window."]
        else:
            missing = [] if enough else ["Not enough independently matching evidence was retrieved."]
        check_execution_control()
        return EvidenceBundle(status, query, evidence, conflicts, missing, degraded, candidates=candidates)

    def _all_stale(self, evidence: List[Evidence]) -> bool:
        days = self.config.max_evidence_age_days
        if days is None or not evidence:
            return False
        cutoff = utc_now() - timedelta(days=days)
        return all(
            (item.document.reviewed_at or item.document.effective_at or item.document.published_at)
            is not None
            and (item.document.reviewed_at or item.document.effective_at or item.document.published_at) < cutoff
            for item in evidence
        )

    @staticmethod
    def _find_conflicts(evidence: List[Evidence]) -> List[EvidenceConflict]:
        groups: Dict[str, Dict[str, List[str]]] = {}
        for item in evidence:
            group = str(item.chunk.metadata.get("conflict_group") or item.document.metadata.get("conflict_group", ""))
            stance = str(item.chunk.metadata.get("stance") or item.document.metadata.get("stance", ""))
            if group and stance:
                groups.setdefault(group, {}).setdefault(stance, []).append(item.chunk.id)
        return [
            EvidenceConflict(group, [item for ids in stances.values() for item in ids], list(stances))
            for group, stances in groups.items() if len(stances) > 1
        ]


def _merge_parallel_bundles(query: MedicalQuery, sub_bundles: List[EvidenceBundle]) -> EvidenceBundle:
    """Combine one EvidenceBundle per independent sub-question into one.

    Conservative by design (matches the fail-closed spirit of the rest of
    this module): the merged bundle is only SUFFICIENT if *every*
    sub-question individually got sufficient evidence -- a parallel
    compound question half-answered is not "sufficient," it's silently
    dropping half the user's question.
    """
    evidence: List[Evidence] = []
    seen_chunks: set[str] = set()
    candidates: List[Evidence] = []
    seen_candidates: set[str] = set()
    conflicts: List[EvidenceConflict] = []
    degraded: List[str] = []
    missing: List[str] = []
    for sub in sub_bundles:
        for item in sub.candidates:
            key = item.chunk.id
            if key not in seen_candidates:
                seen_candidates.add(key)
                candidates.append(item)
        for item in sub.evidence:
            if item.chunk.id in seen_chunks:
                continue
            seen_chunks.add(item.chunk.id)
            evidence.append(item)
        conflicts.extend(sub.conflicts)
        for name in sub.degraded_components:
            if name not in degraded:
                degraded.append(name)
        if sub.status != EvidenceStatus.SUFFICIENT:
            detail = " ".join(sub.missing_information) or sub.status.value
            missing.append(f"Subquestion [{sub.query.normalized}]: {detail}")

    statuses = {sub.status for sub in sub_bundles}
    if conflicts:
        status = EvidenceStatus.CONFLICTING
    elif statuses == {EvidenceStatus.RETRIEVAL_FAILED}:
        status = EvidenceStatus.RETRIEVAL_FAILED
    elif statuses <= {EvidenceStatus.SUFFICIENT, EvidenceStatus.STALE} and EvidenceStatus.STALE in statuses:
        status = EvidenceStatus.STALE
    elif statuses == {EvidenceStatus.SUFFICIENT}:
        status = EvidenceStatus.SUFFICIENT
    else:
        status = EvidenceStatus.INSUFFICIENT
    return EvidenceBundle(status, query, evidence, conflicts, missing, degraded, candidates=candidates)


class CitationCounter:
    """Shared, mutable [E#] numbering state across multiple
    ``format_evidence_context`` calls within one run.

    Without one, every call restarts at [E1] -- fine when a run only ever
    retrieves once, but the mandatory ``RAGContextProvider`` injection and
    each ``medical_evidence_search`` follow-up call each call
    ``format_evidence_context`` independently, so a run with a follow-up
    search ends up with two *different* pieces of evidence both labeled
    [E1] -- a citation collision a model citing across both passes can't be
    told apart (found empirically running examples/rag_multihop_eval.py;
    see README's "Query decomposition" section).

    Pass the *same* instance to both a ``RAGContextProvider`` and a
    ``medical_evidence_search`` tool built from ``create_rag_search_tool``
    (as ``app/server.py`` does) so their citations share one numbering
    sequence for the run. Not thread-safe by design -- tool calls within
    one ReAct run are dispatched sequentially (see
    ``agent/trigger/react_loop.py``'s ``_act_node``), so there's nothing to
    guard against; don't share one instance across concurrent runs.
    """

    def __init__(self, start: int = 1) -> None:
        self._next = start

    @property
    def next_index(self) -> int:
        """The index the next citation will get; persist it across a resume."""
        return self._next

    def take(self, count: int) -> int:
        """Reserve ``count`` consecutive indices; return the first one."""
        first = self._next
        self._next += count
        return first


@dataclass
class _SourceWindow:
    items: List[Evidence]
    text: str
    start: int
    end: int
    spans: List[Dict[str, int]]
    expandable: bool = False
    parsing: Optional[Dict[str, Any]] = None


def _source_window(item: Evidence) -> _SourceWindow:
    chunk, parent = item.chunk, item.parent_chunk
    spans = chunk.metadata.get("source_spans") or [{"start": chunk.char_start, "end": chunk.char_end}]
    if chunk.metadata.get("source_format") != "plain_text" or "context_spans" not in chunk.metadata:
        return _SourceWindow([item], chunk.text, chunk.char_start, chunk.char_end, spans)
    context = chunk.metadata["context_spans"]
    if not isinstance(context, list) or len(context) != 1 or not isinstance(context[0], dict):
        raise ValueError("Plain evidence has an invalid context window.")
    start, end = context[0].get("start"), context[0].get("end")
    if (
        type(start) is not int or type(end) is not int or parent is None
        or parent.id != chunk.parent_chunk_id or parent.document_id != item.document.id
        or chunk.document_id != item.document.id or parent.section_path != chunk.section_path
        or not 0 <= parent.char_start <= start <= chunk.char_start < chunk.char_end <= end <= parent.char_end
        or end > len(item.document.normalized_content)
    ):
        raise ValueError("Plain evidence context falls outside its source parent.")
    text = item.document.normalized_content[start:end]
    if (
        text != parent.text[start - parent.char_start:end - parent.char_start]
        or chunk.text != item.document.normalized_content[chunk.char_start:chunk.char_end]
    ):
        raise ValueError("Plain evidence context does not match the stored source.")
    parsing = chunk.metadata.get("context_parsing")
    if isinstance(chunk.metadata.get("parsing"), dict) and not isinstance(parsing, dict):
        raise ValueError("Expanded parsed evidence is missing source provenance.")
    return _SourceWindow([item], text, start, end, [{"start": start, "end": end}], True, parsing)


def _merge_source_windows(windows: List[_SourceWindow]) -> List[_SourceWindow]:
    merged: List[_SourceWindow] = []
    for window in windows:
        if not window.expandable:
            merged.append(window)
            continue
        matches: List[int] = []
        start, end = window.start, window.end
        changed = True
        while changed:
            changed = False
            for index, existing in enumerate(merged):
                if index in matches or not existing.expandable:
                    continue
                if (
                    existing.items[0].document.id == window.items[0].document.id
                    and existing.items[0].chunk.parent_chunk_id == window.items[0].chunk.parent_chunk_id
                    and existing.start < end and start < existing.end
                ):
                    matches.append(index)
                    start, end = min(start, existing.start), max(end, existing.end)
                    changed = True
        if not matches:
            merged.append(window)
            continue
        items: List[Evidence] = []
        methods: List[str] = []
        pages: List[int] = []
        parsing: Optional[Dict[str, Any]] = None
        for part in [merged[index] for index in sorted(matches)] + [window]:
            for item in part.items:
                if not any(old.chunk.id == item.chunk.id for old in items):
                    items.append(item)
            if part.parsing is not None:
                parsing = {}
                for method in part.parsing.get("extraction_methods", []):
                    if isinstance(method, str) and method not in methods:
                        methods.append(method)
                pages.extend(value for key in ("page_start", "page_end")
                             if type(value := part.parsing.get(key)) is int and value > 0)
        if parsing is not None:
            parsing = {"extraction_methods": methods,
                       "page_start": min(pages) if pages else None,
                       "page_end": max(pages) if pages else None}
        combined = _SourceWindow(
            items, items[0].document.normalized_content[start:end], start, end,
            [{"start": start, "end": end}], True, parsing,
        )
        first = min(matches)
        merged = [part for index, part in enumerate(merged) if index not in matches]
        merged.insert(first, combined)
    return merged


def _parsed_source_context(item: Evidence, parsing: Optional[Dict[str, Any]] = None) -> List[str]:
    parsing = item.chunk.metadata.get("parsing") if parsing is None else parsing
    if not isinstance(parsing, dict):
        return []
    raw_methods = parsing.get("extraction_methods", [])
    if not isinstance(raw_methods, list):
        raw_methods = []
    methods = [" ".join(method.split())[:128] for method in raw_methods[:16] if isinstance(method, str)]
    lines = ["Extraction methods: " + (", ".join(methods) or "Not specified")]
    start = parsing.get("page_start", item.chunk.page_start)
    end = parsing.get("page_end", item.chunk.page_end)
    if type(start) is int and start > 0:
        page = str(start)
        if type(end) is int and end > start:
            page += f"-{end}"
        lines.append("Original pages: " + page)
    if any(
        isinstance(method, str) and ("description" in method.lower() or "generated" in method.lower())
        for method in raw_methods
    ):
        lines.append("Extraction note: this evidence includes model-generated descriptions, not direct source text. Check the original material; do not treat descriptions as verified medical facts.")
    if any(isinstance(method, str) and "unverified" in method.lower() for method in raw_methods):
        lines.append("Extraction note: the image extraction method is unverified and may include recognition errors or generated content. Check the original; do not treat this as verified source text.")
    return lines


def _source_window_metadata(window: _SourceWindow) -> Dict[str, Any]:
    """Expose provenance for the complete window, including adjacent text."""
    chunk = window.items[0].chunk
    original = chunk.metadata.get("parsing")
    parsing = window.parsing if window.parsing is not None else original
    if not isinstance(parsing, dict):
        return {}
    original = original if isinstance(original, dict) else {}
    methods = parsing.get("extraction_methods", [])
    return {
        "asset_id": parsing.get("asset_id", original.get("asset_id")),
        "extraction_methods": list(methods) if isinstance(methods, list) else methods,
        "page_start": parsing.get("page_start", None if window.expandable else chunk.page_start),
        "page_end": parsing.get("page_end", None if window.expandable else chunk.page_end),
    }


def format_evidence_context(
    bundle: EvidenceBundle, citation_counter: Optional[CitationCounter] = None,
    *, max_tokens: int = 8192, count_tokens: Callable[[str], int] = conservative_tokens,
) -> str:
    """Keep the string API while assembling complete, traceable source windows."""
    return assemble_evidence_context(
        bundle, citation_counter, max_tokens=max_tokens, count_tokens=count_tokens,
    ).text


def assemble_evidence_context(
    bundle: EvidenceBundle, citation_counter: Optional[CitationCounter] = None,
    *, max_tokens: int = 8192, count_tokens: Callable[[str], int] = conservative_tokens,
) -> EvidenceContext:
    """Select whole neighboring windows without changing stored chunks or claims."""
    validate_token_limit(max_tokens)
    counter = citation_counter or CitationCounter()
    start = counter.take(0)
    selected: List[_SourceWindow] = []
    requested = list(dict.fromkeys(item.chunk.id for item in bundle.evidence))
    notice = "\nEvidence omitted: a complete source window could not fit the budget or be verified. Retrieve narrower evidence before making comparisons or aggregate claims."

    def status_for(omitted: bool) -> EvidenceStatus:
        if omitted and bundle.status == EvidenceStatus.SUFFICIENT:
            return EvidenceStatus.INSUFFICIENT
        return bundle.status

    def selected_ids(windows: List[_SourceWindow]) -> List[str]:
        found = {item.chunk.id for window in windows for item in window.items}
        return [chunk_id for chunk_id in requested if chunk_id in found]

    def render(windows: List[_SourceWindow]) -> str:
        ids = selected_ids(windows)
        omitted = len(ids) < len(requested)
        items = [window.items[0] for window in windows]
        value = _render_evidence_context(
            replace(bundle, evidence=items, status=status_for(omitted)), CitationCounter(start), windows,
        )
        return value + (notice if omitted else "")

    prepared: List[_SourceWindow] = []
    seen: set[str] = set()
    for item in bundle.evidence:
        check_execution_control()
        if item.chunk.id in seen:
            continue
        seen.add(item.chunk.id)
        try:
            window = _source_window(item)
        except ValueError:
            continue
        prepared.append(window)
    complete = _merge_source_windows(prepared)
    # An interim omission notice can be longer than the final merged context.
    # Try complete delivery first so that temporary overhead cannot reject it.
    if count_tokens(render(complete)) <= max_tokens:
        selected = complete
    else:
        for window in prepared:
            check_execution_control()
            candidate = _merge_source_windows(selected + [window])
            if count_tokens(render(candidate)) <= max_tokens:
                selected = candidate
    result = render(selected)
    if count_tokens(result) > max_tokens:
        raise ValueError("RAG evidence metadata exceeds max_tokens; narrow the query or increase the context budget.")
    counter.take(len(selected))
    ids = selected_ids(selected)
    omitted_ids = [chunk_id for chunk_id in requested if chunk_id not in ids]
    windows = [
        {"document_id": window.items[0].document.id,
         "parent_chunk_id": window.items[0].chunk.parent_chunk_id,
         "chunk_ids": [item.chunk.id for item in window.items],
         "start": window.start, "end": window.end, "text": window.text,
         "source_spans": window.spans, "citation_index": start + index,
         **_source_window_metadata(window)}
        for index, window in enumerate(selected)
    ]
    return EvidenceContext(result, status_for(bool(omitted_ids)), ids, omitted_ids, windows)


def _render_evidence_context(
    bundle: EvidenceBundle, citation_counter: Optional[CitationCounter] = None,
    windows: Optional[List[_SourceWindow]] = None,
) -> str:
    """Render ``bundle`` as the text injected into the model's context.

    ``citation_counter`` is optional and defaults to a fresh, private one
    (today's behavior: this call's citations start at [E1]). Pass a shared
    ``CitationCounter`` to make citations from multiple calls in the same
    run number continuously instead of colliding -- see ``CitationCounter``.
    """
    counter = citation_counter or CitationCounter()
    start_index = counter.take(len(bundle.evidence))
    lines = [f"Evidence status: {bundle.status.value}", f"Retrieval query: {bundle.query.normalized}"]
    if bundle.query.mode != "single_hop":
        lines.append(f"Query mode: {bundle.query.mode}")
    if bundle.query.subquestions:
        lines.append("Decomposed subquestions: " + " | ".join(bundle.query.subquestions))
    if bundle.decomposition_hint:
        lines.append("Multi-hop hint: " + bundle.decomposition_hint)
    if bundle.degraded_components:
        lines.append("Degraded components: " + ", ".join(bundle.degraded_components))
    if bundle.missing_information:
        lines.append("Missing information: " + " ".join(bundle.missing_information))
    for offset, item in enumerate(bundle.evidence):
        index = start_index + offset
        citation = item.citation
        lines.extend([
            f"[E{index}] {citation.title} | {citation.publisher} | v{citation.version} | "
            f"{' > '.join(citation.section_path)} | document_id={citation.document_id} | chunk_id={citation.chunk_id}",
            f"Jurisdiction: {item.document.jurisdiction or 'Not specified'} | Source language: {item.document.language} | "
            f"Document type: {item.document.document_type} | "
            f"Summary only: {bool(item.document.metadata.get('summary_only') or item.document.metadata.get('curated_summary'))} | "
            f"Professional review required: {bool(item.document.metadata.get('review_required'))}",
        ])
        window = windows[offset] if windows is not None else None
        lines.extend(_parsed_source_context(item, window.parsing if window is not None else None))
        if window is not None and window.expandable:
            lines.append(
                f"Source window: parent_chunk_id={item.chunk.parent_chunk_id} | "
                f"normalized_chars=[{window.start},{window.end}) | "
                f"matched_chunk_ids={','.join(part.chunk.id for part in window.items)}"
            )
            if window.start < item.chunk.char_start or window.end > item.chunk.char_end:
                lines.append("Includes adjacent source text. This window is not the entire section; further conditions may occur outside it.")
        table = item.chunk.metadata
        if table.get("table_id"):
            lines.append(f"Table: {table.get('table_title', '')} | table_id={table['table_id']}")
            lines.append(f"Rows: {table.get('table_row_start', 0)}-{table.get('table_row_end', 0)} of {table.get('table_row_count', 0)}")
            if not table.get("table_complete"):
                lines.append("Partial table: only this row group is shown. Retrieve other row groups before claiming totals, extrema, or whole-table comparisons.")
            lines.extend(table.get("table_warnings", []))
        lines.extend([
            window.text if window is not None else item.chunk.text,
            f"Source: {citation.source_url or 'Not provided'}",
        ])
    if bundle.conflicts:
        lines.append("Conflicting evidence was detected. Explain the disagreement to the user; do not resolve it without support.")
    return "\n".join(lines)
