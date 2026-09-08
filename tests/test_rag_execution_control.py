"""Cancellation ends retrieval instead of silently producing degraded evidence."""

from __future__ import annotations

import threading
import time

import pytest

from agent.execution_control import ExecutionCancelled, ExecutionControl, use_execution_control
from agent.rag import InMemoryRAGRepository, LLMQueryDecomposer, RAGPipeline
from agent.rag.decomposition import QueryDecomposition


class EmptyRetriever:
    name = "empty"

    def search(self, query, limit=20):
        return []


@pytest.mark.parametrize("stage", ["decomposition", "retrieval", "rerank"])
def test_pipeline_propagates_control_signal_instead_of_degrading(stage):
    signal = ExecutionCancelled("stop")

    class StopDecomposer:
        def decompose(self, text):
            raise signal

    class StopRetriever:
        name = "stop"

        def search(self, query, limit=20):
            raise signal

    class StopReranker:
        def rerank(self, query, evidence):
            raise signal

    pipeline = RAGPipeline(
        InMemoryRAGRepository(),
        StopRetriever() if stage == "retrieval" else EmptyRetriever(), None,
        decomposer=StopDecomposer() if stage == "decomposition" else None,
        reranker=StopReranker() if stage == "rerank" else None,
    )
    with pytest.raises(ExecutionCancelled) as caught:
        pipeline.retrieve("query")
    assert caught.value is signal


def test_llm_decomposer_does_not_swallow_cancellation():
    class StopLLM:
        def chat(self, messages, tools=None):
            raise ExecutionCancelled("stop")

    with pytest.raises(ExecutionCancelled):
        LLMQueryDecomposer(StopLLM()).decompose("query")


def test_cancelled_first_subquestion_never_starts_second_one():
    cancel = threading.Event()
    queries = []

    class ParallelDecomposer:
        def decompose(self, text):
            return QueryDecomposition("parallel", ["first", "second"])

    class CancelAfterSearch:
        name = "cancel"

        def search(self, query, limit=20):
            queries.append(query.normalized)
            cancel.set()
            return []

    pipeline = RAGPipeline(
        InMemoryRAGRepository(), CancelAfterSearch(), None,
        decomposer=ParallelDecomposer(),
    )
    with use_execution_control(ExecutionControl(time.monotonic() + 10, cancel)):
        with pytest.raises(ExecutionCancelled):
            pipeline.retrieve("query")
    assert queries == ["first"]
