"""Thin LLM client wrappers.

This module defines a small, provider-agnostic interface (:class:`BaseLLM`) for
chat completions with tool-calling, plus two concrete implementations:

* :class:`MockLLM` -- a deterministic, dependency-free "LLM" that is good enough
  to drive the ReAct loop over the sample eval tasks. It lets the whole repo run
  (and CI pass) **without an API key**.
* :class:`OpenAILLM` -- a real client that talks to the OpenAI chat-completions
  API when ``OPENAI_API_KEY`` is set and the ``openai`` package is installed.

Keeping the surface area tiny is deliberate: the point of this project is to show
the agent *internals*, not to wrap every provider feature.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import random
import re
import threading
import time
from abc import ABC, abstractmethod
from contextlib import aclosing, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional

from .async_utils import run_in_thread
from .errors import ControlSignal
from .execution_control import ExecutionCancelled, get_execution_control
from .llm_clients import LLMClientPool, get_default_client_pool
from .metrics import METRICS
from .provider_gate import PermitOutcome, ProviderGate, rough_tokens
from .retry import RetryPolicy, TransientLLMError, call_with_retry, client_kwargs, is_retryable, retry_after_of, status_of


_output_limits: ContextVar[Dict[int, int]] = ContextVar("llm_request_output_limits", default={})


def _record_tokens(usage: Usage) -> None:
    try:
        counter = METRICS.counter("agent_llm_tokens_total", "Provider-reported tokens", ("kind",))
        counter.labels(kind="prompt").inc(usage.prompt_tokens)
        counter.labels(kind="completion").inc(usage.completion_tokens)
    except Exception:
        pass


def _record_stream_time(name: str, started: float, **labels: str) -> None:
    try:
        METRICS.histogram(name, "Provider streaming latency", tuple(labels)).labels(**labels).observe(
            time.perf_counter() - started,
        )
    except Exception:
        pass


def _positive_output_limit(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("max_output_tokens must be a positive integer.")
    return value


@contextmanager
def _output_limit_scope(llm: Any, maximum: int) -> Iterator[None]:
    limits = dict(_output_limits.get())
    maximum = _positive_output_limit(maximum)
    configured = getattr(llm, "max_output_tokens", None)
    if configured is not None:
        maximum = min(maximum, _positive_output_limit(configured))
    if id(llm) in limits:
        maximum = min(maximum, limits[id(llm)])
    limits[id(llm)] = maximum
    token = _output_limits.set(limits)
    try:
        yield
    finally:
        _output_limits.reset(token)


def _request_output_limit(llm: Any) -> Optional[int]:
    return _output_limits.get().get(id(llm), getattr(llm, "max_output_tokens", None))


def _gate_options(llm: Any, messages: Any, tools: Any, output_limit: Optional[int]) -> Dict[str, Any]:
    gate = getattr(llm, "_gate", None)
    if gate is None:
        return {}
    return {
        "gate": gate,
        "estimated_tokens": rough_tokens(messages, tools, output_limit if output_limit is not None
                                         else gate.limits.default_output_tokens),
        "usage_of": lambda response: (response.usage.prompt_tokens + response.usage.completion_tokens)
        if getattr(response, "usage", None) else None,
    }


def _stream_deadline(policy: RetryPolicy) -> Optional[float]:
    started = time.monotonic()
    remaining = policy.total_deadline_seconds
    control = get_execution_control()
    if control is not None:
        remaining = min(remaining, control.remaining()) if remaining is not None else control.remaining()
    return started + remaining if remaining is not None else None


def _stream_outcome(exc: BaseException) -> PermitOutcome:
    if isinstance(exc, ControlSignal) or not isinstance(exc, Exception):
        return PermitOutcome.CANCELLED
    if is_retryable(exc):
        return PermitOutcome.THROTTLED if status_of(exc) == 429 else PermitOutcome.PROVIDER_FAILURE
    return PermitOutcome.REJECTED if status_of(exc) is not None else PermitOutcome.CANCELLED


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class ToolCall:
    """A single tool invocation requested by the model.

    ``arguments`` is normally the decoded JSON object. When the provider
    sent something that will not decode, it is the raw text instead --
    see :func:`parse_tool_arguments` for why that is better than ``{}``.
    """

    id: str
    name: str
    arguments: Any


def parse_tool_arguments(raw: Optional[str]) -> Any:
    """Decode one tool call's ``arguments`` payload.

    Returns the raw string unchanged when it will not parse. The obvious
    alternative -- falling back to ``{}`` -- is wrong in a way that is hard
    to see: ``{}`` is a *valid* call for any tool whose parameters all have
    defaults, so a truncated or garbled argument list silently becomes a
    call the model never made, running with defaults it never chose, and
    nothing in the transcript tells the model its call was malformed. A
    non-dict lands in :meth:`~agent.trigger.dispatch.ToolDispatcher.dispatch`'s
    existing recoverable "arguments must be a JSON object" branch instead,
    which is exactly the intended handling: the model is told, and gets a
    retry. See BUGS.md #10.

    An empty payload still means ``{}`` -- that is a no-argument call, not
    a broken one.
    """

    text = raw or ""
    if not text.strip():
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


@dataclass
class Usage:
    """Token accounting for a single LLM call.

    ``estimated`` marks numbers this repo computed rather than read from the
    provider. Streaming responses are the case that matters: most providers
    send no usage block with a stream, so the alternative to estimating is
    reporting zero — and a budget that reads zero is not a budget. Reporting
    an estimate is fine; reporting it as measured is not.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated: bool = False

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class LLMResponse:
    """Normalized response returned by every :class:`BaseLLM`."""

    content: Optional[str] = None
    tool_calls: List[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    finish_reason: Optional[str] = None

    @property
    def wants_tool(self) -> bool:
        return bool(self.tool_calls)


def estimate_tokens(text: str) -> int:
    """Cheap, deterministic token estimate (~4 chars/token).

    Good enough for the budget guard; avoids pulling in ``tiktoken``.
    """

    if not text:
        return 0
    return max(1, len(text) // 4)


# ---------------------------------------------------------------------------
# Base interface
# ---------------------------------------------------------------------------
class BaseLLM(ABC):
    """Provider-agnostic chat interface used by the agent."""

    @abstractmethod
    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> LLMResponse:
        """Run one chat completion, optionally exposing ``tools``."""

    @abstractmethod
    def embed(self, text: str) -> List[float]:
        """Return an embedding vector for ``text`` (used by long-term memory)."""

    def close(self) -> None:
        """Release an owned client; shared callers retain lifecycle responsibility."""

    async def astream(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ):
        """Async generator that yields SSE-style dicts during a chat completion.

        Each yield is a dict with ``type`` and ``data`` keys, suitable for
        Server-Sent Events in a web server.  Subclasses that support streaming
        override this; the default falls back to a single-text yield from
        :meth:`chat`.
        """
        response = await run_in_thread(self.chat, messages, tools)
        if response.content:
            yield {"type": "text", "data": response.content}
        for tc in response.tool_calls:
            yield {
                "type": "tool_call",
                "data": {"id": tc.id, "name": tc.name, "arguments": tc.arguments},
            }
        if response.finish_reason is not None:
            yield {"type": "finish", "data": {"reason": response.finish_reason}}


# ---------------------------------------------------------------------------
# Mock implementation (zero-dependency, deterministic)
# ---------------------------------------------------------------------------
# Canned "knowledge base" so web-search-style tasks are deterministic.
_MOCK_SEARCH_KB: Dict[str, str] = {
    "capital of france": "Paris is the capital of France.",
    "capital of japan": "Tokyo is the capital of Japan.",
    "tallest mountain": "Mount Everest is the tallest mountain on Earth at 8,849 m.",
    "speed of light": "The speed of light is approximately 299,792 km/s.",
    "python creator": "Python was created by Guido van Rossum.",
}

# Dropped from mock embeddings so similarity reflects content words.
_EMBED_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "of", "to", "in", "on",
    "for", "and", "or", "with", "as", "at", "by", "from", "this", "that", "it",
    "what", "which", "who", "how", "when", "where", "why", "do", "does", "did",
    "about", "tell", "me", "my", "your", "i", "you",
}

_WORD_OPS = {
    "plus": "+",
    "add": "+",
    "added to": "+",
    "minus": "-",
    "subtract": "-",
    "times": "*",
    "multiplied by": "*",
    "multiply": "*",
    "divided by": "/",
    "divide": "/",
}


class MockLLM(BaseLLM):
    """A deterministic stand-in for a real LLM.

    The behaviour is intentionally simple but it is enough to exercise the full
    think -> act -> observe loop:

    1. If the latest turn contains a tool result (role ``tool``), synthesize a
       final answer that embeds the observation(s).
    2. Otherwise, inspect the user's request and decide which registered tool to
       call, extracting arguments heuristically.
    3. If no tool fits, answer directly.

    It never relies on randomness, so eval runs are reproducible.
    """

    def __init__(self, **_: Any) -> None:
        # Kept for API parity with OpenAILLM (e.g. model/temperature kwargs).
        pass

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> LLMResponse:
        tools = tools or []
        tool_names = {t["function"]["name"] for t in tools}
        prompt_tokens = estimate_tokens(json.dumps(messages))

        # (0) Grader mode: if asked to act as an LLM-as-judge, return PASS/FAIL.
        if self._is_grader_prompt(messages):
            verdict = self._grade(messages)
            return LLMResponse(content=verdict, usage=Usage(prompt_tokens, 1))

        # (1) Do we already have observations to answer from?
        observations = [m for m in messages if m.get("role") == "tool"]
        if observations:
            latest = observations[-1]
            if (
                latest.get("name") == "spawn_subagent"
                and "wait_subagents" in tool_names
            ):
                try:
                    spawned = json.loads(str(latest.get("content") or ""))
                    task_id = spawned["task_id"]
                except (json.JSONDecodeError, KeyError, TypeError):
                    pass
                else:
                    return LLMResponse(
                        tool_calls=[
                            ToolCall(
                                id="call_wait_subagents",
                                name="wait_subagents",
                                arguments={
                                    "task_ids": [task_id],
                                    "timeout_seconds": 30.0,
                                },
                            )
                        ],
                        usage=Usage(prompt_tokens, 8),
                    )
            answer = self._synthesize_answer(messages, observations)
            return LLMResponse(
                content=answer,
                usage=Usage(prompt_tokens, estimate_tokens(answer)),
            )

        # (2) Decide on a tool based on the most recent user message.
        user_text = self._last_user_text(messages)
        decision = self._decide_tool(user_text, tool_names)
        if decision is not None:
            name, args = decision
            call = ToolCall(id=f"call_{name}", name=name, arguments=args)
            return LLMResponse(
                tool_calls=[call],
                usage=Usage(prompt_tokens, 8),
            )

        # (3) Nothing fits -> answer directly.
        answer = f"I don't have a tool to handle: {user_text!r}."
        return LLMResponse(
            content=answer,
            usage=Usage(prompt_tokens, estimate_tokens(answer)),
        )

    def embed(self, text: str) -> List[float]:
        """Deterministic hashing bag-of-words embedding (256 dims).

        Not semantically rich, but stable and dependency-free, which is all the
        in-memory vector store needs for a runnable demo. Common stopwords are
        dropped so similarity is driven by content words, not "the"/"is".
        """

        dims = 256
        vec = [0.0] * dims
        for token in re.findall(r"\w+", text.lower()):
            if token in _EMBED_STOPWORDS:
                continue
            h = int(hashlib.md5(token.encode()).hexdigest(), 16)
            vec[h % dims] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    # -- helpers ----------------------------------------------------------
    @staticmethod
    def _is_grader_prompt(messages: List[Dict[str, Any]]) -> bool:
        for m in messages:
            if m.get("role") == "system":
                content = str(m.get("content") or "").lower()
                if "grader" in content or "'pass' or" in content:
                    return True
        return False

    @staticmethod
    def _grade(messages: List[Dict[str, Any]]) -> str:
        """Heuristic judge: FAIL on empty/error answers, PASS otherwise."""

        answer = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                answer = str(m.get("content") or "").lower()
                break
        if not answer or "error" in answer or "stopped" in answer or "don't have a tool" in answer:
            return "FAIL"
        return "PASS"

    @staticmethod
    def _last_user_text(messages: List[Dict[str, Any]]) -> str:
        for m in reversed(messages):
            if m.get("role") == "user":
                return str(m.get("content") or "")
        return ""

    def _decide_tool(
        self, text: str, tool_names: set
    ) -> Optional[tuple[str, Dict[str, Any]]]:
        lower = text.lower()

        if "spawn_subagent" in tool_names and any(
            keyword in lower
            for keyword in (
                "delegate",
                "subagent",
                "sub-agent",
                "worker agent",
                "委派",
                "子任务",
                "子代理",
            )
        ):
            role = "researcher" if any(
                keyword in lower
                for keyword in ("research", "search", "fetch", "web", "调查", "检索")
            ) else "analyst"
            return "spawn_subagent", {"role": role, "task": text}

        if "calculator" in tool_names:
            expr = self._extract_expression(text)
            if expr:
                return "calculator", {"expression": expr}

        if "datetime" in tool_names and any(
            kw in lower for kw in ("time", "date", "day", "today", "now")
        ):
            return "datetime", {}

        if "memory_search" in tool_names and any(
            kw in lower
            for kw in (
                "memory", "remember", "recall", "past", "previous",
                "stored", "history", "learned", "know about",
                "refund", "policy", "cost", "price", "product",
                "enterprise", "customer", "support", "office",
                "founded", "headquartered", "ceo",
            )
        ):
            return "memory_search", {"query": text}

        fetch_tools = [
            name for name in tool_names if name == "fetch" or name.endswith("__fetch")
        ]
        url_match = re.search(r"https?://[^\s<>'\"]+", text)
        if fetch_tools and ("fetch" in lower or url_match):
            return fetch_tools[0], {"url": url_match.group(0) if url_match else text}

        if "web_search" in tool_names and any(
            kw in lower
            for kw in ("search", "who", "what is", "capital", "tallest", "speed of")
        ):
            return "web_search", {"query": text}

        return None

    @staticmethod
    def _extract_expression(text: str) -> Optional[str]:
        """Pull an arithmetic expression out of free text."""

        lowered = text.lower()
        for word, op in _WORD_OPS.items():
            lowered = lowered.replace(word, op)
        # Keep only math-ish characters.
        candidate = re.sub(r"[^0-9\.\+\-\*\/\(\)% ]", " ", lowered)
        candidate = candidate.strip()
        # Require at least one operator and one digit to count as an expression.
        if re.search(r"\d", candidate) and re.search(r"[\+\-\*\/%]", candidate):
            return re.sub(r"\s+", " ", candidate).strip()
        return None

    @staticmethod
    def _synthesize_answer(
        messages: List[Dict[str, Any]], observations: List[Dict[str, Any]]
    ) -> str:
        latest = str(observations[-1].get("content") or "").strip()
        return f"Based on the tool result, the answer is: {latest}"


# ---------------------------------------------------------------------------
# Latency simulation for measuring admission and event-loop responsiveness
# ---------------------------------------------------------------------------
class _MockProviderError(Exception):
    def __init__(self, status_code: int, retry_after: float) -> None:
        from types import SimpleNamespace
        self.status_code = status_code
        self.response = SimpleNamespace(
            status_code=status_code,
            headers={"retry-after": str(retry_after)} if status_code == 429 else {},
        )
        super().__init__(f"Simulated provider HTTP {status_code}.")


class APITimeoutError(Exception):
    """Name-compatible mock timeout, with no dependency on a provider SDK."""


class LatencyMockLLM(MockLLM):
    """Exercise provider waits and faults without a network or API key."""

    model = "mock-latency"
    supports_output_shrink = False

    def __init__(self, *, min_ms: int = 2000, max_ms: int = 10000,
                 token_delay_ms: int = 20, seed: Optional[int] = None,
                 gate: Optional[ProviderGate] = None, error_rate: float = 0.0,
                 error_kind: str = "mixed", retry_after_seconds: float = 1.0,
                 retry_policy: Optional[RetryPolicy] = None, **kwargs: Any) -> None:
        if any(isinstance(value, bool) or not isinstance(value, int)
               for value in (min_ms, max_ms, token_delay_ms)):
            raise ValueError("Mock latency settings must be integers in milliseconds.")
        if not 0 <= min_ms <= max_ms or token_delay_ms < 0:
            raise ValueError("Require 0 <= min_ms <= max_ms and token_delay_ms >= 0.")
        if not math.isfinite(error_rate) or not 0 <= error_rate <= 1:
            raise ValueError("error_rate must be between 0 and 1.")
        if error_kind not in ("429", "503", "mixed"):
            raise ValueError("error_kind must be 429, 503, or mixed.")
        if not math.isfinite(retry_after_seconds) or retry_after_seconds < 0:
            raise ValueError("retry_after_seconds must be finite and non-negative.")
        super().__init__(**kwargs)
        self.min_ms, self.max_ms = min_ms, max_ms
        self.token_delay_ms = token_delay_ms
        self._rng = random.Random(seed)
        self._rng_lock = threading.Lock()
        self._gate = gate
        self.error_rate = error_rate
        self.error_kind = error_kind
        self.retry_after_seconds = retry_after_seconds
        self.retry_policy = retry_policy or RetryPolicy()
        self._failures = 0

    def _latency(self) -> float:
        with self._rng_lock:
            return self._rng.uniform(self.min_ms, self.max_ms) / 1000.0

    def _fault(self) -> None:
        with self._rng_lock:
            failed = self._rng.random() < self.error_rate
            if not failed:
                return
            self._failures += 1
            status = (429 if self._failures % 2 else 503) if self.error_kind == "mixed" else int(self.error_kind)
        raise _MockProviderError(status, self.retry_after_seconds)

    def _attempt(self, messages: List[Dict[str, Any]], tools: Any, timeout: float) -> LLMResponse:
        seconds = self._latency()
        control = get_execution_control()
        if control is None:
            time.sleep(min(seconds, timeout))
        else:
            control.wait(min(seconds, timeout))
        if seconds > timeout:
            raise APITimeoutError("Simulated provider attempt timed out.")
        self._fault()
        return super().chat(messages, tools=tools)

    def chat(self, messages: List[Dict[str, Any]],
             tools: Optional[List[Dict[str, Any]]] = None) -> LLMResponse:
        return call_with_retry(
            lambda timeout: self._attempt(messages, tools, timeout),
            policy=self.retry_policy, operation="chat",
            **_gate_options(self, messages, tools, _request_output_limit(self)),
        )

    async def astream(self, messages: List[Dict[str, Any]],
                      tools: Optional[List[Dict[str, Any]]] = None) -> AsyncIterator[Dict[str, Any]]:
        gate = getattr(self, "_gate", None)
        permit = None
        outcome = PermitOutcome.CANCELLED
        usage_tokens = None
        retry_after = None
        try:
            if gate is not None:
                output_limit = _request_output_limit(self)
                estimated = rough_tokens(messages, tools, output_limit if output_limit is not None
                                         else gate.limits.default_output_tokens)
                permit = await gate.acquire_async(estimated, deadline=_stream_deadline(self.retry_policy))
                control = get_execution_control()
                if control is not None:
                    control.check()
                permit.mark_dispatched()
            await asyncio.sleep(self._latency())
            self._fault()
            response = super().chat(messages, tools=tools)
            content = response.content or ""
            for index in range(0, len(content), 4):
                if index:
                    await asyncio.sleep(self.token_delay_ms / 1000.0)
                yield {"type": "text", "data": content[index:index + 4]}
            for call in response.tool_calls:
                yield {"type": "tool_call", "data": {
                    "id": call.id, "name": call.name, "arguments": call.arguments,
                }}
            usage_tokens = response.usage.total_tokens
            yield {"type": "usage", "data": {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "estimated": response.usage.estimated,
            }}
            yield {"type": "finish", "data": {
                "reason": response.finish_reason or ("tool_calls" if response.tool_calls else "stop"),
            }}
            outcome = PermitOutcome.SUCCESS
        except BaseException as exc:
            # Gate rejection occurs before simulated dispatch and already has
            # the correct dispatched=False marker for the run's token ledger.
            if gate is not None and permit is None:
                raise
            outcome = _stream_outcome(exc)
            if outcome in (PermitOutcome.THROTTLED, PermitOutcome.PROVIDER_FAILURE):
                retry_after = retry_after_of(exc)
                failure = TransientLLMError(f"LLM stream failed: {exc}")
                failure.dispatched = True
                raise failure from exc
            raise
        finally:
            if permit is not None:
                permit.complete(outcome, usage_tokens=usage_tokens)
                if retry_after is not None:
                    gate.note_retry_after(retry_after)

    async def astream_with_budget(
        self, messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None, *, max_output_tokens: int,
    ) -> AsyncIterator[Dict[str, Any]]:
        # Like MockLLM, this simulates usage; it does not truncate canned answers.
        _positive_output_limit(max_output_tokens)
        stream = self.astream(messages, tools=tools)
        try:
            while True:
                with _output_limit_scope(self, max_output_tokens):
                    try:
                        event = await anext(stream)
                    except StopAsyncIteration:
                        break
                yield event
        finally:
            with _output_limit_scope(self, max_output_tokens):
                await stream.aclose()


# ---------------------------------------------------------------------------
# Real OpenAI implementation
# ---------------------------------------------------------------------------
class OpenAILLM(BaseLLM):
    """Wraps the OpenAI chat-completions API.

    Imported lazily so the repo stays importable without the ``openai`` package.

    Set ``OPENAI_BASE_URL`` to point at any OpenAI-compatible endpoint
    (DeepSeek, Ollama, vLLM, etc.) without switching class. Explicit model
    names override ``OPENAI_MODEL`` and ``OPENAI_EMBED_MODEL``; unset or blank
    environment values retain the built-in chat and embedding defaults.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        temperature: float = 0.0,
        embed_model: Optional[str] = None,
        base_url: str | None = None,
        retry_policy: Optional[RetryPolicy] = None,
        api_key: str | None = None,
        max_output_tokens: Optional[int] = None,
        client_pool: Optional[LLMClientPool] = None,
        gate: Optional[ProviderGate] = None,
    ) -> None:
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as exc:  # pragma: no cover - exercised only w/o openai
            raise RuntimeError(
                "The 'openai' package is required for OpenAILLM. "
                "Install it or use MockLLM."
            ) from exc

        # An explicit key lets one process talk to several OpenAI-compatible
        # endpoints at once (see config/agent.yaml's `models:` tiers), which
        # reading a single fixed env var cannot express.
        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set; use MockLLM instead.")

        base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        self.retry_policy = retry_policy or RetryPolicy()
        self._gate = gate
        self._make_client(api_key=api_key, base_url=base_url, pool=client_pool or get_default_client_pool())
        self.model = model or os.environ.get("OPENAI_MODEL", "").strip() or "gpt-4o-mini"
        self.temperature = temperature
        self.embed_model = (
            embed_model
            or os.environ.get("OPENAI_EMBED_MODEL", "").strip()
            or "text-embedding-3-small"
        )
        self.max_output_tokens = (
            _positive_output_limit(max_output_tokens) if max_output_tokens is not None else None
        )

    def _make_client(self, *, api_key: str, base_url: Optional[str],
                     pool: Optional[LLMClientPool]) -> Any:
        options = client_kwargs(self.retry_policy)
        client = pool.sync_client(api_key=api_key, base_url=base_url, **options) if pool else None
        self._client_pooled = client is not None
        self._client_pool = pool if self._client_pooled else None
        if client is None:
            from openai import OpenAI

            kwargs: Dict[str, Any] = {"api_key": api_key, **options}
            if base_url:
                kwargs["base_url"] = base_url
            client = OpenAI(**kwargs)
        self._client = client
        return client

    def chat_with_budget(
        self, messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None, *, max_output_tokens: int,
    ) -> LLMResponse:
        """Apply one request's cap without mutating a shared client setting.

        Dispatch through ``self.chat`` so existing provider overrides and
        tracing adapters still run. An override sending its own HTTP request
        must explicitly support the budget interface too.
        """
        with _output_limit_scope(self, max_output_tokens):
            return self.chat(messages, tools=tools)

    def close(self) -> None:
        if not getattr(self, "_client_pooled", False):
            self._client.close()

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> LLMResponse:
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        output_limit = _request_output_limit(self)
        if output_limit is not None:
            kwargs["max_tokens"] = output_limit
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        resp = call_with_retry(
            lambda timeout: self._client.chat.completions.create(
                **kwargs, timeout=timeout
            ),
            policy=self.retry_policy,
            operation="chat",
            **_gate_options(self, messages, tools, output_limit),
        )
        choice = resp.choices[0].message

        tool_calls: List[ToolCall] = []
        for tc in choice.tool_calls or []:
            tool_calls.append(
                ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=parse_tool_arguments(tc.function.arguments),
                )
            )

        usage = Usage(
            prompt_tokens=getattr(resp.usage, "prompt_tokens", 0),
            completion_tokens=getattr(resp.usage, "completion_tokens", 0),
        )
        _record_tokens(usage)
        return LLMResponse(
            content=choice.content, tool_calls=tool_calls, usage=usage,
            finish_reason=getattr(resp.choices[0], "finish_reason", None),
        )

    async def astream_with_budget(
        self, messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None, *, max_output_tokens: int,
    ) -> AsyncIterator[Dict[str, Any]]:
        _positive_output_limit(max_output_tokens)
        stream = self.astream(messages, tools=tools)
        try:
            while True:
                # A yielded event runs caller code in the same task. Keep
                # this cap bound only while advancing the provider, so that
                # unrelated calls made by the consumer inherit no cap.
                with _output_limit_scope(self, max_output_tokens):
                    try:
                        event = await anext(stream)
                    except StopAsyncIteration:
                        break
                yield event
        finally:
            with _output_limit_scope(self, max_output_tokens):
                await stream.aclose()

    async def astream(
        self, messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Stream once, including final usage, and always close owned clients.

        The OpenAI-compatible providers used here accept ``max_tokens`` and
        ``stream_options.include_usage``. No retry occurs after a stream has
        started: emitted text must not be replayed. If the provider omits
        final usage, the runtime estimates the complete response instead.
        """
        if type(self).chat not in (OpenAILLM.chat, DeepSeekLLM.chat):
            # A subclass's custom chat backend must not suddenly be replaced
            # with SDK traffic merely because the base class gained streaming.
            response = await run_in_thread(self.chat, messages, tools)
            if response.content:
                yield {"type": "text", "data": response.content}
            for call in response.tool_calls:
                yield {"type": "tool_call", "data": {
                    "id": call.id, "name": call.name, "arguments": call.arguments,
                }}
            if response.usage.total_tokens > 0:
                yield {"type": "usage", "data": {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "estimated": response.usage.estimated,
                }}
            if response.finish_reason is not None:
                yield {"type": "finish", "data": {"reason": response.finish_reason}}
            return
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise RuntimeError("The 'openai' package is required for streaming.") from exc

        started = time.perf_counter()
        first_token = False
        final_usage = None
        outcome = "error"
        aclient = None
        pooled = False
        kwargs: Dict[str, Any] = {
            "model": self.model, "messages": messages,
            "temperature": self.temperature, "stream": True,
            "stream_options": {"include_usage": True},
        }
        output_limit = _request_output_limit(self)
        if output_limit is not None:
            kwargs["max_tokens"] = output_limit
        if tools:
            kwargs.update(tools=tools, tool_choice="auto")

        stream = None
        gate = getattr(self, "_gate", None)
        permit = None
        permit_outcome = PermitOutcome.CANCELLED
        retry_after = None
        deadline = _stream_deadline(self.retry_policy) if gate is not None else None
        try:
            pool = getattr(self, "_client_pool", None)
            if getattr(self, "_client_pooled", False) and pool is not None:
                aclient = await pool.async_client(
                    api_key=self._client.api_key, base_url=str(self._client.base_url),
                    **client_kwargs(self.retry_policy),
                )
                pooled = aclient is not None
            if aclient is None:
                aclient = AsyncOpenAI(
                    api_key=self._client.api_key, base_url=str(self._client.base_url),
                    **client_kwargs(self.retry_policy),
                )
            if gate is not None:
                estimated = rough_tokens(messages, tools, output_limit if output_limit is not None
                                         else gate.limits.default_output_tokens)
                permit = await gate.acquire_async(estimated, deadline=deadline)
                control = get_execution_control()
                if control is not None:
                    control.check()
                permit.mark_dispatched()
            stream = await aclient.chat.completions.create(**kwargs)
            tool_call_buf: Dict[int, Dict[str, Any]] = {}
            finish_reason = None
            async for chunk in stream:
                usage = getattr(chunk, "usage", None)
                prompt = getattr(usage, "prompt_tokens", None)
                completion = getattr(usage, "completion_tokens", None)
                if all(isinstance(n, int) and not isinstance(n, bool) and n >= 0
                       for n in (prompt, completion)) and prompt + completion > 0:
                    final_usage = Usage(prompt, completion)
                    yield {"type": "usage", "data": {
                        "prompt_tokens": prompt, "completion_tokens": completion,
                        "estimated": False,
                    }}
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                if choice.finish_reason is not None:
                    finish_reason = choice.finish_reason
                delta = choice.delta
                if delta is not None:
                    if not first_token and (delta.content or delta.tool_calls):
                        first_token = True
                        _record_stream_time("agent_llm_stream_first_token_seconds", started)
                    if delta.content:
                        yield {"type": "text", "data": delta.content}
                    for tc in delta.tool_calls or []:
                        entry = tool_call_buf.setdefault(
                            tc.index, {"id": "", "name": "", "arguments": ""}
                        )
                        if tc.id:
                            entry["id"] = tc.id
                        if tc.function:
                            entry["name"] += tc.function.name or ""
                            entry["arguments"] += tc.function.arguments or ""
                if choice.finish_reason == "tool_calls":
                    for index in sorted(tool_call_buf):
                        entry = tool_call_buf[index]
                        yield {"type": "tool_call", "data": {
                            "id": entry["id"], "name": entry["name"],
                            "arguments": parse_tool_arguments(entry["arguments"]),
                        }}
                    tool_call_buf.clear()
            # Keep terminal metadata after usage. A truncated or unclosed tool
            # call must not disappear and leave a preamble looking like an answer.
            if finish_reason is None or (tool_call_buf and finish_reason in ("stop", "tool_calls")):
                finish_reason = "incomplete"
            outcome = "ok"
            yield {"type": "finish", "data": {"reason": finish_reason}}
            permit_outcome = PermitOutcome.SUCCESS
        except (asyncio.CancelledError, ControlSignal, GeneratorExit):
            if outcome != "ok":
                outcome = "cancelled"
            raise
        except Exception as exc:
            if permit is not None:
                permit_outcome = _stream_outcome(exc)
                if is_retryable(exc):
                    retry_after = retry_after_of(exc)
                    failure = TransientLLMError(f"LLM stream failed: {exc}")
                    failure.dispatched = permit.dispatched
                    failure.usage = final_usage
                    raise failure from exc
            raise
        finally:
            try:
                try:
                    if stream is not None:
                        await stream.close()
                finally:
                    if aclient is not None and not pooled:
                        await aclient.close()
            except (asyncio.CancelledError, ControlSignal):
                outcome = "cancelled"
                permit_outcome = PermitOutcome.CANCELLED
                raise
            except Exception as exc:
                outcome = "error"
                if permit is not None:
                    permit_outcome = _stream_outcome(exc)
                    if is_retryable(exc):
                        retry_after = retry_after_of(exc)
                        failure = TransientLLMError(f"LLM stream failed: {exc}")
                        failure.dispatched = permit.dispatched
                        failure.usage = final_usage
                        raise failure from exc
                raise
            finally:
                if permit is not None:
                    permit.complete(permit_outcome, usage_tokens=final_usage.total_tokens if final_usage else None)
                    if retry_after is not None:
                        gate.note_retry_after(retry_after)
                if final_usage is not None:
                    _record_tokens(final_usage)
                _record_stream_time("agent_llm_stream_seconds", started, outcome=outcome)

    def embed(self, text: str) -> List[float]:
        resp = call_with_retry(
            lambda timeout: self._client.embeddings.create(
                model=self.embed_model, input=text, timeout=timeout
            ),
            policy=self.retry_policy,
            operation="embed",
        )
        return list(resp.data[0].embedding)


# ---------------------------------------------------------------------------
# DeepSeek implementation
# ---------------------------------------------------------------------------
class DeepSeekLLM(OpenAILLM):
    """DeepSeek API client — OpenAI-compatible, preset for DeepSeek models.

    DeepSeek's API is fully compatible with the OpenAI chat-completions protocol,
    so this is a thin preset over :class:`OpenAILLM`.  Set ``DEEPSEEK_API_KEY``
    (or ``OPENAI_API_KEY``) in your environment. An explicit ``model`` wins
    over ``DEEPSEEK_MODEL``; an unset or blank value defaults to ``deepseek-chat``.

    .. code-block:: python

        from agent import DeepSeekLLM, ReActAgent

        llm = DeepSeekLLM()                 # defaults to deepseek-chat (V3)
        llm = DeepSeekLLM(model="deepseek-reasoner")  # DeepSeek-R1
        agent = ReActAgent(llm=llm, tools=registry)

    Caveats
    -------
    - DeepSeek does **not** offer an embeddings API.  ``embed()`` falls back to
      the deterministic hash-based embedding used by :class:`MockLLM`, so
      :class:`~agent.memory.LongTermMemory` works without external services.
      Swap in a real embedding provider for production.
    - DeepSeek-R1 (``deepseek-reasoner``) returns ``reasoning_content`` before
      the final answer; this client merges it into ``content`` so the agent sees
      the full chain-of-thought.
    """

    MODELS = {
        "chat": "deepseek-chat",           # DeepSeek-V3 (fast, general-purpose)
        "reasoner": "deepseek-reasoner",   # DeepSeek-R1 (reasoning / CoT)
    }

    def __init__(
        self,
        model: str | None = None,
        temperature: float = 0.0,
        retry_policy: Optional[RetryPolicy] = None,
        max_output_tokens: Optional[int] = None,
        client_pool: Optional[LLMClientPool] = None,
        gate: Optional[ProviderGate] = None,
    ) -> None:
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "The 'openai' package is required for DeepSeekLLM."
            ) from exc

        api_key = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Set DEEPSEEK_API_KEY (or OPENAI_API_KEY) environment variable."
            )

        self.retry_policy = retry_policy or RetryPolicy()
        self._gate = gate
        self._make_client(
            api_key=api_key,
            base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            pool=client_pool or get_default_client_pool(),
        )
        self.model = (
            model or os.environ.get("DEEPSEEK_MODEL", "").strip() or self.MODELS["chat"]
        )
        self.temperature = temperature
        self.embed_model = ""  # not used — embed() is overridden below
        self.max_output_tokens = (
            _positive_output_limit(max_output_tokens) if max_output_tokens is not None else None
        )

    def estimate_input_tokens(
        self, messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> int:
        """Use pinned V4 framing where known; preserve older models' estimator.

        This provider currently exposes no thinking-mode switch. V4's API
        default is thinking enabled, so counting uses that template without
        changing the request's model or behavior.
        ``input_token_estimator.estimate(...).as_dict()`` exposes method, margin,
        asset fingerprints, and optional-dependency fallback for audit callers.
        """
        from .token_estimation import DeepSeekV4TokenEstimator, is_deepseek_v4_model
        if not is_deepseek_v4_model(self.model):
            from .token_budget import estimate_input_tokens
            return estimate_input_tokens(messages, tools)
        estimator = getattr(self, "input_token_estimator", None)
        if estimator is None:
            estimator = DeepSeekV4TokenEstimator()
            self.input_token_estimator = estimator
        return estimator.estimate(messages, tools=tools, thinking_mode="thinking").tokens

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> LLMResponse:
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        output_limit = _request_output_limit(self)
        if output_limit is not None:
            kwargs["max_tokens"] = output_limit
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        resp = call_with_retry(
            lambda timeout: self._client.chat.completions.create(
                **kwargs, timeout=timeout
            ),
            policy=self.retry_policy,
            operation="chat",
            **_gate_options(self, messages, tools, output_limit),
        )
        choice = resp.choices[0].message

        # DeepSeek-R1 emits reasoning_content before the final answer.
        # Merge it so the agent retains the chain-of-thought in context.
        reasoning = getattr(choice, "reasoning_content", None)
        content = choice.content or ""
        if reasoning:
            content = f"[reasoning]\n{reasoning}\n[/reasoning]\n\n{content}"

        tool_calls: List[ToolCall] = []
        for tc in choice.tool_calls or []:
            tool_calls.append(
                ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=parse_tool_arguments(tc.function.arguments),
                )
            )

        usage = Usage(
            prompt_tokens=getattr(resp.usage, "prompt_tokens", 0),
            completion_tokens=getattr(resp.usage, "completion_tokens", 0),
        )
        _record_tokens(usage)
        return LLMResponse(
            content=content, tool_calls=tool_calls, usage=usage,
            finish_reason=getattr(resp.choices[0], "finish_reason", None),
        )

    async def astream(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        async with aclosing(super().astream(messages, tools=tools)) as stream:
            async for event in stream:
                yield event

    def embed(self, text: str) -> List[float]:
        """Fallback to deterministic hash-based embedding.

        DeepSeek does not provide an embeddings API.  This uses the same
        lightweight deterministic method as :class:`MockLLM` so that
        :class:`~agent.memory.LongTermMemory` stays functional.  Swap in
        an OpenAI / Voyage / Cohere embedding call for production use.
        """
        return MockLLM().embed(text)


# ---------------------------------------------------------------------------
# Bailian (Alibaba Bailian / DashScope) implementation
# ---------------------------------------------------------------------------
class BailianLLM(OpenAILLM):
    """Alibaba Bailian API client — OpenAI-compatible, preset for Bailian models.

    Bailian's API is fully compatible with the OpenAI chat-completions protocol,
    so this is a thin preset over :class:`OpenAILLM`.  Set ``BAILIAN_API_KEY``
    (or ``OPENAI_API_KEY``) in your environment. An explicit ``model`` wins
    over ``BAILIAN_MODEL``; an unset or blank value defaults to ``qwen-plus``.

    .. code-block:: python

        from agent import BailianLLM, ReActAgent

        llm = BailianLLM()                 # defaults to qwen-plus
        llm = BailianLLM(model="qwen-max") # use a different model
        agent = ReActAgent(llm=llm, tools=registry)

    Embeddings
    ----------
    Bailian provides an embeddings API via ``text-embedding-v3`` (1024-dim).
    The ``embed()`` method calls the real API — no fallback needed.

    Env vars
    --------
    - ``BAILIAN_API_KEY``: Your Bailian API key (sk-...). Falls back to
      ``OPENAI_API_KEY``.
    - ``BAILIAN_BASE_URL``: Override the default base URL. Defaults to
      ``https://dashscope.aliyuncs.com/compatible-mode/v1``.
    - ``BAILIAN_EMBED_MODEL``: Override the embedding model. Defaults to
      ``text-embedding-v3``.
    """

    MODELS = {
        "chat": "qwen-plus",
        "embed": "text-embedding-v3",
    }

    def __init__(
        self,
        model: str | None = None,
        temperature: float = 0.0,
        embed_model: str | None = None,
        retry_policy: Optional[RetryPolicy] = None,
        max_output_tokens: Optional[int] = None,
        client_pool: Optional[LLMClientPool] = None,
        gate: Optional[ProviderGate] = None,
    ) -> None:
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "The 'openai' package is required for BailianLLM."
            ) from exc

        api_key = os.environ.get("BAILIAN_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Set BAILIAN_API_KEY (or OPENAI_API_KEY) environment variable."
            )

        base_url = os.environ.get(
            "BAILIAN_BASE_URL",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        self.retry_policy = retry_policy or RetryPolicy()
        self._gate = gate
        self._make_client(
            api_key=api_key, base_url=base_url, pool=client_pool or get_default_client_pool(),
        )
        self.model = (
            model or os.environ.get("BAILIAN_MODEL", "").strip() or self.MODELS["chat"]
        )
        self.temperature = temperature
        self.embed_model = (
            embed_model
            or os.environ.get("BAILIAN_EMBED_MODEL")
            or self.MODELS["embed"]
        )
        self.max_output_tokens = (
            _positive_output_limit(max_output_tokens) if max_output_tokens is not None else None
        )
