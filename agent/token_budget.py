"""Reserve one shared token allowance before concurrent model calls begin.

The ledger is explicit run state; context variables only carry references to
it through synchronous calls and copied worker contexts. Input counts remain
estimates unless a provider supplies its tokenizer. Providers that implement
``chat_with_budget`` also receive the reserved completion ceiling; legacy
clients remain supported, but their completion limit cannot be enforced here.
"""

from __future__ import annotations

import json
import math
import threading
import uuid
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, TYPE_CHECKING

from .errors import ControlSignal
from .execution_control import check_execution_control

if TYPE_CHECKING:
    from .llm import LLMResponse, Usage


class BudgetExceeded(Exception):
    """A model request cannot fit, or measured usage exceeded its allowance."""

    def __init__(
        self, message: str, *, response: Optional["LLMResponse"] = None,
        usage: Optional["Usage"] = None,
    ) -> None:
        super().__init__(message)
        self.response = response
        self.usage = usage if usage is not None else getattr(response, "usage", None)


@dataclass(frozen=True)
class Reservation:
    reservation_id: str
    prompt_tokens: int
    output_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.output_tokens


class TokenBudget:
    """Thread-safe accounting that can be reused across turns and agents.

    An exception after dispatch has unknown billing status. Its allowance
    stays charged and further calls stop until the caller reconciles that
    request with ``settle``. Releasing it as a zero-token call is unsafe.
    """

    def __init__(
        self, max_total_tokens: int, *, output_reserve_tokens: int = 256,
        initial_tokens: int = 0,
    ) -> None:
        self.max_total_tokens = _count(max_total_tokens, "max_total_tokens", positive=True)
        self.output_reserve_tokens = _count(
            output_reserve_tokens, "output_reserve_tokens", positive=True
        )
        self._lock = threading.RLock()
        self._spent_tokens = _count(initial_tokens, "initial_tokens")
        self._estimated_tokens = 0
        self._reservations: Dict[str, Reservation] = {}
        self._uncertain: Dict[str, Reservation] = {}
        self._reservation_overruns = 0

    @classmethod
    def from_snapshot(cls, snapshot: Dict[str, Any]) -> "TokenBudget":
        """Restore charges, treating all unfinished requests as uncertain.

        A checkpoint cannot prove whether an in-flight request was billed.
        Its pending and uncertain allowances therefore become one unresolved
        charge; restoring the snapshot must never silently refund them.
        """
        budget = cls(
            snapshot["max_total_tokens"],
            output_reserve_tokens=snapshot.get("output_reserve_tokens", 256),
            initial_tokens=snapshot["spent_tokens"],
        )
        budget._estimated_tokens = _count(snapshot.get("estimated_tokens", 0), "estimated_tokens")
        if budget._estimated_tokens > budget._spent_tokens:
            raise ValueError("estimated_tokens cannot exceed spent_tokens.")
        budget._reservation_overruns = _count(
            snapshot.get("reservation_overruns", 0), "reservation_overruns"
        )
        unresolved = _count(snapshot.get("reserved_tokens", 0), "reserved_tokens")
        unresolved += _count(snapshot.get("uncertain_tokens", 0), "uncertain_tokens")
        if unresolved:
            reservation = Reservation(uuid.uuid4().hex[:12], unresolved - 1, 1)
            budget._uncertain[reservation.reservation_id] = reservation
        return budget

    @property
    def total_tokens(self) -> int:
        """Known usage plus conservative charges for uncertain requests."""
        with self._lock:
            return self._spent_tokens + sum(r.total_tokens for r in self._uncertain.values())

    @property
    def remaining_tokens(self) -> int:
        with self._lock:
            return max(0, self.max_total_tokens - self.total_tokens - self._reserved_tokens())

    def reserve(self, prompt_tokens: int, output_tokens: int) -> Reservation:
        prompt_tokens = _count(prompt_tokens, "prompt_tokens")
        output_tokens = _count(output_tokens, "output_tokens", positive=True)
        with self._lock:
            requested = prompt_tokens + output_tokens
            if self._uncertain:
                raise BudgetExceeded("Token budget stopped: an earlier request has unknown usage.")
            if requested > self.remaining_tokens:
                raise BudgetExceeded(
                    f"Token budget cannot reserve {requested} tokens "
                    f"({prompt_tokens} input + {output_tokens} output); "
                    f"{self.remaining_tokens} of {self.max_total_tokens} remain."
                )
            reservation = Reservation(uuid.uuid4().hex[:12], prompt_tokens, output_tokens)
            self._reservations[reservation.reservation_id] = reservation
            return reservation

    def settle(self, reservation: Reservation, usage: Optional["Usage"]) -> None:
        with self._lock:
            stored = self._lookup(reservation)
            amount = _usage_tokens(usage)
            if amount is None:
                self.mark_unknown(reservation)
                raise BudgetExceeded("Token budget stopped: the model returned no usable usage.")
            self._reservations.pop(stored.reservation_id, None)
            self._uncertain.pop(stored.reservation_id, None)
            self._spent_tokens += amount
            if bool(getattr(usage, "estimated", False)):
                self._estimated_tokens += amount
            if amount > stored.total_tokens:
                self._reservation_overruns += 1
            if self._spent_tokens > self.max_total_tokens:
                raise BudgetExceeded(
                    f"Token budget exceeded: measured {self._spent_tokens} "
                    f"> {self.max_total_tokens}; further calls are disabled.",
                    usage=usage,
                )

    def release(self, reservation: Reservation) -> None:
        """Release a reservation only when its request has not been sent."""
        with self._lock:
            stored = self._lookup(reservation)
            if stored.reservation_id in self._uncertain:
                raise ValueError("Unknown usage must be reconciled, not released.")
            del self._reservations[stored.reservation_id]

    def mark_unknown(self, reservation: Reservation) -> None:
        with self._lock:
            stored = self._lookup(reservation)
            self._reservations.pop(stored.reservation_id, None)
            self._uncertain[stored.reservation_id] = stored

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "max_total_tokens": self.max_total_tokens,
                "output_reserve_tokens": self.output_reserve_tokens,
                "spent_tokens": self._spent_tokens,
                "estimated_tokens": self._estimated_tokens,
                "reserved_tokens": self._reserved_tokens(),
                "uncertain_tokens": sum(r.total_tokens for r in self._uncertain.values()),
                "total_tokens": self.total_tokens,
                "remaining_tokens": self.remaining_tokens,
                "pending_requests": len(self._reservations),
                "unknown_requests": len(self._uncertain),
                "reservation_overruns": self._reservation_overruns,
                "over_budget": self._spent_tokens > self.max_total_tokens,
                "usage_complete": not self._uncertain and not self._reservations,
            }

    def _reserved_tokens(self) -> int:
        return sum(r.total_tokens for r in self._reservations.values())

    def _lookup(self, reservation: Reservation) -> Reservation:
        stored = self._reservations.get(reservation.reservation_id)
        if stored is None:
            stored = self._uncertain.get(reservation.reservation_id)
        if stored is not reservation:
            raise ValueError("Reservation is foreign or already settled.")
        return stored


_budgets: ContextVar[Tuple[TokenBudget, ...]] = ContextVar("agent_token_budgets", default=())
_in_model_call: ContextVar[bool] = ContextVar("agent_budgeted_model_call", default=False)


def active_budgets() -> Tuple[TokenBudget, ...]:
    return _budgets.get()


def capture_budget_context() -> Tuple[TokenBudget, ...]:
    """Capture only budgets, without copying a leader's mutable run context."""
    return active_budgets()


@contextmanager
def budget_scope(budget: Optional[TokenBudget]) -> Iterator[Optional[TokenBudget]]:
    current = active_budgets()
    added = current if budget is None or budget in current else current + (budget,)
    token = _budgets.set(added)
    try:
        yield budget
    finally:
        _budgets.reset(token)


@contextmanager
def use_budget_context(budgets: Sequence[TokenBudget]) -> Iterator[None]:
    """Bind an explicit captured root scope in a worker thread."""
    unique = tuple(dict.fromkeys(budgets))
    token = _budgets.set(unique)
    try:
        yield
    finally:
        _budgets.reset(token)


def estimate_input_tokens(messages: List[Dict[str, Any]], tools: Any = None) -> int:
    """Include message framing and tool schemas in the tokenizer-free estimate."""
    payload = json.dumps({"messages": messages, "tools": tools}, ensure_ascii=False, default=str)
    return max(1, math.ceil(len(payload) / 4))


class PendingCall:
    """One atomic allowance, usable by synchronous and streaming clients."""

    def __init__(
        self, reservations: List[Tuple[TokenBudget, Reservation]],
        prompt_tokens: int, output_tokens: int,
    ) -> None:
        self._reservations = reservations
        self.prompt_tokens = prompt_tokens
        self.output_tokens = output_tokens
        self._finished = False
        self._started = False
        self._mode: Optional[str] = None

    @property
    def active(self) -> bool:
        return bool(self._reservations) and not self._finished

    @contextmanager
    def scope(self) -> Iterator[None]:
        self._check_pending()
        if self._started:
            raise ValueError("A model reservation may only dispatch one request.")
        self._started = True
        self._mode = "sync"
        token = _in_model_call.set(True)
        try:
            yield
        finally:
            _in_model_call.reset(token)

    @contextmanager
    def iteration_scope(self) -> Iterator[None]:
        """Bind a streaming request for one anext, never across a UI yield."""
        self._check_pending()
        if self._mode == "sync":
            raise ValueError("A synchronous reservation cannot be reused for streaming.")
        self._started = True
        self._mode = "stream"
        token = _in_model_call.set(True)
        try:
            yield
        finally:
            _in_model_call.reset(token)

    def settle(self, usage: Optional["Usage"]) -> None:
        self._check_pending()
        self._finished = True
        failure: Optional[BudgetExceeded] = None
        for budget, reservation in self._reservations:
            try:
                budget.settle(reservation, usage)
            except BudgetExceeded as exc:
                failure = exc
        if failure is not None:
            raise failure

    def mark_unknown(self) -> None:
        # Safe in a finally block after settle raised on actual overage: the
        # recorded usage must never be replaced with another reservation.
        if self._finished:
            return
        self._finished = True
        for budget, reservation in self._reservations:
            budget.mark_unknown(reservation)

    def release(self, *, dispatched: Optional[bool] = None) -> None:
        """Refund before starting, or after a provider confirms no dispatch."""
        self._check_pending()
        if self._started and dispatched is not False:
            raise ValueError("A dispatched model request cannot be released as unbilled.")
        self._finished = True
        for budget, reservation in self._reservations:
            budget.release(reservation)

    def _check_pending(self) -> None:
        if self._finished:
            raise ValueError("Model call was already settled or released.")


def reserve_model_call(
    llm: Any,
    messages: List[Dict[str, Any]],
    tools: Any = None,
    *,
    estimated_input_tokens: Optional[int] = None,
    output_reserve_tokens: Optional[int] = None,
    allow_output_shrink: bool = True,
) -> PendingCall:
    """Reserve all active ledgers together, or reserve none if one refuses.

    An implicit provider maximum is a ceiling, not a minimum response size.
    A client with a bounded request method may use the remaining allowance,
    while keeping the ledger's minimum useful output reserve. Explicit
    output reservations remain strict. A caller must disable adaptation
    when its execution mode cannot send the resulting provider limit.
    Clients with fixed responses can declare ``supports_output_shrink=False``;
    accepting a cap for validation does not make their output reducible.
    """
    budgets = active_budgets()
    implicit_output = output_reserve_tokens is None
    bounded_output = getattr(llm, "supports_output_shrink", True) is not False and (
        callable(getattr(llm, "chat_with_budget", None))
        or callable(getattr(llm, "astream_with_budget", None))
    )
    if estimated_input_tokens is None:
        estimator = getattr(llm, "estimate_input_tokens", None)
        estimated_input_tokens = (
            estimator(messages, tools=tools) if callable(estimator)
            else estimate_input_tokens(messages, tools)
        )
    if output_reserve_tokens is None:
        output_reserve_tokens = getattr(llm, "max_output_tokens", None)
    if output_reserve_tokens is None:
        output_reserve_tokens = min((b.output_reserve_tokens for b in budgets), default=256)
    prompt_tokens = _count(estimated_input_tokens, "estimated_input_tokens")
    output_tokens = _count(output_reserve_tokens, "output_reserve_tokens", positive=True)
    if _in_model_call.get():
        return PendingCall([], prompt_tokens, output_tokens)

    reservations: List[Tuple[TokenBudget, Reservation]] = []
    with ExitStack() as locks:
        for budget in sorted(budgets, key=id):
            locks.enter_context(budget._lock)
        if budgets and implicit_output and bounded_output and allow_output_shrink:
            minimum_output = min(output_tokens, min(b.output_reserve_tokens for b in budgets))
            available_output = min(b.remaining_tokens for b in budgets) - prompt_tokens
            if available_output >= minimum_output:
                output_tokens = min(output_tokens, available_output)
        try:
            for budget in budgets:
                reservations.append((budget, budget.reserve(prompt_tokens, output_tokens)))
        except BudgetExceeded:
            for budget, reservation in reservations:
                budget.release(reservation)
            raise
    return PendingCall(reservations, prompt_tokens, output_tokens)


def budgeted_chat(
    llm: Any,
    messages: List[Dict[str, Any]],
    tools: Any = None,
    *,
    estimated_input_tokens: Optional[int] = None,
    output_reserve_tokens: Optional[int] = None,
    on_start: Optional[Callable[[], None]] = None,
) -> "LLMResponse":
    """Account a single provider request once, even through nested adapters.

    A wrapper must represent one request, not hide a multi-call agent loop.
    Hidden HTTP retries cannot be individually budgeted at this boundary.
    """
    check_execution_control()
    if _in_model_call.get():
        if on_start is not None:
            on_start()
        return llm.chat(messages, tools=tools)
    if not active_budgets():
        if on_start is not None:
            on_start()
        response = llm.chat(messages, tools=tools)
        _check_response_control(response)
        return response
    pending = reserve_model_call(
        llm, messages, tools, estimated_input_tokens=estimated_input_tokens,
        output_reserve_tokens=output_reserve_tokens,
        allow_output_shrink=callable(getattr(llm, "chat_with_budget", None)),
    )
    try:
        check_execution_control()
        if on_start is not None:
            on_start()
    except BaseException:
        pending.release()
        raise
    try:
        with pending.scope():
            limited_chat = getattr(llm, "chat_with_budget", None)
            if callable(limited_chat):
                response = limited_chat(messages, tools=tools, max_output_tokens=pending.output_tokens)
            else:
                response = llm.chat(messages, tools=tools)
    except BaseException as exc:
        usage = getattr(exc, "usage", None)
        if getattr(exc, "dispatched", True) is False:
            pending.release(dispatched=False)
        elif _usage_tokens(usage) is None:
            pending.mark_unknown()
        else:
            # Generation can fail after a valid usage block was returned.
            # Charge that response even when there is no usable final answer.
            try:
                pending.settle(usage)
            except BudgetExceeded as exhausted:
                raise exhausted from exc
        raise
    if _usage_tokens(getattr(response, "usage", None)) is None:
        # A completed response contains enough material for a conservative
        # estimate; a transport exception does not. Keep those cases distinct.
        from .llm import Usage
        completion = json.dumps({
            "content": getattr(response, "content", None),
            "tool_calls": [
                {"id": c.id, "name": c.name, "arguments": c.arguments}
                for c in getattr(response, "tool_calls", [])
            ],
        }, ensure_ascii=False, default=str)
        response.usage = Usage(
            prompt_tokens=pending.prompt_tokens,
            completion_tokens=max(1, math.ceil(len(completion) / 4)),
            estimated=True,
        )
    try:
        pending.settle(getattr(response, "usage", None))
    except BudgetExceeded as exc:
        exc.response = response
        exc.usage = response.usage
        raise
    _check_response_control(response)
    return response


def _check_response_control(response: "LLMResponse") -> None:
    try:
        check_execution_control()
    except ControlSignal as exc:
        # Callers can record the completed step's usage even though its late
        # answer must not start more work or replace a cancelled task result.
        exc.response = response
        exc.usage = getattr(response, "usage", None)
        raise


def _count(value: Any, name: str, *, positive: bool = False) -> int:
    minimum = 1 if positive else 0
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return value


def _usage_tokens(usage: Optional["Usage"]) -> Optional[int]:
    if usage is None:
        return None
    prompt = getattr(usage, "prompt_tokens", None)
    completion = getattr(usage, "completion_tokens", None)
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in (prompt, completion)):
        return None
    total = prompt + completion
    return total if total > 0 else None
