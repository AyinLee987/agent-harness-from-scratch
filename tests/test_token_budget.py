"""Reservations protect concurrent requests before either one reports usage."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from agent.llm import LLMResponse, Usage
from agent.token_budget import (
    BudgetExceeded, TokenBudget, active_budgets, budget_scope, budgeted_chat,
    capture_budget_context, estimate_input_tokens, reserve_model_call,
    use_budget_context,
)


class _ExactLLM:
    def __init__(self, prompt=180, completion=100):
        self.prompt = prompt
        self.completion = completion
        self.max_output_tokens = completion
        self.calls = 0
        self.requested_limits = []

    def estimate_input_tokens(self, messages, tools=None):
        return self.prompt

    def chat_with_budget(self, messages, tools=None, *, max_output_tokens):
        self.requested_limits.append(max_output_tokens)
        return self.chat(messages, tools)

    def chat(self, messages, tools=None):
        self.calls += 1
        return LLMResponse(content="done", usage=Usage(self.prompt, self.completion))


def test_second_request_reserves_input_and_completion_before_being_sent():
    budget = TokenBudget(1000)
    first = _ExactLLM(650, 100)
    second = _ExactLLM(180, 100)
    with budget_scope(budget):
        budgeted_chat(first, [])
        with pytest.raises(BudgetExceeded, match="180 input.*100 output"):
            budgeted_chat(second, [])
    assert second.calls == 0
    assert budget.total_tokens == 750
    assert budget.snapshot()["reserved_tokens"] == 0


def test_implicit_provider_cap_shrinks_to_remaining_context_allowance_and_settles_actual_usage():
    budget = TokenBudget(6000, initial_tokens=4443)
    llm = _ExactLLM(prompt=757, completion=150)
    llm.max_output_tokens = 1024
    with budget_scope(budget):
        response = budgeted_chat(llm, [])
    assert llm.requested_limits == [800]
    assert llm.max_output_tokens == 1024
    assert response.usage.total_tokens == 907
    assert budget.total_tokens == 5350
    assert budget.remaining_tokens == 650
    assert budget.snapshot()["pending_requests"] == 0


def test_adaptive_cap_refuses_request_when_minimum_useful_output_does_not_fit():
    budget = TokenBudget(6000, initial_tokens=5000)
    llm = _ExactLLM(prompt=757, completion=150)
    llm.max_output_tokens = 1024
    with budget_scope(budget):
        with pytest.raises(BudgetExceeded):
            budgeted_chat(llm, [])
    assert llm.calls == 0
    assert budget.total_tokens == 5000
    assert budget.snapshot()["reserved_tokens"] == 0


def test_explicit_output_reservation_is_not_reduced_to_make_request_fit():
    budget = TokenBudget(6000, initial_tokens=4443)
    llm = _ExactLLM(prompt=757, completion=150)
    llm.max_output_tokens = 1024
    with budget_scope(budget):
        with pytest.raises(BudgetExceeded):
            budgeted_chat(llm, [], output_reserve_tokens=1024)
    with pytest.raises(BudgetExceeded):
        budget.reserve(757, 1024)
    assert llm.calls == 0
    assert budget.remaining_tokens == 1557


def test_adaptation_uses_tightest_ledger_and_releases_unused_output_in_every_ledger():
    root = TokenBudget(6000, initial_tokens=4443)
    turn = TokenBudget(1400)
    llm = _ExactLLM(prompt=757, completion=150)
    llm.max_output_tokens = 1024
    with budget_scope(root), budget_scope(turn):
        budgeted_chat(llm, [])
    assert llm.requested_limits == [643]
    assert root.total_tokens == 5350
    assert turn.total_tokens == 907
    assert root.snapshot()["reserved_tokens"] == turn.snapshot()["reserved_tokens"] == 0


def test_adaptive_failure_leaves_no_reservation_in_any_ledger():
    root = TokenBudget(6000, initial_tokens=4443)
    turn = TokenBudget(1000)
    llm = _ExactLLM(prompt=757, completion=150)
    llm.max_output_tokens = 1024
    with budget_scope(root), budget_scope(turn):
        with pytest.raises(BudgetExceeded):
            budgeted_chat(llm, [])
    assert root.remaining_tokens == 1557
    assert turn.remaining_tokens == 1000
    assert llm.calls == 0


def test_adaptation_cannot_assume_stream_limit_also_bounds_synchronous_chat():
    class StreamOnlyLLM(_ExactLLM):
        chat_with_budget = None

        async def astream_with_budget(self, messages, tools=None, *, max_output_tokens):
            yield {"type": "text", "data": "done"}

    budget = TokenBudget(6000, initial_tokens=4443)
    llm = StreamOnlyLLM(prompt=757, completion=150)
    llm.max_output_tokens = 1024
    with budget_scope(budget):
        with pytest.raises(BudgetExceeded):
            budgeted_chat(llm, [])
        pending = reserve_model_call(llm, [])
        assert pending.output_tokens == 800
        pending.release()
    assert llm.calls == 0


def test_unbounded_legacy_provider_keeps_strict_output_reservation():
    class LegacyLLM(_ExactLLM):
        chat_with_budget = None

    budget = TokenBudget(6000, initial_tokens=4443)
    llm = LegacyLLM(prompt=757, completion=150)
    llm.max_output_tokens = 1024
    with budget_scope(budget):
        with pytest.raises(BudgetExceeded):
            budgeted_chat(llm, [])
    assert llm.calls == 0


def test_fixed_response_can_disable_adaptation_despite_validating_bounded_calls():
    class FixedResponseLLM(_ExactLLM):
        supports_output_shrink = False

    budget = TokenBudget(6000, initial_tokens=4443)
    llm = FixedResponseLLM(prompt=757, completion=1024)
    with budget_scope(budget):
        with pytest.raises(BudgetExceeded):
            budgeted_chat(llm, [])
    assert llm.calls == 0
    assert llm.requested_limits == []
    assert budget.total_tokens == 4443
    assert budget.snapshot()["unknown_requests"] == 0
    assert budget.snapshot()["reserved_tokens"] == 0


def test_atomic_parallel_reservation_does_not_let_both_workers_spend_same_tokens():
    budget = TokenBudget(1000)
    entered = threading.Event()
    release = threading.Event()

    class BlockingLLM(_ExactLLM):
        def chat(self, messages, tools=None):
            entered.set()
            assert release.wait(2)
            return super().chat(messages, tools)

    first = BlockingLLM(600, 100)
    second = _ExactLLM(600, 100)

    def invoke(llm):
        with budget_scope(budget):
            return budgeted_chat(llm, [])

    with ThreadPoolExecutor(max_workers=2) as pool:
        running = pool.submit(invoke, first)
        assert entered.wait(2)
        blocked = pool.submit(invoke, second)
        try:
            with pytest.raises(BudgetExceeded):
                blocked.result(timeout=2)
            assert budget.snapshot()["reserved_tokens"] == 700
            assert second.calls == 0
        finally:
            release.set()
        assert running.result(timeout=2).content == "done"
    assert budget.total_tokens == 700
    assert budget.remaining_tokens == 300


def test_parallel_adaptive_requests_choose_caps_under_the_same_ledger_lock():
    budget = TokenBudget(3000)
    release = threading.Event()

    class BlockingLLM(_ExactLLM):
        def __init__(self):
            super().__init__(prompt=757, completion=150)
            self.max_output_tokens = 1024
            self.entered = threading.Event()

        def chat(self, messages, tools=None):
            self.entered.set()
            assert release.wait(2)
            return super().chat(messages, tools)

    first, second = BlockingLLM(), BlockingLLM()

    def invoke(llm):
        with budget_scope(budget):
            return budgeted_chat(llm, [])

    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(invoke, first)
        assert first.entered.wait(2)
        b = pool.submit(invoke, second)
        try:
            assert second.entered.wait(2)
            assert first.requested_limits == [1024]
            assert second.requested_limits == [462]
            assert budget.snapshot()["reserved_tokens"] == 3000
            assert budget.remaining_tokens == 0
        finally:
            release.set()
        assert a.result(timeout=2).usage.total_tokens == 907
        assert b.result(timeout=2).usage.total_tokens == 907
    assert budget.total_tokens == 1814
    assert budget.snapshot()["reserved_tokens"] == 0


def test_nested_scopes_roll_back_all_reservations_if_one_budget_refuses():
    turn = TokenBudget(1000)
    session = TokenBudget(100)
    llm = _ExactLLM(180, 100)
    with budget_scope(turn), budget_scope(session):
        with pytest.raises(BudgetExceeded):
            budgeted_chat(llm, [])
    assert llm.calls == 0
    assert turn.remaining_tokens == 1000
    assert session.remaining_tokens == 100


def test_same_ledger_and_nested_adapters_are_only_charged_once():
    budget = TokenBudget(1000)
    inner = _ExactLLM(180, 100)

    class Wrapper(_ExactLLM):
        def chat(self, messages, tools=None):
            return budgeted_chat(inner, messages, tools)

    with budget_scope(budget), budget_scope(budget):
        assert active_budgets() == (budget,)
        budgeted_chat(Wrapper(), [])
    assert budget.total_tokens == 280
    assert inner.calls == 1
    assert active_budgets() == ()


def test_session_scope_counts_distinct_turns_and_summary_model_calls():
    session = TokenBudget(1000)
    first_turn = TokenBudget(800)
    second_turn = TokenBudget(800)
    llm = _ExactLLM(180, 100)
    with budget_scope(session):
        with budget_scope(first_turn):
            budgeted_chat(llm, [])
            budgeted_chat(llm, [{"role": "user", "content": "summarize"}])
        with budget_scope(second_turn):
            budgeted_chat(llm, [])
            with pytest.raises(BudgetExceeded):
                budgeted_chat(llm, [])
    assert (session.total_tokens, first_turn.total_tokens, second_turn.total_tokens) == (840, 560, 280)


def test_usage_above_reservation_but_below_root_limit_is_not_a_false_overage():
    budget = TokenBudget(1000)
    reservation = budget.reserve(100, 100)
    budget.settle(reservation, Usage(300, 100))
    assert budget.total_tokens == 400
    assert budget.snapshot()["reservation_overruns"] == 1
    assert not budget.snapshot()["over_budget"]
    next_reservation = budget.reserve(100, 100)
    budget.release(next_reservation)


def test_actual_provider_overage_is_recorded_before_stopping_future_requests():
    class UnderestimatedLLM(_ExactLLM):
        def estimate_input_tokens(self, messages, tools=None):
            return 100

    budget = TokenBudget(1000)
    llm = UnderestimatedLLM(950, 100)
    with budget_scope(budget):
        with pytest.raises(BudgetExceeded) as failure:
            budgeted_chat(llm, [])
        assert failure.value.response.usage.total_tokens == 1050
        with pytest.raises(BudgetExceeded):
            budgeted_chat(llm, [])
    assert llm.calls == 1
    assert budget.snapshot()["spent_tokens"] == 1050
    assert budget.snapshot()["over_budget"]


def test_provider_failure_retains_allowance_and_unknown_usage_cannot_be_released():
    budget = TokenBudget(1000)

    class FailedLLM(_ExactLLM):
        def chat(self, messages, tools=None):
            raise TimeoutError("response may have been billed")

    with budget_scope(budget):
        with pytest.raises(TimeoutError):
            budgeted_chat(FailedLLM(), [])
        with pytest.raises(BudgetExceeded, match="unknown usage"):
            budgeted_chat(_ExactLLM(), [])
    assert budget.total_tokens == 280
    assert budget.snapshot()["unknown_requests"] == 1
    assert not budget.snapshot()["usage_complete"]

    other = TokenBudget(1000)
    reservation = other.reserve(100, 100)
    other.mark_unknown(reservation)
    with pytest.raises(ValueError, match="reconciled"):
        other.release(reservation)
    other.settle(reservation, Usage(150, 100))
    assert other.total_tokens == 250
    assert other.snapshot()["usage_complete"]


def test_failed_generation_with_known_usage_is_settled_without_unknown_charge():
    failure = RuntimeError("generation stopped at length limit")
    failure.usage = Usage(100, 30)

    class FailedLLM(_ExactLLM):
        def chat(self, messages, tools=None):
            raise failure

    budget = TokenBudget(1000)
    with budget_scope(budget):
        with pytest.raises(RuntimeError) as caught:
            budgeted_chat(FailedLLM(100, 100), [])
    assert caught.value is failure
    assert budget.total_tokens == 130
    assert budget.snapshot()["spent_tokens"] == 130
    assert budget.snapshot()["unknown_requests"] == 0
    assert budget.snapshot()["reserved_tokens"] == 0
    assert budget.snapshot()["usage_complete"]


def test_known_length_usage_that_exceeds_root_budget_is_kept_in_every_ledger_and_error():
    failure = RuntimeError("generation stopped at length limit")
    failure.usage = Usage(892, 333)

    class FailedLLM(_ExactLLM):
        def chat(self, messages, tools=None):
            raise failure

    root = TokenBudget(6000, initial_tokens=4837)
    turn = TokenBudget(3000)
    with budget_scope(root), budget_scope(turn):
        with pytest.raises(BudgetExceeded) as caught:
            budgeted_chat(FailedLLM(830, 333), [])
    assert caught.value.usage.total_tokens == 1225
    assert caught.value.__cause__ is failure
    assert root.total_tokens == 6062
    assert root.snapshot()["over_budget"]
    assert turn.total_tokens == 1225
    assert root.snapshot()["unknown_requests"] == turn.snapshot()["unknown_requests"] == 0
    assert root.snapshot()["reserved_tokens"] == turn.snapshot()["reserved_tokens"] == 0


def test_successful_response_budget_overage_error_also_carries_known_usage():
    class UnderestimatedLLM(_ExactLLM):
        def estimate_input_tokens(self, messages, tools=None):
            return 100

    with budget_scope(TokenBudget(1000)):
        with pytest.raises(BudgetExceeded) as caught:
            budgeted_chat(UnderestimatedLLM(950, 100), [])
    assert caught.value.usage.total_tokens == 1050
    assert caught.value.response.usage is caught.value.usage


def test_successful_response_without_usage_gets_estimated_accounting_not_zero():
    class NoUsageLLM(_ExactLLM):
        def chat(self, messages, tools=None):
            return LLMResponse(content="This completed response has no provider usage.")

    budget = TokenBudget(1000)
    with budget_scope(budget):
        response = budgeted_chat(NoUsageLLM(), [])
    assert response.usage.estimated
    assert response.usage.prompt_tokens == 180
    assert response.usage.completion_tokens > 0
    assert budget.snapshot()["estimated_tokens"] == response.usage.total_tokens
    assert budget.snapshot()["unknown_requests"] == 0


def test_stream_reservation_can_settle_actual_usage_without_double_accounting():
    budget = TokenBudget(1000)
    llm = _ExactLLM()
    with budget_scope(budget):
        pending = reserve_model_call(llm, [])
        assert pending.output_tokens == 100
        assert pending.active
        with pending.scope():
            response = budgeted_chat(llm, [])
        assert budget.total_tokens == 0
        assert budget.snapshot()["reserved_tokens"] == 280
        pending.settle(response.usage)
        pending.mark_unknown()
        with pytest.raises(ValueError, match="already"):
            pending.settle(response.usage)
    assert budget.total_tokens == 280
    assert budget.snapshot()["unknown_requests"] == 0


def test_stream_reservation_cannot_dispatch_twice_or_refund_a_started_request():
    budget = TokenBudget(1000)
    with budget_scope(budget):
        pending = reserve_model_call(_ExactLLM(), [])
        with pending.scope():
            pass
        with pytest.raises(ValueError, match="one request"):
            with pending.scope():
                pass
        with pytest.raises(ValueError, match="dispatched"):
            pending.release()
        pending.mark_unknown()
    assert budget.snapshot()["uncertain_tokens"] == 280


@pytest.mark.parametrize("earlier_dispatch", [False, True])
def test_gate_rejection_refunds_only_when_no_retry_attempt_dispatched(earlier_dispatch):
    from agent.metrics import MetricsRegistry
    from agent.provider_gate import PermitOutcome, ProviderGate, ProviderLimits, ProviderUnavailable
    from agent.retry import RetryPolicy, call_with_retry
    gate = ProviderGate("react", ProviderLimits(breaker_failures=1), registry=MetricsRegistry())
    if not earlier_dispatch:
        permit = gate.acquire(1)
        permit.mark_dispatched()
        permit.complete(PermitOutcome.PROVIDER_FAILURE)

    class FailedLLM(_ExactLLM):
        def chat(self, messages, tools=None):
            def fail(timeout):
                class ProviderFailure(Exception):
                    status_code = 503
                raise ProviderFailure()
            return call_with_retry(fail, operation="chat", gate=gate,
                                   policy=RetryPolicy(initial_backoff=0, jitter=0))

    budget = TokenBudget(1000)
    with budget_scope(budget), pytest.raises(ProviderUnavailable) as caught:
        budgeted_chat(FailedLLM(), [])
    assert caught.value.dispatched is earlier_dispatch
    assert budget.snapshot()["pending_requests"] == 0
    assert budget.snapshot()["unknown_requests"] == int(earlier_dispatch)
    assert budget.total_tokens == (280 if earlier_dispatch else 0)


def test_stream_iteration_scope_restores_consumer_budget_between_chunks():
    budget = TokenBudget(1000)
    llm = _ExactLLM()
    with budget_scope(budget):
        pending = reserve_model_call(llm, [])
        for _ in range(2):
            with pending.iteration_scope():
                nested = reserve_model_call(llm, [])
                assert not nested.active
            consumer = reserve_model_call(llm, [])
            assert consumer.active
            consumer.release()
        pending.settle(Usage(180, 100))
        with pytest.raises(ValueError, match="already"):
            with pending.iteration_scope():
                pass
    assert budget.total_tokens == 280


def test_captured_budget_context_restores_thread_after_exception():
    budget = TokenBudget(1000)
    with budget_scope(budget):
        captured = capture_budget_context()
    with ThreadPoolExecutor(max_workers=1) as pool:
        def run():
            with use_budget_context(captured):
                assert active_budgets() == (budget,)
                raise RuntimeError("done")
        with pytest.raises(RuntimeError):
            pool.submit(run).result()
        assert pool.submit(active_budgets).result() == ()


def test_prompt_estimate_includes_tool_schemas_and_message_framing():
    messages = [{"role": "user", "content": "hi"}]
    assert estimate_input_tokens(messages) > 1
    assert estimate_input_tokens(messages, [{"description": "x" * 4000}]) > 1000


def test_reservation_cannot_be_settled_twice_or_by_a_different_ledger():
    first = TokenBudget(1000)
    second = TokenBudget(1000)
    reservation = first.reserve(100, 100)
    with pytest.raises(ValueError, match="foreign"):
        second.settle(reservation, Usage(100, 10))
    first.settle(reservation, Usage(100, 10))
    with pytest.raises(ValueError, match="already"):
        first.settle(reservation, Usage(100, 10))
    assert first.total_tokens == 110
    assert second.total_tokens == 0


def test_checkpoint_initial_usage_is_charged_once_and_may_already_exhaust_limit():
    budget = TokenBudget(1000, initial_tokens=750)
    with budget_scope(budget):
        with pytest.raises(BudgetExceeded):
            budgeted_chat(_ExactLLM(180, 100), [])
    assert budget.total_tokens == 750
    exhausted = TokenBudget(1000, initial_tokens=1050)
    assert exhausted.snapshot()["over_budget"]
    with pytest.raises(BudgetExceeded):
        exhausted.reserve(0, 1)


def test_checkpoint_restores_pending_usage_as_unresolved_instead_of_refunding_it():
    budget = TokenBudget(1000, initial_tokens=100)
    budget.reserve(100, 100)
    assert not budget.snapshot()["usage_complete"]
    restored = TokenBudget.from_snapshot(budget.snapshot())
    assert restored.total_tokens == 300
    assert restored.snapshot()["spent_tokens"] == 100
    assert restored.snapshot()["uncertain_tokens"] == 200
    assert restored.snapshot()["reserved_tokens"] == 0
    with pytest.raises(BudgetExceeded, match="unknown usage"):
        restored.reserve(0, 1)


def test_checkpoint_preserves_settled_estimates_without_double_counting():
    budget = TokenBudget(1000)
    reservation = budget.reserve(100, 100)
    budget.settle(reservation, Usage(100, 50, estimated=True))
    restored = TokenBudget.from_snapshot(budget.snapshot())
    assert restored.total_tokens == 150
    assert restored.snapshot()["estimated_tokens"] == 150
    assert restored.remaining_tokens == 850
    assert restored.snapshot()["usage_complete"]


@pytest.mark.parametrize("limit", [0, -1, 1.5, True, None])
def test_invalid_budget_is_rejected_at_setup(limit):
    with pytest.raises(ValueError):
        TokenBudget(limit)
