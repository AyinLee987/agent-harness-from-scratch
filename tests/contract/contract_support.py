"""Helpers shared by the store contract suites (fixtures live in conftest.py)."""

from __future__ import annotations

import threading
from typing import Any, Callable, List

import pytest


def known_divergence(request, opener: Any, backend: str, reason: str) -> None:
    """Record a backend that currently breaks the contract.

    Strict, so the test fails once the backend is fixed and the marker has to
    be removed deliberately rather than lingering.
    """

    if opener.backend == backend:
        request.node.add_marker(pytest.mark.xfail(strict=True, reason=reason))


def race(workers: int, action: Callable[[int], Any]) -> List[Any]:
    """Run ``action(i)`` on ``workers`` threads released at the same instant.

    Returns each worker's result, or the exception it raised, in worker order.
    """

    barrier = threading.Barrier(workers)
    results: List[Any] = [None] * workers

    def run(index: int) -> None:
        barrier.wait()
        try:
            results[index] = action(index)
        except BaseException as exc:  # returned, not swallowed: tests assert on it
            results[index] = exc

    threads = [threading.Thread(target=run, args=(i,)) for i in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert not any(thread.is_alive() for thread in threads), "a racing worker never finished"
    return results
