"""Bound RAG text before external embedding calls and evidence injection."""

from __future__ import annotations


def conservative_tokens(text: str) -> int:
    """Charge one token per UTF-8 byte; no remote tokenizer or download needed.

    This is a conservative proxy for byte-based tokenizers, not a claim about
    arbitrary providers. Callers can inject their model's actual token counter.
    """
    return len(text.encode("utf-8"))


def validate_token_limit(value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError("RAG token limits must be positive integers.")
