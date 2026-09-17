"""Distinguish reviewable limit outcomes from successful answers and live runs."""

from __future__ import annotations


def is_limit_stop(reason: str) -> bool:
    return isinstance(reason, str) and (
        reason in {"budget", "max_steps", "max_tokens", "llm_output_truncated"}
        or reason.startswith("budget:")
    )


def limit_feedback_message(reason: str) -> str:
    """Use a status record, never a thought or partial tool result, as evidence."""
    if not is_limit_stop(reason):
        raise ValueError("Only limit stops can produce a limit feedback message.")
    heading = "Model output limit reached" if reason == "llm_output_truncated" else "Run limit reached"
    return (
        f"{heading}. The run stopped without a completed answer.\n"
        f"Stop reason: {reason}\n"
        "This is a recorded execution outcome, not a successful model answer."
    )
