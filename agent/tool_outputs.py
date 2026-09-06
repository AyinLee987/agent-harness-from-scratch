"""Keep large observations available without resending them in every prompt."""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, List
import uuid

from .errors import RecoverableToolError
from .state.context import ExecutionContext
from .token_budget import BudgetExceeded


READ_OUTPUT_TOOL = "agent_read_tool_output"
OUTPUT_SCHEMA = {"type": "function", "function": {
    "name": READ_OUTPUT_TOOL,
    "description": "Read a bounded chunk of an oversized tool result retained for this run.",
    "parameters": {"type": "object", "properties": {
        "output_id": {"type": "string"}, "offset": {"type": "integer", "minimum": 0},
        "length": {"type": "integer", "minimum": 1, "maximum": 2048}}, "required": ["output_id"], "additionalProperties": False}}}


def bounded_observation(ctx: ExecutionContext, observation: str, *, max_chars: int) -> str:
    if len(observation) <= max_chars:
        return observation
    outputs = ctx.state.setdefault("__tool_outputs__", {})
    stored_chars = sum(len(row["text"]) for row in outputs.values())
    if stored_chars + len(observation) > 2_000_000:
        return "ERROR: Tool output exceeded the run's retained-output limit; request a smaller page or summary."
    output_id = uuid.uuid4().hex[:12]
    outputs[output_id] = {"text": observation, "original_chars": len(observation)}
    header = (f"[Tool output preview; {len(observation)} characters retained as {output_id}. "
              f"Use {READ_OUTPUT_TOOL} for bounded chunks, or request the source's summary.]\n")
    preview = _collapse_repeated_lines(observation)
    if len(header) + len(preview) <= max_chars:
        return header + preview
    remaining = max(0, max_chars - len(header) - 8)
    half = remaining // 2
    return header + observation[:half] + "\n...\n" + observation[-(remaining - half):] if remaining else header[:max_chars]


def _collapse_repeated_lines(text: str) -> str:
    """Keep every distinct adjacent record, with explicit repetition counts."""
    output: List[str] = []
    previous, count = None, 0
    for line in text.splitlines():
        if line == previous:
            count += 1
            continue
        if previous is not None:
            output.append(previous)
            if count > 1:
                output.append(f"[The preceding line occurred {count} consecutive times.]")
        previous, count = line, 1
    if previous is not None:
        output.append(previous)
        if count > 1:
            output.append(f"[The preceding line occurred {count} consecutive times.]")
    return "\n".join(output)


def fit_tool_context(
    ctx: ExecutionContext, messages: List[Dict[str, Any]], tools: Any, *,
    max_tokens: int, token_counter: Callable[..., int],
) -> List[Dict[str, Any]]:
    """Fit accumulated previews without removing instructions or tool pairs.

    Callers use the same estimator as their context limit. Full observations
    remain in the trajectory/output store. If immutable text and schemas alone
    cannot fit, stop before the model request rather than silently losing them.
    """
    managed = [dict(message) for message in messages]
    while token_counter(managed, tools) > max_tokens:
        candidates = [message for message in managed if message.get("role") == "tool"
                      and not message.get("_protected_context")
                      and len(str(message.get("content") or "")) > 256]
        if not candidates:
            raise BudgetExceeded("Context budget cannot fit preserved instructions, tool pairs and schemas.")
        largest = max(candidates, key=lambda message: len(str(message.get("content") or "")))
        content = str(largest["content"])
        excess = token_counter(managed, tools) - max_tokens
        target_chars = max(256, len(content) - excess * 4 - 32)
        if content.startswith("[Tool output preview;") and 0 < content.find("\n") <= 220:
            header, _, body = content.partition("\n")
            remaining = max(0, target_chars - len(header) - 6)
            half = remaining // 2
            largest["content"] = header + "\n" + body[:half] + "\n...\n" + (body[-(remaining - half):] if remaining else "")
        else:
            largest["content"] = bounded_observation(ctx, content, max_chars=target_chars)
        if len(largest["content"]) >= len(content):
            raise BudgetExceeded("Context budget could not reduce a tool preview safely.")
    return managed


def read_output(ctx: ExecutionContext, arguments: Dict[str, Any]) -> str:
    output_id = arguments.get("output_id")
    offset, length = arguments.get("offset", 0), arguments.get("length", 1024)
    if not isinstance(output_id, str) or isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise RecoverableToolError("output_id must be a string and offset a nonnegative integer")
    if isinstance(length, bool) or not isinstance(length, int) or not 1 <= length <= 2048:
        raise RecoverableToolError("length must be an integer from 1 to 2048")
    row = ctx.state.get("__tool_outputs__", {}).get(output_id)
    if row is None:
        raise RecoverableToolError("Unknown output_id in this run")
    text = row["text"]
    return json.dumps({"output_id": output_id, "offset": offset, "text": text[offset:offset + length],
                       "next_offset": offset + length if offset + length < len(text) else None,
                       "total_chars": len(text)}, ensure_ascii=False)
